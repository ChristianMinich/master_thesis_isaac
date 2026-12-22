"""Multimodal world model: RGB, depth, LiDAR and proprioception around the existing RSSM.

Reuses `RSSM`'s recurrent core, categorical latent, and continue head unchanged.
What this adds is what a sensor-driven, plannable model needs: one encoder per modality
fused into the posterior's input, one decoder per modality in place of RSSM's single-vector
decoder, and `imagine_step`, the prior-only rollout that `RSSM` deliberately leaves out.

There is no learned reward. A goal is three numbers next to thousands of pixels, and a model
given one as an input barely remembered it (correlation 0.08 with true progress 1.5 s ahead).
Instead the model predicts the robot's motion, and progress toward any goal is geometry.
"""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from go2_paradigms.data.multimodal import ACTION_DIM, INPUT_KEYS, MODEL_HZ, PROPRIO_DIM, PROPRIO_STACK
from go2_paradigms.modules.rssm import DETER_DIM, RSSM, STOCH_CATEGORICALS, STOCH_CLASSES, STOCH_DIM, symexp, symlog

TURN_VALUE = 0.3  # in m/s of average progress
FEATURE_DIM = DETER_DIM + STOCH_DIM
VECTOR_TARGETS = {"proprio": PROPRIO_STACK * PROPRIO_DIM, "base_velocity": 3}
IMAGE_KEYS = ("rgb", "depth", "lidar")
# Sum over pixels is what makes images inform the latent; scaled so no modality dominates.
RECON_SCALE = {"rgb": 1.0, "depth": 1.0, "lidar": 1.0, "proprio": 1.0, "base_velocity": 1.0}
MOTION_SCALE = 100.0  # three small numbers, but the ones planning depends on
IMAGINE_STEPS = 15  # the planner's horizon


def to_model_inputs(batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """uint8 RGB -> centred float; everything else is already scaled."""
    return {k: (v.float() / 255.0 - 0.5 if k == "rgb" else v.float()) for k, v in batch.items()}


def integrate_motion(motion: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """(H, B, 3) motion -> (H, B, 2) positions and (H, B) headings, in the starting body frame."""
    turn = motion[..., 2] / MODEL_HZ
    yaw = turn.cumsum(0)
    before = yaw - turn
    cos, sin = before.cos(), before.sin()
    step = torch.stack([cos * motion[..., 0] - sin * motion[..., 1], sin * motion[..., 0] + cos * motion[..., 1]], -1)
    return (step / MODEL_HZ).cumsum(0), yaw


def _conv_encoder(channels: int, height: int, width: int, out_dim: int) -> nn.Sequential:
    layers, c, depth = [], channels, 32
    while min(height, width) > 4:
        layers += [nn.Conv2d(c, depth, 4, 2, 1), nn.GroupNorm(8, depth), nn.SiLU()]
        c, depth, height, width = depth, depth * 2, height // 2, width // 2
    return nn.Sequential(*layers, nn.Flatten(), nn.Linear(c * height * width, out_dim), nn.SiLU())


class _ConvDecoder(nn.Module):
    def __init__(self, in_dim: int, channels: int, height: int, width: int) -> None:
        super().__init__()
        ups = 0
        while min(height, width) > 4:
            ups, height, width = ups + 1, height // 2, width // 2
        c = 32 * 2 ** (ups - 1)
        self._shape = (c, height, width)
        self.project = nn.Linear(in_dim, c * height * width)
        layers: list[nn.Module] = []
        for i in range(ups):
            last = i == ups - 1
            layers.append(nn.ConvTranspose2d(c, channels if last else c // 2, 4, 2, 1))
            if not last:
                layers += [nn.GroupNorm(8, c // 2), nn.SiLU()]
                c //= 2
        self.net = nn.Sequential(*layers)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        lead = features.shape[:-1]
        x = self.project(features).reshape(-1, *self._shape)
        x = self.net(x)
        return x.reshape(*lead, *x.shape[1:])


def build_encoders(embed_dim: int) -> nn.ModuleDict:
    return nn.ModuleDict(
        {
            "rgb": _conv_encoder(3, 64, 64, embed_dim),
            "depth": _conv_encoder(1, 64, 64, embed_dim),
            "lidar": _conv_encoder(1, 16, 64, embed_dim),
            "proprio": nn.Sequential(
                nn.Flatten(), nn.Linear(PROPRIO_STACK * PROPRIO_DIM, 256), nn.SiLU(), nn.Linear(256, embed_dim), nn.SiLU()
            ),
        }
    )


class PlannableModel(nn.Module):
    """What the planner and trainer need from any latent world model.

    A state is a tuple of tensors. Subclasses provide `encoders`, `encode`, `initial_state`,
    `observe_step`, `imagine_step`, `loss`, `architecture`, `kind` and `feature_dim`.
    """

    kind: str
    feature_dim: int

    def build_heads(self) -> None:
        self.motion_residual = nn.Sequential(nn.Linear(self.feature_dim, 256), nn.SiLU(), nn.Linear(256, ACTION_DIM))
        nn.init.zeros_(self.motion_residual[-1].weight)
        nn.init.zeros_(self.motion_residual[-1].bias)
        self.continue_head = nn.Sequential(nn.Linear(self.feature_dim, 256), nn.SiLU(), nn.Linear(256, 1))

    @staticmethod
    def features(state) -> torch.Tensor:
        return torch.cat(state, -1)

    def encode_sensors(self, obs: dict[str, torch.Tensor]) -> torch.Tensor:
        """(N, ...) model inputs -> (N, all sensor embeddings side by side)."""
        return torch.cat([self.encoders[k](symlog(obs[k]) if k == "proprio" else obs[k]) for k in INPUT_KEYS], dim=-1)

    def observe(self, obs: dict[str, torch.Tensor], actions: torch.Tensor):
        """Filter a (T, B, ...) sequence: stacked states, and the embeddings."""
        T, B = actions.shape[:2]
        embed = self.encode({k: obs[k].flatten(0, 1) for k in INPUT_KEYS}).unflatten(0, (T, B))
        state, states = self.initial_state(B, actions.device), []
        for t in range(T):
            state = self.observe_step(state, actions[t], embed[t])
            states.append(state)
        return tuple(torch.stack(part) for part in zip(*states)), embed

    def imagine(self, state, actions: torch.Tensor) -> torch.Tensor:
        """Roll (H, B, 3) actions forward from `state` without observations; (H, B, features)."""
        features = []
        for action in actions:
            state = self.imagine_step(state, action)
            features.append(self.features(state))
        return torch.stack(features)

    def motion(self, features: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        """Actual motion: the command plus a learned deviation (blocked, slipping, climbing)."""
        return action + self.motion_residual(features)

    def continue_prob(self, features: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.continue_head(features).squeeze(-1))

    def imagined_windows(self, states, batch: dict[str, torch.Tensor]):
        """Imagine up to the planner's horizon from several points of each sequence.

        Returns the features and a function that picks the matching frames of a (T, B, ...) tensor.
        """
        T = len(batch["action"])
        steps = min(IMAGINE_STEPS, T - 1)
        starts = torch.arange(0, T - steps, 4, device=batch["action"].device)
        index = starts[None, :] + 1 + torch.arange(steps, device=starts.device)[:, None]

        def matching(sequence: torch.Tensor) -> torch.Tensor:
            return sequence[index].flatten(1, 2)

        return self.imagine(tuple(part[starts].flatten(0, 1) for part in states), matching(batch["action"])), matching

    def head_losses(self, features, imagined, matching, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """Motion and falling, both while observing and when predicting ahead, as planning does."""

        def motion_error(f, action, motion):
            return (self.motion(f, action) - motion).square().sum(-1).mean()

        return {
            "motion": motion_error(features, batch["action"], batch["motion"]),
            "imagined_motion": motion_error(imagined, matching(batch["action"]), matching(batch["motion"])),
            "continue": F.binary_cross_entropy_with_logits(self.continue_head(features).squeeze(-1), batch["continue"]),
        }

    def describe(self, extra: dict) -> str:
        """One line naming this model and its training, for videos and reports."""
        size = sum(p.numel() for p in self.parameters()) / 1e6
        scenes = " + ".join(extra["scenes"]).replace("_", " ")
        return f"World model: {self.architecture()}, {size:.1f}M parameters, trained in {scenes} \u00b7 CEM planner"

    def save(self, path: Path, **extra) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save({"kind": self.kind, "state_dict": self.state_dict(), "extra": extra}, path)


def model_class(kind: str) -> type[PlannableModel]:
    if kind == "jepa":
        from go2_paradigms.modules.jepa_world_model import JepaWorldModel

        return JepaWorldModel
    return {"rssm": MultimodalWorldModel}[kind]


def load_world_model(path: Path, device="cpu") -> tuple[PlannableModel, dict]:
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    model = model_class(checkpoint.get("kind", "rssm"))().to(device)
    state = checkpoint["state_dict"]
    # Checkpoints from before the JEPA kept the continue head inside the RSSM.
    model.load_state_dict({k.replace("rssm.continue_head.", "continue_head."): v for k, v in state.items()})
    return model.eval(), checkpoint["extra"]


class MultimodalWorldModel(PlannableModel):
    kind = "rssm"
    feature_dim = FEATURE_DIM

    def __init__(self, embed_dim: int = 256) -> None:
        super().__init__()
        self.encoders = build_encoders(embed_dim)
        self.rssm = RSSM(obs_dim=4 * embed_dim, action_dim=ACTION_DIM)
        self.rssm.decoder = nn.Identity()  # replaced by the per-modality decoders below
        self.rssm.reward_head = nn.Identity()  # see the module docstring
        self.rssm.continue_head = nn.Identity()  # shared with the other world models: PlannableModel's
        self.build_heads()
        self.image_decoders = nn.ModuleDict(
            {
                "rgb": _ConvDecoder(FEATURE_DIM, 3, 64, 64),
                "depth": _ConvDecoder(FEATURE_DIM, 1, 64, 64),
                "lidar": _ConvDecoder(FEATURE_DIM, 1, 16, 64),
            }
        )
        self.vector_decoders = nn.ModuleDict(
            {
                k: nn.Sequential(nn.Linear(FEATURE_DIM, 256), nn.SiLU(), nn.Linear(256, dim))
                for k, dim in VECTOR_TARGETS.items()
            }
        )

    # -- latent dynamics -------------------------------------------------------------------
    def initial_state(self, batch_size: int, device) -> tuple[torch.Tensor, torch.Tensor]:
        return self.rssm.initial_state(batch_size, device)

    def encode(self, obs: dict[str, torch.Tensor]) -> torch.Tensor:
        return self.encode_sensors(obs)

    def observe_step(self, state, action: torch.Tensor, embedding: torch.Tensor):
        """States during training also carry the prior and posterior logits for the KL."""
        step = self.rssm.observe_step(*state[:2], action, embedding)
        return step["deter"], step["stoch"], step["prior_logits"], step["posterior_logits"]

    def imagine_step(self, state, action: torch.Tensor):
        """Advance the latent one step from the prior alone -- no observation."""
        deter, stoch = state[:2]
        deter = self.rssm.gru(torch.cat([stoch, action], dim=-1), deter)
        return deter, self.rssm.prior_head(deter)[0]

    @staticmethod
    def features(state) -> torch.Tensor:
        return RSSM.features(*state[:2])

    # -- heads -----------------------------------------------------------------------------
    def decode(self, features: torch.Tensor) -> dict[str, torch.Tensor]:
        """Predictions in model-input units."""
        out = {k: net(features) for k, net in self.image_decoders.items()}
        for key, net in self.vector_decoders.items():
            out[key] = symexp(net(features))
        out["proprio"] = out["proprio"].unflatten(-1, (PROPRIO_STACK, PROPRIO_DIM))
        return out

    # -- training --------------------------------------------------------------------------
    def loss(self, batch: dict[str, torch.Tensor], free_nats: float = 1.0) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Sequence loss over (T, B, ...) model inputs."""
        states, _ = self.observe(batch, batch["action"])
        features = self.features(states)
        logs: dict[str, torch.Tensor] = {}

        total = features.new_zeros(())
        for key, net in self.image_decoders.items():
            error = (net(features) - batch[key]).square().flatten(2).sum(-1).mean()
            logs[f"recon/{key}"] = error
            total = total + RECON_SCALE[key] * error
        for key, net in self.vector_decoders.items():
            error = (net(features) - symlog(batch[key].flatten(2))).square().sum(-1).mean()
            logs[f"recon/{key}"] = error
            total = total + RECON_SCALE[key] * error

        logs |= self.head_losses(features, *self.imagined_windows(states, batch), batch)

        # DreamerV3's balanced KL: mostly pull the prior toward the posterior, not vice versa.
        def kl(p_logits: torch.Tensor, q_logits: torch.Tensor) -> torch.Tensor:
            p, log_p, log_q = p_logits.softmax(-1), p_logits.log_softmax(-1), q_logits.log_softmax(-1)
            return (p * (log_p - log_q)).sum((-1, -2))

        prior, posterior = states[2:]
        logs["kl"] = kl(posterior, prior).mean()
        dynamics = kl(posterior.detach(), prior).clamp(min=free_nats).mean()
        representation = kl(posterior, prior.detach()).clamp(min=free_nats).mean()
        total = total + MOTION_SCALE * (logs["motion"] + logs["imagined_motion"])
        total = total + logs["continue"] + dynamics + 0.1 * representation
        logs["total"] = total
        return total, {k: v.detach() for k, v in logs.items()}

    def architecture(self) -> str:
        return "multimodal DreamerV3-style RSSM"


class LatentPlanner:
    """CEM over velocity commands, scored by progress to the goal along the imagined motion.

    Progress within the horizon alone cannot justify turning around for a goal behind the
    robot, so facing the goal at the end adds a terminal
    value: facing it is worth TURN_VALUE, fading out close to the goal.

    Observes every step to keep the latent state current, then executes only the first
    command of the best plan (receding horizon, warm-started).
    """

    def __init__(
        self,
        model: PlannableModel,
        action_low=(0.0, -0.3, -0.8),
        action_high=(1.0, 0.3, 0.8),
        horizon: int = 15,
        hold: int = 3,
        samples: int = 512,
        elites: int = 48,
        iterations: int = 4,
    ) -> None:
        if horizon % hold:
            raise ValueError("horizon must be a multiple of hold")
        self.model = model.eval()
        self.device = next(model.parameters()).device
        self.low = torch.tensor(action_low, device=self.device)
        self.high = torch.tensor(action_high, device=self.device)
        self.knots, self.hold = horizon // hold, hold
        self.samples, self.elites, self.iterations = samples, elites, iterations
        self.reset()

    def reset(self) -> None:
        self.state = self.model.initial_state(1, self.device)
        self.previous_action = torch.zeros(1, ACTION_DIM, device=self.device)
        self.mean = ((self.low + self.high) / 2).repeat(self.knots, 1)
        self.last_value = 0.0
        self.predicted_path = None  # (horizon, 2) positions the model expects, in the current body frame

    @torch.no_grad()
    def act(self, observation: dict) -> torch.Tensor:
        obs = to_model_inputs({k: torch.as_tensor(observation[k], device=self.device)[None] for k in INPUT_KEYS})
        self.state = self.model.observe_step(self.state, self.previous_action, self.model.encode(obs))

        cos, sin, scaled_distance = (float(v) for v in observation["goal"])
        goal = torch.tensor([cos, sin], device=self.device) * scaled_distance * 10.0
        start = tuple(s.expand(self.samples, *s.shape[1:]) for s in self.state)
        mean, std = self.mean, ((self.high - self.low) / 2).repeat(self.knots, 1)
        for _ in range(self.iterations):
            noise = torch.randn(self.samples, self.knots, ACTION_DIM, device=self.device)
            plans = (mean + std * noise).clamp(self.low, self.high)
            plans[0] = mean.clamp(self.low, self.high)
            actions = plans.repeat_interleave(self.hold, dim=1).transpose(0, 1)
            features = self.model.imagine(start, actions)
            value = self._value(self.model.motion(features, actions), features, goal)
            elite = plans[value.topk(self.elites).indices]
            mean, std = elite.mean(0), elite.std(0).clamp(min=0.05)
        self.last_value = float(value.max())
        actions = mean[None].repeat_interleave(self.hold, dim=1).transpose(0, 1)
        path, _ = integrate_motion(self.model.motion(self.model.imagine(self.state, actions), actions))
        self.predicted_path = path[:, 0].cpu().numpy()
        self.mean = torch.cat([mean[1:], mean[-1:]])
        self.previous_action = mean[:1].clone()
        return mean[0]

    def _value(self, motion: torch.Tensor, features: torch.Tensor, goal: torch.Tensor) -> torch.Tensor:
        """Average speed toward `goal` (body frame, metres), plus the terminal value for facing it."""
        alive = self.model.continue_prob(features).cumprod(0)
        positions, yaw = integrate_motion(motion)
        offset = goal - positions
        distance = offset.norm(dim=-1)
        before = torch.cat([goal.norm().expand(1, distance.shape[1]), distance[:-1]])
        progress = ((before - distance) * MODEL_HZ * alive).mean(0)
        facing = torch.cos(torch.atan2(offset[-1, :, 1], offset[-1, :, 0]) - yaw[-1])
        return progress + TURN_VALUE * facing * distance[-1].clamp(0, 1) * alive[-1]
