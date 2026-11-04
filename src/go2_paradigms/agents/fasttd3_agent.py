"""FastTD3 adapter (§4, §11) -- realizes run-matrix arm B0 (off-policy control).

Wraps `third_party/FastTD3`'s actual `Actor`/`Critic`/`SimpleReplayBuffer` classes
directly (§1: "use FastTD3", not a reimplementation), not its `fast_td3/train.py`
monolith or its `IsaacLabEnv` wrapper -- both of those assume they own the env loop and
own `AppLauncher`, and `IsaacLabEnv` hardcodes the observation dict keys to literal
`"policy"`/`"critic"` (from a `gym.make(task_name)`-registered task), which doesn't fit
this project's named observation groups (`policy_scan`, `critic`, ...) or its
externally-driven Agent contract (same reasoning as `ppo_agent.py`'s choice to bypass
`OnPolicyRunner`). The update rule below (distributional double-Q critic via C51-style
projection, delayed policy updates, Polyak-averaged target critic) is transcribed from
`fast_td3/train.py`'s `update_main`/`update_pol`/`soft_update` closures, read directly
from the vendored source at the pinned commit -- see PLAN.md Phase 2.1 for the commit
hash. This is a different assembly of FastTD3's own pieces, not a port of its math.

Unlike PPO's one-update-per-rollout, FastTD3 does many gradient updates per env step
once `learning_starts` env-steps have accumulated (§4's design note: "the trainer calls
update() on a cadence the agent declares") -- `update()` here is a no-op dict until
then, then runs `num_updates` critic (+ delayed actor) steps per call.
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch

from go2_paradigms.agents.base import BaseAgent
from go2_paradigms.agents.ppo_agent import _ACTOR_TERMS_BY_GROUP
from go2_paradigms.core.registry import AGENTS
from go2_paradigms.core.types import ActionBatch, ObsBatch, Transition

_FASTTD3_ROOT = Path(__file__).resolve().parents[3] / "third_party" / "FastTD3"
if str(_FASTTD3_ROOT) not in sys.path:
    sys.path.insert(0, str(_FASTTD3_ROOT))


@AGENTS.register("fasttd3")
class FastTD3Agent(BaseAgent):
    def __init__(
        self,
        *,
        arm_id: str,
        obs_group: str,
        critic_group: str,
        env,
        device: str = "cuda:0",
        buffer_size: int = 1024 * 50,
        gamma: float = 0.99,
        tau: float = 0.1,
        actor_hidden_dim: int = 512,
        critic_hidden_dim: int = 1024,
        num_atoms: int = 101,
        v_min: float = -250.0,
        v_max: float = 250.0,
        policy_noise: float = 0.001,
        noise_clip: float = 0.5,
        std_min: float = 0.001,
        std_max: float = 0.4,
        init_scale: float = 0.01,
        policy_frequency: int = 2,
        num_updates: int = 2,
        learning_starts: int = 10,
        batch_size: int = 32768,
        actor_learning_rate: float = 3e-4,
        critic_learning_rate: float = 3e-4,
        use_cdq: bool = True,
        disable_bootstrap: bool = False,
    ) -> None:
        from fast_td3.fast_td3 import Actor, Critic
        from fast_td3.fast_td3_utils import EmpiricalNormalization, RewardNormalizer, SimpleReplayBuffer

        self.obs_group = obs_group
        self.critic_group = critic_group
        self._env = env
        self._device = device
        self._gamma = gamma
        self._tau = tau
        self._policy_noise = policy_noise
        self._noise_clip = noise_clip
        self._policy_frequency = policy_frequency
        self._num_updates = num_updates
        self._learning_starts = learning_starts
        self._batch_size = batch_size
        self._use_cdq = use_cdq
        self._disable_bootstrap = disable_bootstrap
        self._global_step = 0
        self._update_idx = 0

        obs = env.get_observations()
        num_envs = env.num_envs
        num_actions = env.num_actions
        obs_dim = obs[obs_group].shape[-1]
        critic_obs_dim = obs[critic_group].shape[-1]

        deployed_terms = _ACTOR_TERMS_BY_GROUP.get(obs_group)
        if deployed_terms is None:
            raise ValueError(f"unknown obs_group {obs_group!r}; add it to _ACTOR_TERMS_BY_GROUP")
        requires_perception_stack = "height_scan" in deployed_terms

        self.actor = Actor(
            n_obs=obs_dim,
            n_act=num_actions,
            num_envs=num_envs,
            init_scale=init_scale,
            hidden_dim=actor_hidden_dim,
            std_min=std_min,
            std_max=std_max,
            device=device,
        )
        self.critic = Critic(
            n_obs=critic_obs_dim,
            n_act=num_actions,
            num_atoms=num_atoms,
            v_min=v_min,
            v_max=v_max,
            hidden_dim=critic_hidden_dim,
            sim_type="",
            sim_dimension=64,
            seq_len=8,
            device=device,
        )
        self.critic_target = Critic(
            n_obs=critic_obs_dim,
            n_act=num_actions,
            num_atoms=num_atoms,
            v_min=v_min,
            v_max=v_max,
            hidden_dim=critic_hidden_dim,
            sim_type="",
            sim_dimension=64,
            seq_len=8,
            device=device,
        )
        self.critic_target.load_state_dict(self.critic.state_dict())

        self.obs_normalizer = EmpiricalNormalization(shape=obs_dim, device=device)
        self.critic_obs_normalizer = EmpiricalNormalization(shape=critic_obs_dim, device=device)
        self.reward_normalizer = RewardNormalizer(gamma=gamma, device=device)

        self.replay_buffer = SimpleReplayBuffer(
            n_env=num_envs,
            buffer_size=buffer_size,
            n_obs=obs_dim,
            n_act=num_actions,
            n_critic_obs=critic_obs_dim,
            asymmetric_obs=True,
            playground_mode=False,
            n_steps=1,
            gamma=gamma,
            device=device,
        )

        self.actor_optimizer = torch.optim.AdamW(self.actor.parameters(), lr=actor_learning_rate)
        self.critic_optimizer = torch.optim.AdamW(self.critic.parameters(), lr=critic_learning_rate)

        self._last_dones = torch.zeros(num_envs, dtype=torch.long, device=device)
        self.module = self.actor

        super().__init__(
            arm_id=arm_id,
            control_hz=50.0,
            deployed_input_terms=deployed_terms,
            requires_perception_stack=requires_perception_stack,
        )

    def act(self, obs: ObsBatch, *, deterministic: bool) -> ActionBatch:
        raw_obs = obs[self.obs_group]
        with torch.no_grad():
            norm_obs = self.obs_normalizer(raw_obs, update=not deterministic)
            if deterministic:
                raw = self.actor(norm_obs)
            else:
                raw = self.actor.explore(norm_obs, dones=self._last_dones, deterministic=False)
        return ActionBatch(raw=raw, processed=raw.clamp(-1.0, 1.0))

    def observe_transition(self, transition: Transition) -> None:
        from tensordict import TensorDict

        obs = transition.obs[self.obs_group]
        next_obs = transition.next_obs[self.obs_group]
        critic_obs = transition.obs[self.critic_group]
        next_critic_obs = transition.next_obs[self.critic_group]
        num_envs = obs.shape[0]

        data = TensorDict(
            {
                "observations": obs,
                "actions": transition.action.applied(),
                "next": {
                    "observations": next_obs,
                    "rewards": transition.reward,
                    "truncations": transition.timed_out.long(),
                    "dones": transition.done.long(),
                },
                "critic_observations": critic_obs,
            },
            batch_size=(num_envs,),
            device=self._device,
        )
        data["next"]["critic_observations"] = next_critic_obs
        self.replay_buffer.extend(data)

        self._last_dones = transition.done.long()
        self._global_step += 1

    def update(self) -> dict[str, float]:
        if self._global_step <= self._learning_starts:
            return {}

        logs: dict[str, float] = {}
        for i in range(self._num_updates):
            per_env_batch = max(1, self._batch_size // self._env.num_envs)
            data = self.replay_buffer.sample(per_env_batch)
            data["observations"] = self.obs_normalizer(data["observations"], update=False)
            data["next"]["observations"] = self.obs_normalizer(data["next"]["observations"], update=False)
            data["critic_observations"] = self.critic_obs_normalizer(data["critic_observations"], update=False)
            data["next"]["critic_observations"] = self.critic_obs_normalizer(
                data["next"]["critic_observations"], update=False
            )
            self.reward_normalizer.update_stats(data["next"]["rewards"], data["next"]["dones"].float())
            data["next"]["rewards"] = self.reward_normalizer(data["next"]["rewards"])

            logs.update(self._update_critic(data))
            self._update_idx += 1
            if self._num_updates > 1:
                if i % self._policy_frequency == 1:
                    logs.update(self._update_actor(data))
            elif self._global_step % self._policy_frequency == 0:
                logs.update(self._update_actor(data))
            self._soft_update(self.critic, self.critic_target, self._tau)

        return logs

    def _update_critic(self, data) -> dict[str, float]:
        import torch.nn.functional as F

        observations = data["observations"]
        next_observations = data["next"]["observations"]
        critic_observations = data["critic_observations"]
        next_critic_observations = data["next"]["critic_observations"]
        actions = data["actions"]
        rewards = data["next"]["rewards"]
        dones = data["next"]["dones"].bool()
        truncations = data["next"]["truncations"].bool()
        del observations

        bootstrap = (~dones).float() if self._disable_bootstrap else (truncations | ~dones).float()

        clipped_noise = torch.randn_like(actions).mul(self._policy_noise).clamp(-self._noise_clip, self._noise_clip)
        next_state_actions = (self.actor(next_observations) + clipped_noise).clamp(-1.0, 1.0)
        # n_steps=1, so effective_n_steps is always 1 -- but Critic.projection() expects
        # a tensor (it calls .unsqueeze() on it), not the bare float that produced here
        # (found by actually running one update() call, not by reading the signature).
        discount = torch.full_like(rewards, self._gamma)

        with torch.no_grad():
            qf1_next_target_projected, qf2_next_target_projected = self.critic_target.projection(
                next_critic_observations, next_state_actions, rewards, bootstrap, discount
            )
            qf1_next_target_value = self.critic_target.get_value(qf1_next_target_projected)
            qf2_next_target_value = self.critic_target.get_value(qf2_next_target_projected)
            if self._use_cdq:
                qf_next_target_dist = torch.where(
                    qf1_next_target_value.unsqueeze(1) < qf2_next_target_value.unsqueeze(1),
                    qf1_next_target_projected,
                    qf2_next_target_projected,
                )
                qf1_next_target_dist = qf2_next_target_dist = qf_next_target_dist
            else:
                qf1_next_target_dist, qf2_next_target_dist = qf1_next_target_projected, qf2_next_target_projected

        qf1, qf2 = self.critic(critic_observations, actions)
        qf1_loss = -torch.sum(qf1_next_target_dist * F.log_softmax(qf1, dim=1), dim=1).mean()
        qf2_loss = -torch.sum(qf2_next_target_dist * F.log_softmax(qf2, dim=1), dim=1).mean()
        qf_loss = qf1_loss + qf2_loss

        self.critic_optimizer.zero_grad(set_to_none=True)
        qf_loss.backward()
        self.critic_optimizer.step()

        return {"qf_loss": float(qf_loss.detach())}

    def _update_actor(self, data) -> dict[str, float]:
        observations = data["observations"]
        critic_observations = data["critic_observations"]

        qf1, qf2 = self.critic(critic_observations, self.actor(observations))
        qf1_value = self.critic.get_value(torch.softmax(qf1, dim=1))
        qf2_value = self.critic.get_value(torch.softmax(qf2, dim=1))
        qf_value = torch.minimum(qf1_value, qf2_value) if self._use_cdq else (qf1_value + qf2_value) / 2.0
        actor_loss = -qf_value.mean()

        self.actor_optimizer.zero_grad(set_to_none=True)
        actor_loss.backward()
        self.actor_optimizer.step()

        return {"actor_loss": float(actor_loss.detach())}

    @staticmethod
    @torch.no_grad()
    def _soft_update(src, tgt, tau: float) -> None:
        src_ps = [p.data for p in src.parameters()]
        tgt_ps = [p.data for p in tgt.parameters()]
        torch._foreach_mul_(tgt_ps, 1.0 - tau)
        torch._foreach_add_(tgt_ps, src_ps, alpha=tau)

    def save(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "actor_state_dict": self.actor.state_dict(),
                "critic_state_dict": self.critic.state_dict(),
                "critic_target_state_dict": self.critic_target.state_dict(),
                "obs_normalizer_state": self.obs_normalizer.state_dict(),
                "critic_obs_normalizer_state": self.critic_obs_normalizer.state_dict(),
                "global_step": self._global_step,
            },
            path,
        )

    def load(self, path: Path) -> None:
        checkpoint = torch.load(path, map_location=self._device)
        # `noise_scales` is a per-env exploration-noise buffer shaped (num_envs, 1) --
        # pure training-time state, never read by deterministic act() (which calls
        # self.actor(norm_obs) directly, bypassing Actor.explore() entirely). Drop it
        # rather than `strict=False` on the whole load, so a checkpoint built for a
        # different env count (e.g. loading a 256-env training checkpoint into a
        # 4-env viewer) still loads cleanly, while any *other* real architecture
        # mismatch still raises loudly.
        actor_state = {k: v for k, v in checkpoint["actor_state_dict"].items() if k != "noise_scales"}
        self.actor.load_state_dict(actor_state, strict=False)
        self.critic.load_state_dict(checkpoint["critic_state_dict"])
        self.critic_target.load_state_dict(checkpoint["critic_target_state_dict"])
        self.obs_normalizer.load_state_dict(checkpoint["obs_normalizer_state"])
        self.critic_obs_normalizer.load_state_dict(checkpoint["critic_obs_normalizer_state"])
        self._global_step = checkpoint.get("global_step", 0)

    def export_onnx(self, path: Path) -> None:
        obs_dim = self.obs_normalizer.mean.shape[-1]

        class _NormalizedActor(torch.nn.Module):
            def __init__(self, inner_actor, normalizer) -> None:
                super().__init__()
                self.inner_actor = inner_actor
                self.normalizer = normalizer

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return self.inner_actor(self.normalizer(x, update=False))

        wrapper = _NormalizedActor(self.actor, self.obs_normalizer).to(self._device).eval()
        dummy = torch.zeros(1, obs_dim, device=self._device)
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.onnx.export(wrapper, dummy, str(path), input_names=["obs"], output_names=["action"], opset_version=18)
