"""PPO + CENet estimator adapter -- run-matrix arm A3 (§10, "likely winner").

Wraps `rsl_rl.algorithms.PPO` exactly the way `ppo_agent.PPOAgent` does (same
`PPO.construct_algorithm` factory, same externally-driven act()/observe_transition()/
update() loop) -- reused via direct import of `_ACTOR_TERMS_BY_GROUP` and
`_build_runner_cfg_dict`, not duplicated, per this project's own "PPOAgent's
construction pattern (done, reused not modified)" convention.

The one real difference: the actor's input is not a plain env obs_group. §6/§7 require
the actor to *infer* `base_lin_vel` from its own deployable history rather than read
the critic's privileged ground truth, via `modules/cenet.py`'s CENet (a beta-VAE:
history -> latent z(16) + base_lin_vel estimate(3) = 19 dims). So the actor's real
input is `policy_blind`'s 495 dims concatenated with CENet's 19-dim estimate (514
total) -- not a group the env's ObservationManager knows about. This module builds
that 514-dim tensor itself each call and hands it to `rsl_rl` under a synthetic
TensorDict key ("policy_blind_est") that exists only on this agent's side, never
touching env/observations.py -- `rsl_rl.models.MLPModel` only ever does a `obs[group]`
dict lookup by key name to build its input (confirmed by reading
`rsl_rl/models/mlp_model.py` directly), so any key present in the TensorDict at
construction/act/update time works, synthetic or not.

CENet is trained by its own separate Adam step inside `observe_transition()` (the
"separate optimizer step" option from this module's original scaffolding docstring,
chosen over threading an aux loss into `PPOAgent.update()` so `ppo_agent.py` stays
untouched) -- self-supervised (next-proprio reconstruction) plus supervised regression
against the critic's ground-truth `base_lin_vel` (available only as a training-time
label, never fed to the actor itself).
"""

from __future__ import annotations

from pathlib import Path

import torch

from go2_paradigms.agents.base import BaseAgent
from go2_paradigms.agents.ppo_agent import _ACTOR_TERMS_BY_GROUP, _build_runner_cfg_dict
from go2_paradigms.core.registry import AGENTS
from go2_paradigms.core.types import ActionBatch, ObsBatch, Transition
from go2_paradigms.modules.cenet import CENet, HistoryEncoder

# P_TERMS' (name, dim) shape, in order -- must match env/observations.py's P_TERMS
# exactly. Duplicated rather than imported: env/observations.py imports `isaaclab.envs`
# at module scope, and this module (like ppo_agent.py) stays isaaclab-import-free until
# construction time, deferring `rsl_rl` the same way. The dims are frozen by SPEC.md
# §5.3's table, so drift risk is low; still, flag `env/observations.py`'s P_TERMS as the
# source of truth if this ever needs to change.
_P_TERM_DIMS: list[tuple[str, int]] = [
    ("base_ang_vel", 3),
    ("projected_gravity", 3),
    ("velocity_commands", 3),
    ("joint_pos_rel", 12),
    ("joint_vel_rel", 12),
    ("last_action", 12),
]
_HISTORY_LENGTH = 10
_PROPRIO_DIM = sum(dim for _, dim in _P_TERM_DIMS)  # 45
_POLICY_BLIND_DIM = sum(dim + dim * _HISTORY_LENGTH for _, dim in _P_TERM_DIMS)  # 495

# CriticCfg's layout (env/observations.py): P(45, no history) + height_scan(187), then
# the privileged block starts -- `privileged_base_lin_vel` is its first term (3 dims).
_CRITIC_BASE_LIN_VEL_SLICE = slice(45 + 187, 45 + 187 + 3)


def _extract_current_and_history(policy_blind: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Split policy_blind's *interleaved* 495-dim layout (current term, then that
    term's own 10-step history, repeated per term -- NOT one contiguous 45+450 block,
    see env/observations.py's `_add_proprio_terms` loop) back into a flat current(45)
    vector and a flat history(450) vector, both in `_P_TERM_DIMS` order."""
    cur_chunks, hist_chunks = [], []
    offset = 0
    for _, dim in _P_TERM_DIMS:
        cur_chunks.append(policy_blind[..., offset : offset + dim])
        offset += dim
        hist_chunks.append(policy_blind[..., offset : offset + dim * _HISTORY_LENGTH])
        offset += dim * _HISTORY_LENGTH
    return torch.cat(cur_chunks, dim=-1), torch.cat(hist_chunks, dim=-1)


@AGENTS.register("ppo_estimator")
class PPOEstimatorAgent(BaseAgent):
    _OBS_KEY = "policy_blind_est"

    def __init__(
        self,
        *,
        arm_id: str = "A3",
        env,
        critic_group: str = "critic",
        history_mode: str = "gru",
        history_hidden: int = 256,
        cenet_hidden: int = 128,
        latent_dim: int = 16,
        vel_dim: int = 3,
        beta: float = 0.01,
        cenet_lr: float = 1.0e-3,
        num_steps_per_env: int = 48,  # raised from PPOAgent's 24 (§9 A3 config: obstacle credit horizon)
        actor_hidden_dims: tuple[int, ...] = (512, 256, 128),
        critic_hidden_dims: tuple[int, ...] = (512, 256, 128),
        activation: str = "elu",
        init_noise_std: float = 1.0,
        clip_param: float = 0.2,
        entropy_coef: float = 0.01,
        num_learning_epochs: int = 5,
        num_mini_batches: int = 4,
        learning_rate: float = 1.0e-3,
        schedule: str = "adaptive",
        desired_kl: float = 0.01,
        gamma: float = 0.995,
        lam: float = 0.95,
        max_grad_norm: float = 1.0,
        device: str = "cuda:0",
    ) -> None:
        """`env` must already speak rsl_rl's VecEnv protocol -- same contract as
        `PPOAgent` (§4's design note): a raw `ManagerBasedRLEnv` wrapped in
        `isaaclab_rl.rsl_rl.RslRlVecEnvWrapper`. `PPO.construct_algorithm` needs a live
        env and an observation sample to build the actor/critic models, so (like
        PPOAgent) construction can't be deferred to `act()`.
        """
        from rsl_rl.algorithms import PPO

        self._device = device
        self.critic_group = critic_group
        self._env = env

        history_encoder = HistoryEncoder(
            term_dims=[dim for _, dim in _P_TERM_DIMS], history_length=_HISTORY_LENGTH, mode=history_mode, hidden=history_hidden
        )
        self.cenet = CENet(
            history_encoder, proprio_dim=_PROPRIO_DIM, latent_dim=latent_dim, vel_dim=vel_dim, hidden=cenet_hidden, beta=beta
        ).to(device)
        self._cenet_optimizer = torch.optim.Adam(self.cenet.parameters(), lr=cenet_lr)
        self._last_cenet_logs: dict[str, float] = {}

        deployed_terms = _ACTOR_TERMS_BY_GROUP["policy_blind"]

        cfg_dict = _build_runner_cfg_dict(
            obs_group=self._OBS_KEY,
            critic_group=critic_group,
            num_steps_per_env=num_steps_per_env,
            actor_hidden_dims=actor_hidden_dims,
            critic_hidden_dims=critic_hidden_dims,
            activation=activation,
            init_noise_std=init_noise_std,
            clip_param=clip_param,
            entropy_coef=entropy_coef,
            num_learning_epochs=num_learning_epochs,
            num_mini_batches=num_mini_batches,
            learning_rate=learning_rate,
            schedule=schedule,
            desired_kl=desired_kl,
            gamma=gamma,
            lam=lam,
            max_grad_norm=max_grad_norm,
        )
        obs_td = self._augmented_tensordict(env.get_observations())
        self.alg: PPO = PPO.construct_algorithm(obs_td, env, cfg_dict, device)
        self.module = self.alg.actor

        super().__init__(arm_id=arm_id, control_hz=50.0, deployed_input_terms=deployed_terms, requires_perception_stack=False)

    def _augmented_tensordict(self, obs):
        """Build the TensorDict `rsl_rl` sees, with `_OBS_KEY` added: `policy_blind`
        concatenated with CENet's 19-dim estimate, computed under `no_grad` -- CENet
        trains via its own separate loss in `observe_transition`, not through the PPO
        actor's loss, so nothing needs gradients to flow back through this estimate."""
        from tensordict import TensorDict

        groups = obs.groups if isinstance(obs, ObsBatch) else dict(obs)
        policy_blind = groups["policy_blind"]
        with torch.no_grad():
            _, history = _extract_current_and_history(policy_blind)
            est = self.cenet.estimate(history)
        augmented = torch.cat([policy_blind, est], dim=-1)
        td = TensorDict(dict(groups), batch_size=[policy_blind.shape[0]])
        td[self._OBS_KEY] = augmented
        return td

    def act(self, obs: ObsBatch, *, deterministic: bool) -> ActionBatch:
        td = self._augmented_tensordict(obs)
        if deterministic:
            with torch.inference_mode():
                raw = self.alg.actor(td, stochastic_output=False)
            return ActionBatch(raw=raw, processed=raw)
        raw = self.alg.act(td)
        return ActionBatch(raw=raw, processed=raw)

    def observe_transition(self, transition: Transition) -> None:
        next_td = self._augmented_tensordict(transition.next_obs)
        self.alg.process_env_step(next_td, transition.reward, transition.done, transition.extras)
        self._train_cenet_step(transition)

    def _train_cenet_step(self, transition: Transition) -> None:
        current_policy_blind = transition.obs["policy_blind"]
        _, history = _extract_current_and_history(current_policy_blind)
        next_current, _ = _extract_current_and_history(transition.next_obs["policy_blind"])
        true_vel = transition.obs["critic"][..., _CRITIC_BASE_LIN_VEL_SLICE]

        loss, logs = self.cenet.loss(history, next_current, true_vel)
        self._cenet_optimizer.zero_grad()
        loss.backward()
        self._cenet_optimizer.step()
        self._last_cenet_logs = logs

    def update(self) -> dict[str, float]:
        last_obs = self._augmented_tensordict(self._env.get_observations())
        with torch.inference_mode():
            self.alg.compute_returns(last_obs)
        logs = self.alg.update()
        logs.update(self._last_cenet_logs)
        return logs

    def save(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"alg": self.alg.save(), "cenet": self.cenet.state_dict()}, path)

    def load(self, path: Path) -> None:
        checkpoint = torch.load(path, map_location=self._device)
        self.alg.load(checkpoint["alg"], load_cfg={"actor": True, "critic": True, "optimizer": False}, strict=True)
        self.cenet.load_state_dict(checkpoint["cenet"])

    def export_onnx(self, path: Path) -> None:
        """Exported module takes the real deployable input -- `policy_blind`'s raw
        495-dim tensor, exactly what a real Go2 can reconstruct on-device -- and runs
        CENet + the actor internally, so the exported graph is what actually gets
        deployed, not a stand-in that assumes the 19-dim estimate is precomputed."""
        from tensordict import TensorDict

        actor = self.alg.actor
        cenet = self.cenet
        obs_key = self._OBS_KEY

        class _EstimatorActorWrapper(torch.nn.Module):
            def __init__(self, inner_actor: torch.nn.Module, cenet_module: CENet) -> None:
                super().__init__()
                self.inner = inner_actor
                self.cenet = cenet_module

            def forward(self, policy_blind: torch.Tensor) -> torch.Tensor:
                _, history = _extract_current_and_history(policy_blind)
                est = self.cenet.estimate(history)
                augmented = torch.cat([policy_blind, est], dim=-1)
                td = TensorDict({obs_key: augmented}, batch_size=[augmented.shape[0]])
                return self.inner(td, stochastic_output=False)

        wrapper = _EstimatorActorWrapper(actor, cenet).to(self._device).eval()
        dummy = torch.zeros(1, _POLICY_BLIND_DIM, device=self._device)
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.onnx.export(wrapper, dummy, str(path), input_names=["policy_blind"], output_names=["action"], opset_version=18)
