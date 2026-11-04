"""PPO adapter (§4, §11) -- realizes run-matrix arms A0 (scan) and A1 (blind); A4
(symmetry aug) and A2 (depth) are the same class with a different `obs_group` /
`actor_hidden_dims` in configs/agent/*.yaml, not separate code.

Wraps `rsl_rl.algorithms.PPO` directly via its own `PPO.construct_algorithm(obs, env,
cfg, device)` factory (§1: "use rsl_rl", not a reimplementation) rather than
`rsl_rl.runners.OnPolicyRunner` -- OnPolicyRunner owns its own env loop internally
(`runner.learn(...)`), which doesn't fit the Agent protocol's externally-driven
act()/observe_transition()/update() contract (§4's design note: "the trainer calls
update() on a cadence the agent declares"). `construct_algorithm` is the exact same
call `OnPolicyRunner.__init__` makes internally to build its models/storage -- this
class only replaces the loop `OnPolicyRunner.learn()` drives, not the model
construction, which is why the pinned rsl_rl's actual API (confirmed by reading
rsl_rl/algorithms/ppo.py and rsl_rl/runners/on_policy_runner.py directly against the
installed package -- there is no standalone `ActorCritic` class in this version, only
per-model-family `MLPModel`/`CNNModel`/`RNNModel` built from a `TensorDict` + an
`obs_groups` mapping) was reachable without reimplementing it.

`rl/isaac_lab/train.py`'s existing OnPolicyRunner-based launch recipe is untouched.
"""

from __future__ import annotations

from pathlib import Path

import torch

from go2_paradigms.agents.base import BaseAgent
from go2_paradigms.core.interfaces import DEPLOYABLE
from go2_paradigms.core.registry import AGENTS
from go2_paradigms.core.types import ActionBatch, ObsBatch, Transition

# Deployed input terms per obs_group -- the actor never sees the critic's group, so this
# is what assert_deployable() (§7) checks, not the critic's privileged 31-dim block.
_ACTOR_TERMS_BY_GROUP: dict[str, frozenset[str]] = {
    "policy_blind": frozenset(DEPLOYABLE & {"base_ang_vel", "projected_gravity", "joint_pos_rel", "joint_vel_rel", "last_action", "velocity_commands"}),
    "policy_scan": frozenset(
        (DEPLOYABLE & {"base_ang_vel", "projected_gravity", "joint_pos_rel", "joint_vel_rel", "last_action", "velocity_commands"})
        | {"height_scan"}
    ),
    "policy_depth": frozenset(
        (DEPLOYABLE & {"base_ang_vel", "projected_gravity", "joint_pos_rel", "joint_vel_rel", "last_action", "velocity_commands"})
        | {"depth_image"}
    ),
}


def _build_runner_cfg_dict(
    *,
    obs_group: str,
    critic_group: str,
    num_steps_per_env: int,
    actor_hidden_dims: tuple[int, ...],
    critic_hidden_dims: tuple[int, ...],
    activation: str,
    init_noise_std: float,
    clip_param: float,
    entropy_coef: float,
    num_learning_epochs: int,
    num_mini_batches: int,
    learning_rate: float,
    schedule: str,
    desired_kl: float,
    gamma: float,
    lam: float,
    max_grad_norm: float,
) -> dict:
    """Build the plain dict `PPO.construct_algorithm` expects, via this project's own
    already-validated `isaaclab_rl.rsl_rl` config classes (same ones
    rl/isaac_lab/agents/rsl_rl_ppo_cfg.py uses) rather than hand-rolling the dict shape."""
    import importlib.metadata as metadata

    from isaaclab_rl.rsl_rl import (
        RslRlMLPModelCfg,
        RslRlOnPolicyRunnerCfg,
        RslRlPpoAlgorithmCfg,
        handle_deprecated_rsl_rl_cfg,
    )

    runner_cfg = RslRlOnPolicyRunnerCfg(
        num_steps_per_env=num_steps_per_env,
        max_iterations=1,  # unused here -- update() is called externally, not runner.learn()
        save_interval=1,
        experiment_name="go2_paradigms_ppo",
        empirical_normalization=False,
        obs_groups={"actor": [obs_group], "critic": [critic_group]},
        actor=RslRlMLPModelCfg(
            hidden_dims=list(actor_hidden_dims),
            activation=activation,
            obs_normalization=True,
            distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=init_noise_std),
        ),
        critic=RslRlMLPModelCfg(
            hidden_dims=list(critic_hidden_dims),
            activation=activation,
            obs_normalization=True,
        ),
        algorithm=RslRlPpoAlgorithmCfg(
            value_loss_coef=1.0,
            use_clipped_value_loss=True,
            clip_param=clip_param,
            entropy_coef=entropy_coef,
            num_learning_epochs=num_learning_epochs,
            num_mini_batches=num_mini_batches,
            learning_rate=learning_rate,
            schedule=schedule,
            gamma=gamma,
            lam=lam,
            desired_kl=desired_kl,
            max_grad_norm=max_grad_norm,
        ),
    )
    # Migrates the RslRlMLPModelCfg's deprecated stochastic/init_noise_std fields into
    # distribution_cfg (or strips them) depending on the installed rsl-rl-lib version --
    # required: without it, .to_dict() carries a leftover `stochastic=MISSING` that
    # MLPModel.__init__ no longer accepts (found by actually constructing a live agent).
    runner_cfg = handle_deprecated_rsl_rl_cfg(runner_cfg, metadata.version("rsl-rl-lib"))
    cfg_dict = runner_cfg.to_dict()
    # OnPolicyRunner._configure_multi_gpu() normally sets this before construct_algorithm
    # runs; single-GPU/no-distributed here (confirmed by reading that method directly),
    # so it's just None -- not a field on RslRlOnPolicyRunnerCfg at all.
    cfg_dict["multi_gpu"] = None
    return cfg_dict


@AGENTS.register("ppo")
class PPOAgent(BaseAgent):
    def __init__(
        self,
        *,
        arm_id: str,
        obs_group: str,
        critic_group: str,
        env,
        num_steps_per_env: int = 24,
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
        """`env` must already speak rsl_rl's VecEnv protocol -- i.e. a raw
        `ManagerBasedRLEnv` wrapped in `isaaclab_rl.rsl_rl.RslRlVecEnvWrapper`, exactly
        as `rl/isaac_lab/train.py` builds it. `PPO.construct_algorithm` needs a live env
        (for `num_envs`/`num_actions`) and a `TensorDict` observation sample (for model
        input-shape inference) to build the actor/critic models, so those can't be
        deferred to `act()` the way a framework-agnostic Agent constructor normally would.
        """
        from rsl_rl.algorithms import PPO

        self.obs_group = obs_group
        self.critic_group = critic_group
        self._device = device
        self._env = env

        deployed_terms = _ACTOR_TERMS_BY_GROUP.get(obs_group)
        if deployed_terms is None:
            raise ValueError(f"unknown obs_group {obs_group!r}; add it to _ACTOR_TERMS_BY_GROUP")
        requires_perception_stack = "height_scan" in deployed_terms

        cfg_dict = _build_runner_cfg_dict(
            obs_group=obs_group,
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
        obs = env.get_observations()
        self.alg: PPO = PPO.construct_algorithm(obs, env, cfg_dict, device)
        self.module = self.alg.actor

        super().__init__(
            arm_id=arm_id,
            control_hz=50.0,
            deployed_input_terms=deployed_terms,
            requires_perception_stack=requires_perception_stack,
        )

    def _as_tensordict(self, obs: ObsBatch):
        from tensordict import TensorDict

        return TensorDict(dict(obs.groups), batch_size=[obs.num_envs])

    def act(self, obs: ObsBatch, *, deterministic: bool) -> ActionBatch:
        td = self._as_tensordict(obs)
        if deterministic:
            with torch.inference_mode():
                raw = self.alg.actor(td, stochastic_output=False)
            return ActionBatch(raw=raw, processed=raw)
        raw = self.alg.act(td)
        return ActionBatch(raw=raw, processed=raw)

    def observe_transition(self, transition: Transition) -> None:
        next_td = self._as_tensordict(transition.next_obs)
        self.alg.process_env_step(next_td, transition.reward, transition.done, transition.extras)

    def update(self) -> dict[str, float]:
        # env.get_observations() already returns rsl_rl's native TensorDict -- unlike
        # act()/observe_transition(), which take this project's own ObsBatch and must
        # convert, there's nothing to convert here.
        last_obs = self._env.get_observations()
        with torch.inference_mode():
            self.alg.compute_returns(last_obs)
        return self.alg.update()

    def save(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.alg.save(), path)

    def load(self, path: Path) -> None:
        checkpoint = torch.load(path, map_location=self._device)
        self.alg.load(checkpoint, load_cfg={"actor": True, "critic": True, "optimizer": False}, strict=True)

    def export_onnx(self, path: Path) -> None:
        """isaaclab_rl.rsl_rl.exporter's `_OnnxPolicyExporter` assumes the legacy
        `ActorCritic.actor` shape (a plain MLP taking a flat tensor) -- confirmed by
        reading that module directly, it calls `self.actor(x)` with a bare tensor, which
        the pinned rsl_rl's `MLPModel` (TensorDict-in) doesn't accept. Since this actor
        only ever reads one obs group (`obs_groups={"actor": [obs_group]}`), the fix is
        a small wrapper translating a flat tensor into that one-key TensorDict, not the
        stock exporter."""
        from tensordict import TensorDict

        actor = self.alg.actor
        obs_dim = self._env.get_observations()[self.obs_group].shape[-1]
        obs_group = self.obs_group

        class _FlatObsWrapper(torch.nn.Module):
            def __init__(self, inner: torch.nn.Module) -> None:
                super().__init__()
                self.inner = inner

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                td = TensorDict({obs_group: x}, batch_size=[x.shape[0]])
                return self.inner(td, stochastic_output=False)

        wrapper = _FlatObsWrapper(actor).to(self._device).eval()
        dummy = torch.zeros(1, obs_dim, device=self._device)
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.onnx.export(wrapper, dummy, str(path), input_names=["obs"], output_names=["action"], opset_version=18)
