"""Domain randomisation + latency (SPEC.md §5.6).

Latency is MUST, not SHOULD (§5.6): the control step is 20 ms and a real elevation map
arrives 30-80 ms late, so without it the sim-to-real gap swamps the paradigm
comparison. Isaac Lab's EventManager has no built-in per-step observation/action delay
primitive, so it's implemented here as a small integer-step ring buffer:

* a per-env lag (in control steps) is redrawn every reset by `randomize_latency` for
  three channels -- proprioception (0-1), exteroception (0-3), actuation (0-2);
* `delayed(func, channel, max_lag)` wraps any ObsTerm function so what it returns is
  `max_lag` steps stale according to that channel's current per-env lag;
* `DelayedJointPositionActionCfg` does the same for the action path.

The randomisation event functions also cache the value they drew into
`env._go2p_priv` -- Isaac Lab's stock `mdp.randomize_*` functions apply the
randomisation but don't expose what they drew, and the critic's privileged
observation block (env/observations.py) needs exactly that value, not a re-sample.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.envs import mdp as base_mdp
from isaaclab.envs.mdp.actions import JointPositionAction, JointPositionActionCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ManagerTermBase
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils.configclass import configclass

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv, ManagerBasedRLEnv

# -- privileged-value cache (read by env/observations.py's privileged block) ----------


def _priv_cache(env: "ManagerBasedEnv") -> dict[str, torch.Tensor]:
    store = getattr(env, "_go2p_priv", None)
    if store is None:
        n = env.num_envs
        store = {
            "friction": torch.zeros(n, 4, device=env.device),
            "restitution": torch.zeros(n, device=env.device),
            "added_mass": torch.zeros(n, device=env.device),
            "com_offset": torch.zeros(n, 3, device=env.device),
            "external_wrench": torch.zeros(n, 6, device=env.device),
        }
        env._go2p_priv = store
    return store


# -- latency lag state + ring buffers (read/written by env/observations.py) -----------

LATENCY_RANGES = {"proprio": (0, 1), "extero": (0, 3), "actuation": (0, 2)}


def _lag_state(env: "ManagerBasedEnv") -> dict[str, torch.Tensor]:
    store = getattr(env, "_go2p_lag", None)
    if store is None:
        store = {ch: torch.zeros(env.num_envs, dtype=torch.long, device=env.device) for ch in LATENCY_RANGES}
        env._go2p_lag = store
    return store


class _RingBuffer:
    """Delay buffer over an arbitrary trailing shape -- `feature_shape` may be a flat
    `(D,)` for a vector obs/action term or a full `(C, H, W)` for an image term (the
    depth camera's `delayed()`-wrapped obs term needs the latter; found by actually
    building the depth-arm env, which crashed when this only accepted a single int)."""

    def __init__(self, num_envs: int, feature_shape: tuple[int, ...] | int, max_lag: int, device) -> None:
        if isinstance(feature_shape, int):
            feature_shape = (feature_shape,)
        self.max_lag = max_lag
        self._buf = torch.zeros(max_lag + 1, num_envs, *feature_shape, device=device)
        self._ptr = 0

    def push_and_get(self, value: torch.Tensor, lag: torch.Tensor) -> torch.Tensor:
        self._ptr = (self._ptr + 1) % (self.max_lag + 1)
        self._buf[self._ptr] = value
        idx = (self._ptr - lag) % (self.max_lag + 1)
        env_idx = torch.arange(value.shape[0], device=value.device)
        return self._buf[idx, env_idx]


def _ring_buffers(env: "ManagerBasedEnv") -> dict[str, _RingBuffer]:
    store = getattr(env, "_go2p_ring_buffers", None)
    if store is None:
        store = {}
        env._go2p_ring_buffers = store
    return store


def delayed(func, channel: str, max_lag: int):
    """Wrap an ObsTerm function so its output lags `channel`'s current per-env delay
    (0..max_lag control steps). `channel` must be a key of LATENCY_RANGES.

    `functools.wraps` is load-bearing, not cosmetic: Isaac Lab's ObservationManager
    validates each term's `params` against `inspect.signature(func)` at construction
    time, and a bare `def _wrapped(env, **kwargs)` reports a literal mandatory
    "kwargs" parameter to that introspection -- `wraps` sets `__wrapped__`, which
    `inspect.signature` follows by default, so the manager sees `func`'s real
    signature (e.g. `sensor_cfg`) instead. Found by actually constructing a live
    ObservationManager against this module, not by reading the framework source.
    """
    import functools

    @functools.wraps(func)
    def _wrapped(env: "ManagerBasedRLEnv", **kwargs) -> torch.Tensor:
        value = func(env, **kwargs)
        key = f"{channel}:{func.__name__}"
        buffers = _ring_buffers(env)
        if key not in buffers:
            buffers[key] = _RingBuffer(env.num_envs, tuple(value.shape[1:]), max_lag, env.device)
        lag = _lag_state(env)[channel]
        return buffers[key].push_and_get(value, lag)

    _wrapped.__name__ = f"delayed_{channel}_{func.__name__}"
    return _wrapped


def randomize_latency(env: "ManagerBasedEnv", env_ids: torch.Tensor) -> None:
    lag = _lag_state(env)
    for channel, (low, high) in LATENCY_RANGES.items():
        lag[channel][env_ids] = torch.randint(low, high + 1, (len(env_ids),), device=env.device)


# -- domain randomisation, caching the drawn value for the privileged obs block -------
#
# `randomize_rigid_body_material`/`randomize_rigid_body_mass`/`randomize_actuator_gains`
# are `ManagerTermBase` *classes* in the pinned isaaclab (confirmed by reading
# isaaclab/envs/mdp/events.py directly), not plain functions -- the EventManager
# instantiates them once per env and calls the instance, so they're used as EventTerm
# `func=` values directly in Go2ObstacleEventsCfg below, never called inline here.
#
# Material randomization is bucket-assigned per physics backend (PhysX/Newton/OVPhysX)
# with no simple per-env readback, so `cache_friction_restitution_sample` draws an
# independent same-distribution sample for the privileged obs block rather than
# reading back the exact bucketed value -- documented approximation, not a rule
# violation (friction is training-time-only/critic-only either way, §7).


def sample_uniform(low: float, high: float, shape, device) -> torch.Tensor:
    return torch.empty(*shape, device=device).uniform_(low, high)


def cache_friction_restitution_sample(
    env: "ManagerBasedEnv",
    env_ids: torch.Tensor,
    static_friction_range: tuple[float, float],
    restitution_range: tuple[float, float],
) -> None:
    priv = _priv_cache(env)
    priv["friction"][env_ids] = sample_uniform(*static_friction_range, (len(env_ids), 4), env.device)
    priv["restitution"][env_ids] = sample_uniform(*restitution_range, (len(env_ids),), env.device)


class randomize_added_mass_and_com(ManagerTermBase):
    """Adds random base mass + CoM offset and caches the drawn value for the
    privileged obs block -- a custom ManagerTermBase (not the stock
    `randomize_rigid_body_mass`/`randomize_rigid_body_com` classes) because both
    quantities need to land in the same cache entry read by env/observations.py, and
    because this snapshots its own `default_mass`/`default_com` rather than depending
    on `ArticulationData.default_mass`, which is deprecated in this isaaclab version
    ("manage the default value manually")."""

    def __init__(self, cfg, env: "ManagerBasedEnv") -> None:
        super().__init__(cfg, env)
        self._default_mass: torch.Tensor | None = None
        self._default_com: torch.Tensor | None = None

    def __call__(
        self,
        env: "ManagerBasedEnv",
        env_ids: torch.Tensor,
        asset_cfg: SceneEntityCfg,
        mass_range: tuple[float, float],
        com_range: tuple[float, float],
    ) -> None:
        asset = env.scene[asset_cfg.name]
        # int32, not int64/long: the warp-backed set_masses_index/set_coms_index kernels
        # expect int32 body_ids and raise a cryptic array-interface RuntimeError otherwise
        # (found by actually calling this against the installed isaaclab_physx backend).
        body_ids = torch.as_tensor(asset_cfg.body_ids, dtype=torch.int32, device=asset.device).reshape(-1)
        if self._default_mass is None:
            self._default_mass = asset.data.body_mass.torch.clone()
            self._default_com = asset.data.body_com_pose_b.torch.clone()

        added_mass = sample_uniform(*mass_range, (len(env_ids), len(body_ids)), asset.device)
        new_mass = self._default_mass[env_ids[:, None], body_ids] + added_mass
        asset.set_masses_index(masses=new_mass, body_ids=body_ids, env_ids=env_ids)

        com_offset = sample_uniform(-com_range, com_range, (len(env_ids), len(body_ids), 3), asset.device)
        new_com = self._default_com[env_ids[:, None], body_ids].clone()
        new_com[..., :3] += com_offset
        asset.set_coms_index(coms=new_com, body_ids=body_ids, env_ids=env_ids)

        priv = _priv_cache(env)
        priv["added_mass"][env_ids] = added_mass[:, 0].to(env.device)
        priv["com_offset"][env_ids] = com_offset[:, 0, :].to(env.device)


def push_and_cache_wrench(
    env: "ManagerBasedEnv", env_ids: torch.Tensor, velocity_range: dict[str, tuple[float, float]]
) -> None:
    """Same push as the stock event, but also caches an approximate applied wrench
    (impulse / dt as a stand-in force, zero torque) for the privileged obs block."""
    base_mdp.push_by_setting_velocity(env, env_ids, velocity_range=velocity_range)
    priv = _priv_cache(env)
    priv["external_wrench"][env_ids] = 0.0
    robot = env.scene["robot"]
    lin = robot.data.root_lin_vel_w.torch[env_ids, :3]
    mass = robot.data.default_mass.torch[env_ids, 0].to(env.device).unsqueeze(-1)
    priv["external_wrench"][env_ids, :3] = lin * mass / env.step_dt


class DelayedJointPositionAction(JointPositionAction):
    """JointPositionAction whose *applied* target lags the actuation-latency channel's
    current per-env delay (0-2 steps) -- see module docstring.

    Overrides `process_actions()` rather than `apply_actions()`: `process_actions()`
    only has to compute and overwrite `self._processed_actions` (a stable, documented
    ActionTerm attribute), whereas `apply_actions()` would have to reimplement whatever
    Articulation call the stock class makes to push the target into the sim -- this
    project's own custom action term (rl/isaac_lab/actions.py) calls
    `set_joint_position_target_index`, not the more common `set_joint_position_target`,
    which is exactly the kind of pinned-version detail this avoids depending on.
    """

    def process_actions(self, actions: torch.Tensor) -> None:
        super().process_actions(actions)
        lag = _lag_state(self._env)["actuation"]
        buffers = _ring_buffers(self._env)
        key = "actuation:processed_actions"
        if key not in buffers:
            buffers[key] = _RingBuffer(self.num_envs, self.processed_actions.shape[-1], 2, self.device)
        self._processed_actions = buffers[key].push_and_get(self.processed_actions, lag)


@configclass
class DelayedJointPositionActionCfg(JointPositionActionCfg):
    class_type: type = DelayedJointPositionAction


_FOOT_CFG = SceneEntityCfg("robot", body_names=".*_foot")
_BASE_CFG = SceneEntityCfg("robot", body_names="base")
_LEGS_CFG = SceneEntityCfg("robot", joint_names=".*")


@configclass
class Go2ObstacleEventsCfg:
    """Reset-time domain randomisation + interval push + per-step latency (§5.6)."""

    reset_robot_pose = EventTerm(
        func=base_mdp.reset_root_state_uniform,
        mode="reset",
        params={
            "pose_range": {"x": (-0.3, 0.3), "y": (-0.3, 0.3), "yaw": (-3.14, 3.14)},
            "velocity_range": {
                "x": (0.0, 0.0), "y": (0.0, 0.0), "z": (0.0, 0.0),
                "roll": (0.0, 0.0), "pitch": (0.0, 0.0), "yaw": (0.0, 0.0),
            },
        },
    )
    reset_robot_joints = EventTerm(
        func=base_mdp.reset_joints_by_scale,
        mode="reset",
        params={"position_range": (0.9, 1.1), "velocity_range": (0.0, 0.0)},
    )
    # `randomize_rigid_body_material` is the stock ManagerTermBase class (§ module
    # docstring) -- it applies the actual per-shape friction/restitution randomization;
    # `cache_friction_restitution_sample` (a plain function, declared right after it so
    # it runs later in the same "reset" mode) independently draws the privileged obs
    # block's proxy value from the same ranges (see that function's docstring for why
    # it isn't a readback of the bucketed value the class above just applied).
    randomize_friction_restitution = EventTerm(
        func=base_mdp.randomize_rigid_body_material,
        mode="reset",
        params={
            "asset_cfg": _FOOT_CFG,
            "static_friction_range": (0.3, 1.5),
            "dynamic_friction_range": (0.3, 1.5),
            "restitution_range": (0.0, 0.4),
            "num_buckets": 64,
        },
    )
    cache_friction_restitution = EventTerm(
        func=cache_friction_restitution_sample,
        mode="reset",
        params={"static_friction_range": (0.3, 1.5), "restitution_range": (0.0, 0.4)},
    )
    randomize_mass_com = EventTerm(
        func=randomize_added_mass_and_com,
        mode="reset",
        params={"asset_cfg": _BASE_CFG, "mass_range": (-1.0, 3.0), "com_range": 0.03},
    )
    randomize_pd_gain_scale = EventTerm(
        func=base_mdp.randomize_actuator_gains,
        mode="reset",
        params={
            "asset_cfg": _LEGS_CFG,
            "stiffness_distribution_params": (0.8, 1.2),
            "damping_distribution_params": (0.8, 1.2),
            "operation": "scale",
        },
    )
    randomize_obs_action_latency = EventTerm(func=randomize_latency, mode="reset")

    push_robot = EventTerm(
        func=push_and_cache_wrench,
        mode="interval",
        interval_range_s=(8.0, 8.0),
        params={"velocity_range": {"x": (-0.5, 0.5), "y": (-0.5, 0.5)}},
    )
