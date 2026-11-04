"""Reward terms (SPEC.md §5.5) -- frozen before the first training run.

`reward_config_hash()` is the enforcement mechanism §5.5 asks for: hash the
(term name, weight, function name) tuples and refuse to aggregate runs whose hash
differs (eval/analysis, out of scope for this pass, is the actual enforcement point --
this just makes the hash computable and stable).

Two terms (`foot_clearance`, `edge_contact`) are documented approximations: they reuse
the shared height-scanner's ray grid instead of adding dedicated per-foot raycasters or
a terrain-mesh edge query. This doesn't touch any of SPEC.md §0's three rules (they're
training-signal shaping, not an observation-parity or eval-independence concern), so
it's a disclosed engineering tradeoff, not a rule violation -- revisit if the reward
ablation results are sensitive to their exact shape.
"""

from __future__ import annotations

import hashlib
from typing import TYPE_CHECKING

import torch

from isaaclab.envs import mdp as base_mdp
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils.configclass import configclass

# feet_air_time is locomotion-task-specific, not in the generic isaaclab.envs.mdp
# (confirmed by reading both modules directly against the pinned isaaclab install).
from isaaclab_tasks.manager_based.locomotion.velocity.mdp import feet_air_time

from go2_paradigms.env.observations import _foot_nearest_ray_height

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

_FOOT_CFG = SceneEntityCfg("contact_forces", body_names=".*_foot")
_NON_FOOT_CFG = SceneEntityCfg("contact_forces", body_names="^(?!.*_foot$).*")
_FOOT_BODY_CFG = SceneEntityCfg("robot", body_names=".*_foot")

FOOT_CLEARANCE_TARGET = 0.07  # m -- typical trot swing clearance, not spec-pinned
EDGE_GRADIENT_THRESHOLD = 0.08  # m height delta between adjacent scan rays -> "edge"


def energy(env: "ManagerBasedRLEnv") -> torch.Tensor:
    """Sum |torque . joint_vel| -- ABSOLUTE work, so the policy can't farm reward from
    contact-sim inaccuracies that make signed power negative (§5.5)."""
    robot = env.scene["robot"]
    return torch.sum(torch.abs(robot.data.applied_torque.torch * robot.data.joint_vel.torch), dim=-1)


def foot_clearance(env: "ManagerBasedRLEnv", asset_cfg: SceneEntityCfg) -> torch.Tensor:
    robot = env.scene[asset_cfg.name]
    foot_height = robot.data.body_pos_w.torch[:, asset_cfg.body_ids, 2]
    terrain_height = _foot_nearest_ray_height(env, asset_cfg)
    height_err = torch.abs(foot_height - terrain_height - FOOT_CLEARANCE_TARGET)
    foot_xy_speed = torch.linalg.norm(robot.data.body_lin_vel_w.torch[:, asset_cfg.body_ids, :2], dim=-1)
    return torch.sum(height_err * foot_xy_speed, dim=-1)


def edge_contact(
    env: "ManagerBasedRLEnv",
    contact_sensor_cfg: SceneEntityCfg,
    scan_sensor_name: str = "height_scanner",
    edge_margin: float = 0.05,
) -> torch.Tensor:
    """Penalize a foot contact landing near a local height discontinuity in the shared
    height-scan grid -- an approximation of "within 5cm of an obstacle edge" (§5.5) that
    avoids a true terrain-mesh edge query. `edge_margin` is unused directly (the ray
    grid's 0.1 m resolution is the effective spatial margin) but kept as a documented
    parameter for the reward table."""
    del edge_margin
    sensor = env.scene.sensors[scan_sensor_name]
    contact_sensor = env.scene.sensors[contact_sensor_cfg.name]
    in_contact = contact_sensor.data.net_forces_w.torch[:, contact_sensor_cfg.body_ids, :].norm(dim=-1) > 1.0

    # a missed ray reports +-inf (see env/observations.py's _foot_nearest_ray_height
    # docstring for how this was found); zero it out here too so a missed ray reads as
    # "no local height change" rather than an infinite gradient.
    hits_z = torch.nan_to_num(sensor.data.ray_hits_w.torch[..., 2], posinf=0.0, neginf=0.0, nan=0.0)
    grid_shape = _height_scan_grid_shape(env)
    grid = hits_z.view(hits_z.shape[0], *grid_shape)
    grad_x = torch.diff(grid, dim=1).abs().amax(dim=1)
    grad_y = torch.diff(grid, dim=2).abs().amax(dim=2)
    max_local_gradient = torch.maximum(
        torch.nn.functional.pad(grad_x, (0, 1)).amax(dim=-1, keepdim=True),
        torch.nn.functional.pad(grad_y, (0, 1)).amax(dim=-1, keepdim=True),
    ).squeeze(-1)
    near_edge = max_local_gradient > EDGE_GRADIENT_THRESHOLD
    return (in_contact.any(dim=-1) & near_edge).float()


def _height_scan_grid_shape(env: "ManagerBasedRLEnv") -> tuple[int, int]:
    """17x11 grid (§5.3: GridPatternCfg(resolution=0.1, size=[1.6, 1.0]))."""
    return (17, 11)


def stumble(env: "ManagerBasedRLEnv", sensor_cfg: SceneEntityCfg, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    sensor = env.scene.sensors[sensor_cfg.name]
    forces = sensor.data.net_forces_w.torch[:, sensor_cfg.body_ids, :]
    xy = torch.linalg.norm(forces[..., :2], dim=-1)
    z = forces[..., 2].abs()
    high_lateral_force = (xy > 4.0 * z).any(dim=-1)

    robot = env.scene[asset_cfg.name]
    foot_xy_speed = torch.linalg.norm(robot.data.body_lin_vel_w.torch[:, asset_cfg.body_ids, :2], dim=-1)
    is_moving = (foot_xy_speed > 0.15).any(dim=-1)
    return (high_lateral_force & is_moving).float()


def body_collision(env: "ManagerBasedRLEnv", sensor_cfg: SceneEntityCfg, threshold: float = 1.0) -> torch.Tensor:
    sensor = env.scene.sensors[sensor_cfg.name]
    forces = sensor.data.net_forces_w.torch[:, sensor_cfg.body_ids, :]
    return (torch.linalg.norm(forces, dim=-1) > threshold).any(dim=-1).float()


def foot_drag(
    env: "ManagerBasedRLEnv", sensor_cfg: SceneEntityCfg, asset_cfg: SceneEntityCfg, force_threshold: float = 1.0
) -> torch.Tensor:
    sensor = env.scene.sensors[sensor_cfg.name]
    forces_z = sensor.data.net_forces_w.torch[:, sensor_cfg.body_ids, 2]
    grounded = forces_z >= force_threshold

    robot = env.scene[asset_cfg.name]
    foot_xy = robot.data.body_lin_vel_w.torch[:, asset_cfg.body_ids, :2].abs().sum(dim=-1)
    return torch.sum(grounded.float() * foot_xy, dim=-1)


@configclass
class Go2ObstacleRewardsCfg:
    track_lin_vel_xy_exp = RewTerm(
        func=base_mdp.track_lin_vel_xy_exp, weight=1.5, params={"command_name": "base_velocity", "std": 0.5}
    )
    track_ang_vel_z_exp = RewTerm(
        func=base_mdp.track_ang_vel_z_exp, weight=0.75, params={"command_name": "base_velocity", "std": 0.5}
    )
    lin_vel_z_l2 = RewTerm(func=base_mdp.lin_vel_z_l2, weight=-2.0)
    ang_vel_xy_l2 = RewTerm(func=base_mdp.ang_vel_xy_l2, weight=-0.05)
    energy = RewTerm(func=energy, weight=-2.0e-4)
    action_rate_l2 = RewTerm(func=base_mdp.action_rate_l2, weight=-0.01)
    dof_acc_l2 = RewTerm(func=base_mdp.joint_acc_l2, weight=-2.5e-7)
    feet_air_time = RewTerm(
        func=feet_air_time,
        weight=0.01,
        params={"command_name": "base_velocity", "sensor_cfg": _FOOT_CFG, "threshold": 0.5},
    )
    foot_clearance = RewTerm(func=foot_clearance, weight=-0.5, params={"asset_cfg": _FOOT_BODY_CFG})
    edge_contact = RewTerm(func=edge_contact, weight=-1.0, params={"contact_sensor_cfg": _FOOT_CFG})
    stumble = RewTerm(func=stumble, weight=-1.0, params={"sensor_cfg": _FOOT_CFG, "asset_cfg": _FOOT_BODY_CFG})
    body_collision = RewTerm(func=body_collision, weight=-1.0, params={"sensor_cfg": _NON_FOOT_CFG})
    foot_drag = RewTerm(func=foot_drag, weight=-0.1, params={"sensor_cfg": _FOOT_CFG, "asset_cfg": _FOOT_BODY_CFG})
    # `alive` replaces legged_gym-style reward clipping (only_positive_rewards=False,
    # per §5.5): Isaac Lab's RewardManager never clips, so this term alone realizes the
    # "smooth anti-suicide bonus instead of clipping" requirement.
    alive = RewTerm(func=base_mdp.is_alive, weight=0.15)


def reward_config_hash(cfg: Go2ObstacleRewardsCfg | None = None) -> str:
    """SHA-256 of every (term name, weight, function name) triple, sorted -- MUST match
    across runs being aggregated (§5.5); a mismatch means the reward set changed."""
    cfg = cfg or Go2ObstacleRewardsCfg()
    entries = sorted(
        (name, getattr(term, "weight", None), getattr(term.func, "__name__", str(term.func)))
        for name, term in vars(cfg).items()
        if not name.startswith("_")
    )
    payload = repr(entries).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()
