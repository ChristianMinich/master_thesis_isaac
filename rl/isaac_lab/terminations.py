"""Termination predicates: success (reached stand-off pose), collision, fall, timeout.

`is_success` / `is_collision` / `is_fall` are plain tensor-returning predicates reused by
both the TerminationsCfg (below) and rewards.py (success/collision/fall bonuses and
penalties), so the "reached the goal" and "got a bonus for reaching the goal" logic can
never drift out of sync.
"""

from __future__ import annotations

import torch

from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.envs import mdp as base_mdp
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.utils.configclass import configclass

from rl.isaac_lab.door_geometry import target_pose_w
from rl.isaac_lab.robot_state import robot_xy_yaw

POS_TOLERANCE = 0.15
YAW_TOLERANCE = 0.17  # ~10 deg
LIN_VEL_TOLERANCE = 0.15
ANG_VEL_TOLERANCE = 0.3
BASE_CONTACT_FORCE_THRESHOLD = 1.0
FALL_GRAVITY_Z_THRESHOLD = -0.7  # projected_gravity_b.z above this (i.e. tilted) counts as a fall


def _pos_error_from(pos_w: torch.Tensor, target_xy: torch.Tensor) -> torch.Tensor:
    return torch.linalg.norm(target_xy - pos_w, dim=-1)


def _yaw_error_from(yaw: torch.Tensor, target_yaw: torch.Tensor) -> torch.Tensor:
    return torch.atan2(torch.sin(yaw - target_yaw), torch.cos(yaw - target_yaw)).abs()


def _is_success_from(pos_error: torch.Tensor, yaw_error: torch.Tensor, robot) -> torch.Tensor:
    """Shared stand-off-pose success criterion, reused as-is by obstacle_terminations.py
    (see its module docstring) so the two tasks' definition of "arrived" can never drift
    apart even though their target geometry differs."""
    lin_speed = torch.linalg.norm(robot.data.root_lin_vel_b.torch[:, :2], dim=-1)
    ang_speed = robot.data.root_ang_vel_b.torch[:, 2].abs()
    return (
        (pos_error < POS_TOLERANCE)
        & (yaw_error < YAW_TOLERANCE)
        & (lin_speed < LIN_VEL_TOLERANCE)
        & (ang_speed < ANG_VEL_TOLERANCE)
    )


def is_success(env: ManagerBasedRLEnv) -> torch.Tensor:
    pos_w, _, yaw = robot_xy_yaw(env)
    target_xy, target_yaw = target_pose_w(env.scene.env_origins)
    return _is_success_from(
        _pos_error_from(pos_w, target_xy), _yaw_error_from(yaw, target_yaw), env.scene["robot"]
    )


_resolved_base_contact_cfg: SceneEntityCfg | None = None


def _base_contact_cfg(env: ManagerBasedRLEnv) -> SceneEntityCfg:
    """Lazily resolve+cache the base-body contact sensor cfg (SceneEntityCfg.resolve() is a regex-matching
    operation the docs call out as expensive and meant to run once, not every step)."""
    global _resolved_base_contact_cfg
    if _resolved_base_contact_cfg is None:
        cfg = SceneEntityCfg("contact_forces", body_names="base")
        cfg.resolve(env.scene)
        _resolved_base_contact_cfg = cfg
    return _resolved_base_contact_cfg


def is_collision(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Base touching a wall/door/ground (a healthy stand shouldn't ever put the base in contact)."""
    sensor_cfg = _base_contact_cfg(env)
    return base_mdp.illegal_contact(env, threshold=BASE_CONTACT_FORCE_THRESHOLD, sensor_cfg=sensor_cfg) & ~is_fall(env)


def is_fall(env: ManagerBasedRLEnv) -> torch.Tensor:
    robot = env.scene["robot"]
    return robot.data.projected_gravity_b.torch[:, 2] > FALL_GRAVITY_Z_THRESHOLD


def pos_error(env: ManagerBasedRLEnv) -> torch.Tensor:
    pos_w, _, _ = robot_xy_yaw(env)
    target_xy, _ = target_pose_w(env.scene.env_origins)
    return _pos_error_from(pos_w, target_xy)


def yaw_error(env: ManagerBasedRLEnv) -> torch.Tensor:
    _, _, yaw = robot_xy_yaw(env)
    _, target_yaw = target_pose_w(env.scene.env_origins)
    return _yaw_error_from(yaw, target_yaw)


@configclass
class TerminationsCfg:
    time_out = DoneTerm(func=base_mdp.time_out, time_out=True)
    success = DoneTerm(func=is_success)
    fall = DoneTerm(func=is_fall)
    collision = DoneTerm(func=is_collision)
