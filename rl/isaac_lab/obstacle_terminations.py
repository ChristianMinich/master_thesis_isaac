"""Termination predicates for the obstacle-course task -- same shape as terminations.py's,
retargeted to obstacle_geometry.py's corridor+door. `is_collision`/`is_fall` don't depend on
room geometry at all (just the robot's own contact/orientation state), so they're reused
directly from terminations.py rather than duplicated.
"""

from __future__ import annotations

import torch

from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.envs import mdp as base_mdp
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.utils.configclass import configclass

from rl.isaac_lab.obstacle_geometry import target_pose_w
from rl.isaac_lab.robot_state import robot_xy_yaw
from rl.isaac_lab.terminations import (
    _is_success_from,
    _pos_error_from,
    _yaw_error_from,
    is_collision,
    is_fall,
)


def is_success(env: ManagerBasedRLEnv) -> torch.Tensor:
    pos_w, _, yaw = robot_xy_yaw(env)
    target_xy, target_yaw = target_pose_w(env.scene.env_origins)
    return _is_success_from(
        _pos_error_from(pos_w, target_xy), _yaw_error_from(yaw, target_yaw), env.scene["robot"]
    )


def pos_error(env: ManagerBasedRLEnv) -> torch.Tensor:
    pos_w, _, _ = robot_xy_yaw(env)
    target_xy, _ = target_pose_w(env.scene.env_origins)
    return _pos_error_from(pos_w, target_xy)


def yaw_error(env: ManagerBasedRLEnv) -> torch.Tensor:
    _, _, yaw = robot_xy_yaw(env)
    _, target_yaw = target_pose_w(env.scene.env_origins)
    return _yaw_error_from(yaw, target_yaw)


@configclass
class ObstacleTerminationsCfg:
    time_out = DoneTerm(func=base_mdp.time_out, time_out=True)
    success = DoneTerm(func=is_success)
    fall = DoneTerm(func=is_fall)
    collision = DoneTerm(func=is_collision)
