"""Shared robot-pose accessor used by observations.py, rewards.py, and terminations.py."""

from __future__ import annotations

import torch

from isaaclab.assets import Articulation
from isaaclab.envs import ManagerBasedRLEnv


def robot_xy_yaw(env: ManagerBasedRLEnv) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return (pos_w [N,2], pos_local [N,2], yaw [N]) for the "robot" asset."""
    robot: Articulation = env.scene["robot"]
    pos_w = robot.data.root_pos_w.torch[:, :2]
    pos_local = pos_w - env.scene.env_origins[:, :2]
    yaw = robot.data.heading_w.torch
    return pos_w, pos_local, yaw
