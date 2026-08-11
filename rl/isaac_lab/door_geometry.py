"""Garage bay geometry constants (ported from GarageScene) and the door-pose ->
target-pose math shared by observations.py, rewards.py, and terminations.py.

Door pose + inward normal are fixed in each env's local frame (the door itself is
static, matching GarageScene) -- only the robot's spawn is randomized. World-frame
values are recovered by adding ``scene.env_origins``.
"""

from __future__ import annotations

import math

import torch

GARAGE_HALF_X = 4.0
GARAGE_HALF_Y = 3.0
WALL_HEIGHT = 2.2
WALL_THICKNESS = 0.2
DOOR_WIDTH = 1.4
DOOR_THICKNESS = WALL_THICKNESS
DOOR_HEIGHT = WALL_HEIGHT
DOOR_COLOR = (0.45, 0.28, 0.15)

# Configurable short stand-off distance in front of the door (spec: ~0.5-1 m).
STAND_OFF_DISTANCE = 0.75

# Door center, local to each env's origin (south wall, centered on local x=0).
DOOR_LOCAL_POS = (0.0, -GARAGE_HALF_Y, DOOR_HEIGHT / 2.0)
# Inward (into-the-room) normal of the south wall.
DOOR_NORMAL_INWARD = (0.0, 1.0)

_TARGET_LOCAL_XY = (
    DOOR_LOCAL_POS[0] + DOOR_NORMAL_INWARD[0] * STAND_OFF_DISTANCE,
    DOOR_LOCAL_POS[1] + DOOR_NORMAL_INWARD[1] * STAND_OFF_DISTANCE,
)
# Facing the door means heading from the stand-off point towards the door, i.e. -normal.
_TARGET_LOCAL_YAW = math.atan2(-DOOR_NORMAL_INWARD[1], -DOOR_NORMAL_INWARD[0])


def target_pose_w(env_origins: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """World-frame (target_xy [N,2], target_yaw [N]) computed from door pose + normal + stand-off."""
    device = env_origins.device
    target_xy = env_origins[:, :2] + torch.tensor(_TARGET_LOCAL_XY, device=device)
    target_yaw = torch.full((env_origins.shape[0],), _TARGET_LOCAL_YAW, device=device)
    return target_xy, target_yaw


def door_pose_w(env_origins: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """World-frame (door_xy [N,2], inward_normal [N,2])."""
    device = env_origins.device
    door_xy = env_origins[:, :2] + torch.tensor(DOOR_LOCAL_POS[:2], device=device)
    normal = torch.tensor(DOOR_NORMAL_INWARD, device=device).expand(env_origins.shape[0], 2)
    return door_xy, normal


def min_wall_clearance(pos_xy_local: torch.Tensor) -> torch.Tensor:
    """Distance from an env-local XY position to the nearest of the four garage walls."""
    return torch.minimum(GARAGE_HALF_X - pos_xy_local[:, 0].abs(), GARAGE_HALF_Y - pos_xy_local[:, 1].abs())


def range_scan(pos_xy_local: torch.Tensor, world_angles: torch.Tensor) -> torch.Tensor:
    """Analytic proxy for a horizontal range sensor: distance from `pos_xy_local` to the nearest garage
    wall along each ray in `world_angles` (N, K). A stand-in for the project's real RTX LiDAR
    (robots/go2/sensor_manager.py) -- swap for a RayCasterCfg-driven scan for full physical fidelity;
    kept analytic here since the garage geometry is fixed and known exactly, which keeps the
    actor observation cheap and avoids per-env raycast-target wiring for four cloned wall cuboids."""
    cos_a, sin_a = torch.cos(world_angles), torch.sin(world_angles)
    px = pos_xy_local[:, 0:1].expand_as(cos_a)
    py = pos_xy_local[:, 1:2].expand_as(sin_a)
    eps = 1e-6
    t_x = torch.where(cos_a > 0, (GARAGE_HALF_X - px) / (cos_a + eps), (-GARAGE_HALF_X - px) / (cos_a - eps))
    t_y = torch.where(sin_a > 0, (GARAGE_HALF_Y - py) / (sin_a + eps), (-GARAGE_HALF_Y - py) / (sin_a - eps))
    t_x = torch.where(cos_a.abs() < eps, torch.full_like(t_x, float("inf")), t_x)
    t_y = torch.where(sin_a.abs() < eps, torch.full_like(t_y, float("inf")), t_y)
    return torch.minimum(t_x.clamp_min(0.0), t_y.clamp_min(0.0)).clamp(max=10.0)
