"""Room geometry constants (ported from RoomScene -- the other of the project's two door
scenes, GarageScene's closed-door bay being the first) and the door-pose -> target-pose
math shared by observations.py, rewards.py, and terminations.py.

RoomScene's own doorway is a physically open gap (no door leaf) -- but "position in front
of the door and stop" needs an actual door object to approach and not pass through, so a
closed door leaf (sized to this room's DOORWAY_WIDTH/WALL_HEIGHT, GarageScene-style) is
added in scene_cfg.py on top of RoomScene's layout. The door position is fixed per env
(south wall, local x=0) and used as the anchor for target-pose computation. Only the
robot's spawn is randomized. World-frame values are recovered by adding scene.env_origins.
"""

from __future__ import annotations

import math

import torch

ROOM_HALF_X = 4.0
ROOM_HALF_Y = 3.0
WALL_HEIGHT = 2.0
WALL_THICKNESS = 0.2
DOORWAY_WIDTH = 1.2
DOOR_THICKNESS = WALL_THICKNESS
DOOR_HEIGHT = WALL_HEIGHT
DOOR_COLOR = (0.45, 0.28, 0.15)

# Configurable short stand-off distance in front of the doorway (spec: ~0.5-1 m).
STAND_OFF_DISTANCE = 0.75

# Doorway center, local to each env's origin (south wall, centered on local x=0).
DOORWAY_LOCAL_POS = (0.0, -ROOM_HALF_Y, WALL_HEIGHT / 2.0)
# Inward (into-the-room) normal of the south wall.
DOORWAY_NORMAL_INWARD = (0.0, 1.0)

_TARGET_LOCAL_XY = (
    DOORWAY_LOCAL_POS[0] + DOORWAY_NORMAL_INWARD[0] * STAND_OFF_DISTANCE,
    DOORWAY_LOCAL_POS[1] + DOORWAY_NORMAL_INWARD[1] * STAND_OFF_DISTANCE,
)
# Facing the doorway means heading from the stand-off point towards it, i.e. -normal.
_TARGET_LOCAL_YAW = math.atan2(-DOORWAY_NORMAL_INWARD[1], -DOORWAY_NORMAL_INWARD[0])


def target_pose_w(env_origins: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """World-frame (target_xy [N,2], target_yaw [N]) computed from doorway pose + normal + stand-off."""
    device = env_origins.device
    target_xy = env_origins[:, :2] + torch.tensor(_TARGET_LOCAL_XY, device=device)
    target_yaw = torch.full((env_origins.shape[0],), _TARGET_LOCAL_YAW, device=device)
    return target_xy, target_yaw


def door_pose_w(env_origins: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """World-frame (doorway_xy [N,2], inward_normal [N,2])."""
    device = env_origins.device
    door_xy = env_origins[:, :2] + torch.tensor(DOORWAY_LOCAL_POS[:2], device=device)
    normal = torch.tensor(DOORWAY_NORMAL_INWARD, device=device).expand(env_origins.shape[0], 2)
    return door_xy, normal
