"""Corridor geometry for the obstacle-course task (obstacle_course_env_cfg.py): a longer
room than door_nav's DoorNavSceneCfg, with a slalom, a step-over barrier, and a
ramp-platform-ramp climb standing between the robot's spawn zone and the door -- so
reaching the door means actually locomoting over/around real obstacles, not just issuing
velocity commands to a pretrained flat-terrain policy (see door_geometry.py's task for
that). Same target-pose-from-doorway math as door_geometry.py, just re-derived for a door
in the *north* wall (robot travels +y from spawn to door) instead of the south wall.

Layout along y (spawn at the south end, door at the north end):
    spawn zone        [-6.0, -4.0]
    slalom (2 pillars)  -3.0, -1.6   (go *around*)
    step-over barrier   -0.4         (go *over*, low)
    ramp up             0.6  -> 1.6  (go *over*, climb)
    platform             1.6 -> 3.2
    ramp down            3.2 -> 4.2
    clear zone / door   4.2 -> 6.0 (door), stand-off target at 6.0 - 0.75
"""

from __future__ import annotations

import math
import os

import torch

CORRIDOR_HALF_X = 2.5  # meters, +/- extent along X (5m wide)
CORRIDOR_HALF_Y = 6.0  # meters, +/- extent along Y (12m long)
WALL_HEIGHT = 2.0
WALL_THICKNESS = 0.2
DOORWAY_WIDTH = 1.2
DOOR_THICKNESS = WALL_THICKNESS
DOOR_HEIGHT = WALL_HEIGHT
DOOR_COLOR = (0.45, 0.28, 0.15)

STAND_OFF_DISTANCE = 0.75

# Door in the *north* wall (local y = +CORRIDOR_HALF_Y) -- door_geometry.py's room instead
# puts it in the south wall; the target-pose derivation is identical, just mirrored.
DOORWAY_LOCAL_POS = (0.0, CORRIDOR_HALF_Y, WALL_HEIGHT / 2.0)
DOORWAY_NORMAL_INWARD = (0.0, -1.0)

_TARGET_LOCAL_XY = (
    DOORWAY_LOCAL_POS[0] + DOORWAY_NORMAL_INWARD[0] * STAND_OFF_DISTANCE,
    DOORWAY_LOCAL_POS[1] + DOORWAY_NORMAL_INWARD[1] * STAND_OFF_DISTANCE,
)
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


# -- spawn zone: behind the slalom, so every episode must actually traverse the course --
SPAWN_Y_MIN = -(CORRIDOR_HALF_Y - 0.6)  # -5.4
SPAWN_Y_MAX = -4.0

# -- slalom: two pillars offset in x, forcing a weave (go *around*) --
PILLAR_SIZE = (0.3, 0.3, WALL_HEIGHT)
PILLAR_LAYOUT: list[tuple[float, float]] = [(-1.3, -3.0), (1.3, -1.6)]  # (x, y) local

# -- step-over barrier: low, spans almost the full corridor width so it can't be walked --
# -- around, only stepped over --
BARRIER_Y = -0.4
# Overridable via OBSTACLE_BARRIER_HEIGHT for a height curriculum across *training runs*
# (not a live in-episode CurriculumTermCfg): a teacher that had otherwise learned to walk
# (see obstacle_rewards.py's velocity_towards_target docstring) walked straight into the
# full-height barrier and stopped there, identically, across 1500 further iterations and
# a 100x stronger feet_air_time incentive -- it never once experiences a successful
# crossing to reinforce, at any barrier height it's been trained against so far. Morphing
# the already-spawned PhysX collider live across a replicated (num_envs-cloned) scene is
# its own can of worms, so instead each curriculum stage is a separate `train.py --resume`
# run launched with this env var set progressively higher, chaining checkpoints the same
# way the feet_air_time fix already validated works across a reward/task change mid-run.
BARRIER_HEIGHT = float(os.environ.get("OBSTACLE_BARRIER_HEIGHT", "0.15"))
BARRIER_THICKNESS = 0.15
BARRIER_WIDTH = 2 * CORRIDOR_HALF_X - 2 * WALL_THICKNESS

# -- ramp up / flat platform / ramp down: a real climb, gentle enough (~16 deg) to be --
# -- learnable, spanning the full width so it can't be walked around either --
# Overridable via OBSTACLE_RAMP_RISE for the same reason/mechanism as BARRIER_HEIGHT above
# (see its comment): once the barrier-crossing curriculum let the teacher clear that
# obstacle, it walked straight past it into the ramp's base and stalled there instead --
# same "never experiences a successful crossing to reinforce" problem, one obstacle later.
RAMP_WIDTH = 2 * CORRIDOR_HALF_X - 2 * WALL_THICKNESS
RAMP_RUN = 1.0
RAMP_RISE = float(os.environ.get("OBSTACLE_RAMP_RISE", "0.28"))
RAMP_THICKNESS = 0.1
RAMP1_Y_START = 0.6
PLATFORM_Y_START = RAMP1_Y_START + RAMP_RUN  # 1.6
PLATFORM_Y_END = PLATFORM_Y_START + 1.6  # 3.2
RAMP2_Y_START = PLATFORM_Y_END  # 3.2
PLATFORM_HEIGHT = RAMP_RISE

# -- checkpoint thresholds for obstacle_rewards.py's obstacle_checkpoint_bonus: local-y --
# -- crossing points marking "past the slalom" / "past the barrier" / "past the ramp --
# -- climb", each a bit beyond the obstacle's own far edge so the bonus fires only once --
# -- genuinely clear of it. --
CHECKPOINT_SLALOM_Y = PILLAR_LAYOUT[1][1] + 0.6  # -1.0, past the second (northmost) pillar
CHECKPOINT_BARRIER_Y = BARRIER_Y + BARRIER_THICKNESS  # -0.25, past the barrier's far edge
CHECKPOINT_RAMP_Y = RAMP2_Y_START + RAMP_RUN + 0.3  # 4.5, past the ramp-down's far edge
CHECKPOINT_BONUS = 20.0
