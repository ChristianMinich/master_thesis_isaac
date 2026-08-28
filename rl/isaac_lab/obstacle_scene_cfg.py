"""Obstacle-course scene: a longer corridor room than DoorNavSceneCfg's (see
obstacle_geometry.py), with a slalom, a step-over barrier, and a ramp-platform-ramp climb
standing between the robot's spawn zone and the door. Built for obstacle_course_env_cfg.py's
direct joint-actuator action space, where reaching the door means actually locomoting
over/around these, not issuing velocity commands to a pretrained flat-terrain policy.

Reuses DoorNavSceneCfg's authoring style: walls/door as primitive Cube colliders (same
closed-door-leaf reasoning), obstacles as primitive Cube colliders too -- no referenced
furniture assets here, so (unlike DoorNavSceneCfg) there's no post-spawn collision-fixup
event needed; every prim in this scene has real collision from the moment it's spawned.

Ramp geometry: each ramp is a single box, its long axis tilted by
atan2(rise, run) about local X so its two ends meet the floor and the platform exactly
(box length == the horizontal run, not the slope hypotenuse -- rotating a run-length box by
theta = atan2(rise, run) about its own center lands its endpoints exactly (+-run/2, +-rise/2)
away from center, which is exactly the ground/platform junction points -- see the derivation
in _ramp_cfg). The ramp's own thickness is bled slightly into the floor/platform at each end
rather than solved for exactly, same crude-but-adequate approximation the project's other
scenes use for wall/door geometry.
"""

from __future__ import annotations

import math

import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.utils.configclass import configclass

from rl.isaac_lab.obstacle_geometry import (
    BARRIER_HEIGHT,
    BARRIER_THICKNESS,
    BARRIER_WIDTH,
    BARRIER_Y,
    CORRIDOR_HALF_X,
    CORRIDOR_HALF_Y,
    DOOR_HEIGHT,
    DOOR_THICKNESS,
    DOORWAY_WIDTH,
    PILLAR_LAYOUT,
    PILLAR_SIZE,
    PLATFORM_HEIGHT,
    PLATFORM_Y_END,
    PLATFORM_Y_START,
    RAMP1_Y_START,
    RAMP2_Y_START,
    RAMP_RISE,
    RAMP_RUN,
    RAMP_THICKNESS,
    RAMP_WIDTH,
    WALL_HEIGHT,
    WALL_THICKNESS,
)
from rl.isaac_lab.robot_cfg import build_go2_articulation_cfg
from rl.isaac_lab.sensors import build_lidar_cfg

_TARGET_PRIM_EXPRS = (
    "{ENV_REGEX_NS}/Wall.*",
    "{ENV_REGEX_NS}/Door",
    "{ENV_REGEX_NS}/Pillar.*",
    "{ENV_REGEX_NS}/Barrier",
    "{ENV_REGEX_NS}/Ramp.*",
    "{ENV_REGEX_NS}/Platform",
)


def _box_cfg(prim_path: str, pos: tuple[float, float, float], size: tuple[float, float, float]) -> AssetBaseCfg:
    return AssetBaseCfg(
        prim_path=prim_path,
        spawn=sim_utils.CuboidCfg(
            size=size,
            collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=True),
        ),
        init_state=AssetBaseCfg.InitialStateCfg(pos=pos),
    )


def _rot_x(angle_rad: float) -> tuple[float, float, float, float]:
    """Quaternion (w, x, y, z) for a rotation of angle_rad about the local X axis."""
    return (math.cos(angle_rad / 2.0), math.sin(angle_rad / 2.0), 0.0, 0.0)


def _ramp_cfg(
    prim_path: str, y_start: float, run: float, rise: float, width: float, thickness: float, ascending: bool
) -> AssetBaseCfg:
    """A single tilted box spanning `run` meters of horizontal travel and `rise` meters of
    height. `ascending=True` climbs from y_start (z=0) to y_start+run (z=rise); False
    descends from y_start (z=rise) to y_start+run (z=0)."""
    theta = math.atan2(rise, run)
    y_center = y_start + run / 2.0
    z_center = rise / 2.0
    return AssetBaseCfg(
        prim_path=prim_path,
        spawn=sim_utils.CuboidCfg(
            size=(width, run, thickness),
            collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=True),
        ),
        init_state=AssetBaseCfg.InitialStateCfg(
            pos=(0.0, y_center, z_center), rot=_rot_x(theta if ascending else -theta)
        ),
    )


# Wall/door layout, precomputed at module scope (mirrors DoorNavSceneCfg's own pattern) so
# the @configclass body below only assigns Cfg fields -- configclass reflects on class-body
# assignments, so stray scratch variables there would risk being picked up as (mis-typed)
# dataclass fields. Door is in the *north* wall here (see obstacle_geometry.py).
_HX, _HY, _T, _H = CORRIDOR_HALF_X, CORRIDOR_HALF_Y, WALL_THICKNESS, WALL_HEIGHT
_DOOR_HALF = DOORWAY_WIDTH / 2.0
_Z_CENTER = _H / 2.0
_NORTH_SEGMENT_WIDTH = _HX - _DOOR_HALF


@configclass
class ObstacleCourseSceneCfg(InteractiveSceneCfg):
    """Go2 in a long corridor room: slalom, step-over barrier, and a ramp climb between
    spawn and a doored north wall, cloned across num_envs parallel environments."""

    ground = AssetBaseCfg(
        prim_path="/World/ground",
        spawn=sim_utils.GroundPlaneCfg(),
    )

    robot = build_go2_articulation_cfg(prim_path="{ENV_REGEX_NS}/Robot")

    contact_forces = ContactSensorCfg(prim_path="{ENV_REGEX_NS}/Robot/.*", history_length=3, track_air_time=True)
    lidar = build_lidar_cfg(target_prim_exprs=_TARGET_PRIM_EXPRS)

    # -- corridor walls, door gap in the north wall --
    wall_south = _box_cfg("{ENV_REGEX_NS}/WallSouth", (0.0, -_HY, _Z_CENTER), (2 * _HX + 2 * _T, _T, _H))
    wall_north_west = _box_cfg(
        "{ENV_REGEX_NS}/WallNorthWest",
        (-(_DOOR_HALF + _NORTH_SEGMENT_WIDTH / 2.0), _HY, _Z_CENTER),
        (_NORTH_SEGMENT_WIDTH, _T, _H),
    )
    wall_north_east = _box_cfg(
        "{ENV_REGEX_NS}/WallNorthEast",
        (_DOOR_HALF + _NORTH_SEGMENT_WIDTH / 2.0, _HY, _Z_CENTER),
        (_NORTH_SEGMENT_WIDTH, _T, _H),
    )
    wall_east = _box_cfg("{ENV_REGEX_NS}/WallEast", (_HX, 0.0, _Z_CENTER), (_T, 2 * _HY, _H))
    wall_west = _box_cfg("{ENV_REGEX_NS}/WallWest", (-_HX, 0.0, _Z_CENTER), (_T, 2 * _HY, _H))

    door = _box_cfg("{ENV_REGEX_NS}/Door", (0.0, _HY, _Z_CENTER), (DOORWAY_WIDTH, DOOR_THICKNESS, DOOR_HEIGHT))

    sky_light = AssetBaseCfg(
        prim_path="/World/skyLight",
        spawn=sim_utils.DomeLightCfg(intensity=1000.0, color=(0.9, 0.9, 0.95)),
    )

    # -- slalom: go *around* --
    pillar_a = _box_cfg("{ENV_REGEX_NS}/PillarA", (PILLAR_LAYOUT[0][0], PILLAR_LAYOUT[0][1], WALL_HEIGHT / 2.0), PILLAR_SIZE)
    pillar_b = _box_cfg("{ENV_REGEX_NS}/PillarB", (PILLAR_LAYOUT[1][0], PILLAR_LAYOUT[1][1], WALL_HEIGHT / 2.0), PILLAR_SIZE)

    # -- step-over barrier: go *over*, low --
    barrier = _box_cfg(
        "{ENV_REGEX_NS}/Barrier",
        (0.0, BARRIER_Y, BARRIER_HEIGHT / 2.0),
        (BARRIER_WIDTH, BARRIER_THICKNESS, BARRIER_HEIGHT),
    )

    # -- ramp up / platform / ramp down: go *over*, climb --
    ramp_up = _ramp_cfg(
        "{ENV_REGEX_NS}/RampUp", RAMP1_Y_START, RAMP_RUN, RAMP_RISE, RAMP_WIDTH, RAMP_THICKNESS, ascending=True
    )
    platform = _box_cfg(
        "{ENV_REGEX_NS}/Platform",
        (0.0, (PLATFORM_Y_START + PLATFORM_Y_END) / 2.0, PLATFORM_HEIGHT / 2.0),
        (RAMP_WIDTH, PLATFORM_Y_END - PLATFORM_Y_START, PLATFORM_HEIGHT),
    )
    ramp_down = _ramp_cfg(
        "{ENV_REGEX_NS}/RampDown", RAMP2_Y_START, RAMP_RUN, RAMP_RISE, RAMP_WIDTH, RAMP_THICKNESS, ascending=False
    )
