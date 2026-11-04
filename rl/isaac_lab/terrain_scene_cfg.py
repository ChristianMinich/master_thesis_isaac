"""Terrain-course scene: one continuous, physically contiguous corridor floor built entirely
from primitive collider geometry (CuboidCfg pads/boxes, no referenced USD assets) -- the
project's own established style for collision-critical geometry (see obstacle_scene_cfg.py's
module docstring for the same reasoning: primitive colliders are exact and reliable, no
post-spawn collision-fixup needed, unlike referenced furniture -- see props.py).

Every flat "surface" segment (wood/carpet/tile/rubber/metal/goal) is a single thin pad whose
*top* face sits at that segment's z-height; adjacent pads are placed edge-to-edge along y
with no gap and (where the course climbs) a deliberate vertical face where two pads' top
heights differ -- that vertical face *is* the step, not a separate prim. The uneven/rough
beds are a grid of small boxes with per-cell randomized height (terrain_geometry.py's
uneven_grid()/rough_grid()), together tiling their segment with zero gaps between cells.
Every pad/box/ramp spans the corridor's full usable width (terrain_geometry.SEGMENT_WIDTH)
-- there is no narrower alternate strip anywhere, so nothing in the course can be walked
around, only across.

Since this scene's static geometry is a single (num_envs-cloned) structure -- not a
per-episode randomized terrain generator -- most of these AssetBaseCfg fields are built
dynamically in `__post_init__` via `setattr` rather than as explicit class-body dataclass
fields (InteractiveScene discovers assets from `self.cfg.__dict__`, not just declared
fields -- see isaaclab.scene.interactive_scene.InteractiveScene.__init__ -- so this is a
supported pattern, not a hack); a fixed handful of segments too irregular in count to
enumerate by hand (the uneven/rough grids) would otherwise force dozens of named fields.
"""

from __future__ import annotations

import math

import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.utils.configclass import configclass

from rl.isaac_lab import terrain_geometry as geo
from rl.isaac_lab.robot_cfg import build_go2_articulation_cfg
from rl.isaac_lab.sensors import build_lidar_cfg

_TARGET_PRIM_EXPRS = (
    "{ENV_REGEX_NS}/Wall.*",
    "{ENV_REGEX_NS}/GoalWall",
    "{ENV_REGEX_NS}/Pad_.*",
    "{ENV_REGEX_NS}/Threshold",
    "{ENV_REGEX_NS}/Beam",
    "{ENV_REGEX_NS}/Uneven_.*",
    "{ENV_REGEX_NS}/Rough_.*",
    "{ENV_REGEX_NS}/PlatformLow",
    "{ENV_REGEX_NS}/RampUp",
    "{ENV_REGEX_NS}/PlatformHigh",
    "{ENV_REGEX_NS}/RampDown",
)

_PAD_THICKNESS = 0.10


def _friction_material(friction: float) -> sim_utils.RigidBodyMaterialCfg:
    return sim_utils.RigidBodyMaterialCfg(static_friction=friction, dynamic_friction=friction, restitution=0.0)


def _pad_cfg(
    prim_path: str,
    y_start: float,
    y_end: float,
    z_top: float,
    friction: float,
    color: tuple[float, float, float],
    width: float = geo.SEGMENT_WIDTH,
) -> AssetBaseCfg:
    """A flat collider pad whose top face sits exactly at z_top, spanning [y_start, y_end]
    and (by default) the corridor's full usable width. `color` is unused for spawning --
    Isaac Lab's `visual_material=PreviewSurfaceCfg(...)` hits a Kit-command signature
    mismatch in this local build (see visuals.py's module docstring); coloring instead
    happens post-spawn via terrain_events.py's startup event, the same
    CreateDisplayColorAttr technique the rest of this project uses. Kept as a parameter
    here (rather than dropped) so every call site documents its intended color, matching
    _COLOR_MAP in terrain_events.py exactly."""
    depth = y_end - y_start
    return AssetBaseCfg(
        prim_path=prim_path,
        spawn=sim_utils.CuboidCfg(
            size=(width, depth, _PAD_THICKNESS),
            collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=True),
            physics_material=_friction_material(friction),
        ),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, (y_start + y_end) / 2.0, z_top - _PAD_THICKNESS / 2.0)),
    )


def _box_cfg(
    prim_path: str,
    pos: tuple[float, float, float],
    size: tuple[float, float, float],
    friction: float,
    color: tuple[float, float, float],
) -> AssetBaseCfg:
    return AssetBaseCfg(
        prim_path=prim_path,
        spawn=sim_utils.CuboidCfg(
            size=size,
            collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=True),
            physics_material=_friction_material(friction),
        ),
        init_state=AssetBaseCfg.InitialStateCfg(pos=pos),
    )


def _rot_x(angle_rad: float) -> tuple[float, float, float, float]:
    return (math.cos(angle_rad / 2.0), math.sin(angle_rad / 2.0), 0.0, 0.0)


def _ramp_cfg(
    prim_path: str, y_start: float, run: float, z_start: float, z_end: float, width: float, friction: float
) -> AssetBaseCfg:
    """A single tilted box climbing/descending from (y_start, z_start) to (y_start+run,
    z_end) -- same derivation as obstacle_scene_cfg.py's _ramp_cfg (rotating a run-length
    box by theta=atan2(rise,run) about its own center lands its endpoints exactly at the
    ground/platform junction points), generalized to start from a nonzero z_start so it can
    sit on top of the low platform rather than always leaving the ground plane."""
    rise = z_end - z_start
    theta = math.atan2(rise, run)
    thickness = 0.1
    y_center = y_start + run / 2.0
    z_center = (z_start + z_end) / 2.0
    return AssetBaseCfg(
        prim_path=prim_path,
        spawn=sim_utils.CuboidCfg(
            size=(width, run, thickness),
            collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=True),
            physics_material=_friction_material(friction),
        ),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, y_center, z_center), rot=_rot_x(theta)),
    )


_HX, _T, _H = geo.CORRIDOR_HALF_X, geo.WALL_THICKNESS, geo.WALL_HEIGHT
_CORRIDOR_LEN = geo.NORTH_WALL_Y - geo.SOUTH_WALL_Y
_WALL_Y_CENTER = (geo.NORTH_WALL_Y + geo.SOUTH_WALL_Y) / 2.0


@configclass
class TerrainCourseSceneCfg(InteractiveSceneCfg):
    """Go2 in a single mandatory sequential terrain corridor -- ten surfaces/obstacles in a
    fixed order between spawn and the goal wall, cloned across num_envs parallel environments."""

    robot = build_go2_articulation_cfg(prim_path="{ENV_REGEX_NS}/Robot")
    contact_forces = ContactSensorCfg(prim_path="{ENV_REGEX_NS}/Robot/.*", history_length=3, track_air_time=True)
    lidar = build_lidar_cfg(target_prim_exprs=_TARGET_PRIM_EXPRS)

    sky_light = AssetBaseCfg(
        prim_path="/World/skyLight",
        spawn=sim_utils.DomeLightCfg(intensity=1000.0, color=(0.9, 0.9, 0.95)),
    )

    # -- corridor walls (full length, both sides) + a closed goal wall at the north end --
    wall_east = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/WallEast",
        spawn=sim_utils.CuboidCfg(
            size=(_T, _CORRIDOR_LEN, _H), collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=True)
        ),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(_HX, _WALL_Y_CENTER, _H / 2.0)),
    )
    wall_west = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/WallWest",
        spawn=sim_utils.CuboidCfg(
            size=(_T, _CORRIDOR_LEN, _H), collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=True)
        ),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(-_HX, _WALL_Y_CENTER, _H / 2.0)),
    )
    wall_south = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/WallSouth",
        spawn=sim_utils.CuboidCfg(
            size=(2 * _HX, _T, _H), collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=True)
        ),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, geo.SOUTH_WALL_Y, _H / 2.0)),
    )
    goal_wall = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/GoalWall",
        spawn=sim_utils.CuboidCfg(
            size=(2 * _HX, _T, _H), collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=True)
        ),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, geo.NORTH_WALL_Y, _H / 2.0)),
    )

    # -- Stage 0: spawn pad --
    pad_spawn = _pad_cfg(
        "{ENV_REGEX_NS}/Pad_Spawn", geo.SPAWN_Y_START, geo.SPAWN_Y_END, 0.0, geo.SPAWN_FRICTION, geo.NEUTRAL_FLOOR_COLOR
    )

    # -- Stage 1: basic surface changes --
    pad_wood = _pad_cfg("{ENV_REGEX_NS}/Pad_Wood", geo.SPAWN_Y_END, geo.WOOD_Y_END, 0.0, geo.WOOD_FRICTION, geo.WOOD_COLOR)
    pad_carpet = _pad_cfg(
        "{ENV_REGEX_NS}/Pad_Carpet", geo.WOOD_Y_END, geo.CARPET_Y_END, 0.0, geo.CARPET_FRICTION, geo.CARPET_COLOR
    )
    pad_tile = _pad_cfg("{ENV_REGEX_NS}/Pad_Tile", geo.CARPET_Y_END, geo.TILE_Y_END, 0.0, geo.TILE_FRICTION, geo.TILE_COLOR)
    pad_rubber = _pad_cfg(
        "{ENV_REGEX_NS}/Pad_Rubber", geo.TILE_Y_END, geo.RUBBER_Y_END, 0.0, geo.RUBBER_FRICTION, geo.RUBBER_COLOR
    )

    # -- Stage 2: small geometry changes --
    pad_threshold = _pad_cfg(
        "{ENV_REGEX_NS}/Pad_Threshold",
        geo.RUBBER_Y_END,
        geo.THRESHOLD_PAD_Y_END,
        0.0,
        geo.THRESHOLD_PAD_FRICTION,
        geo.NEUTRAL_FLOOR_COLOR,
    )
    threshold = _box_cfg(
        "{ENV_REGEX_NS}/Threshold",
        (0.0, geo.THRESHOLD_Y, geo.THRESHOLD_HEIGHT / 2.0),
        (geo.SEGMENT_WIDTH, geo.THRESHOLD_DEPTH, geo.THRESHOLD_HEIGHT),
        geo.THRESHOLD_PAD_FRICTION,
        geo.THRESHOLD_COLOR,
    )
    pad_beam = _pad_cfg(
        "{ENV_REGEX_NS}/Pad_Beam", geo.THRESHOLD_PAD_Y_END, geo.BEAM_PAD_Y_END, 0.0, geo.BEAM_PAD_FRICTION, geo.NEUTRAL_FLOOR_COLOR
    )
    beam = _box_cfg(
        "{ENV_REGEX_NS}/Beam",
        (0.0, geo.BEAM_Y, geo.BEAM_HEIGHT / 2.0),
        (geo.SEGMENT_WIDTH, geo.BEAM_DEPTH, geo.BEAM_HEIGHT),
        geo.BEAM_PAD_FRICTION,
        geo.BEAM_COLOR,
    )

    # -- Stage 3: challenging traversal --
    pad_step_platform = _pad_cfg(
        "{ENV_REGEX_NS}/PlatformLow",
        geo.ROUGH_Y_END,
        geo.PLATFORM_LOW_Y_END,
        geo.STEP_HEIGHT,
        geo.PLATFORM_FRICTION,
        geo.PLATFORM_COLOR,
    )
    ramp_up = _ramp_cfg(
        "{ENV_REGEX_NS}/RampUp",
        geo.PLATFORM_LOW_Y_END,
        geo.RAMP_RUN,
        geo.STEP_HEIGHT,
        geo.STEP_HEIGHT + geo.RAMP_RISE,
        geo.SEGMENT_WIDTH,
        geo.RAMP_FRICTION,
    )
    pad_platform_high = _pad_cfg(
        "{ENV_REGEX_NS}/PlatformHigh",
        geo.RAMP_UP_Y_END,
        geo.PLATFORM_HIGH_Y_END,
        geo.STEP_HEIGHT + geo.RAMP_RISE,
        geo.PLATFORM_FRICTION,
        geo.PLATFORM_COLOR,
    )
    ramp_down = _ramp_cfg(
        "{ENV_REGEX_NS}/RampDown",
        geo.PLATFORM_HIGH_Y_END,
        geo.RAMP_RUN,
        geo.STEP_HEIGHT + geo.RAMP_RISE,
        geo.STEP_HEIGHT,
        geo.SEGMENT_WIDTH,
        geo.RAMP_FRICTION,
    )

    # -- final stretch: metal surface + goal zone --
    pad_metal = _pad_cfg(
        "{ENV_REGEX_NS}/Pad_Metal", geo.RAMP_DOWN_Y_END, geo.METAL_Y_END, 0.0, geo.METAL_FRICTION, geo.METAL_COLOR
    )
    pad_goal = _pad_cfg(
        "{ENV_REGEX_NS}/Pad_Goal", geo.METAL_Y_END, geo.GOAL_ZONE_Y_END, 0.0, geo.GOAL_FRICTION, geo.NEUTRAL_FLOOR_COLOR
    )

    def __post_init__(self) -> None:
        # -- procedurally generated uneven/rough beds: a grid of small boxes, each cell's
        # own randomized height, together tiling their segment with zero gaps (see
        # terrain_geometry.uneven_grid/rough_grid for the height generation) --
        x_centers, y_centers, heights, y_start, y_end = geo.uneven_grid()
        cell_w = geo.SEGMENT_WIDTH / len(x_centers)
        cell_d = (y_end - y_start) / len(y_centers)
        for r, y_c in enumerate(y_centers):
            for c, x_c in enumerate(x_centers):
                h = heights[r][c]
                setattr(
                    self,
                    f"uneven_{r}_{c}",
                    _box_cfg(
                        f"{{ENV_REGEX_NS}}/Uneven_{r}_{c}",
                        (x_c, y_c, h / 2.0),
                        (cell_w, cell_d, h),
                        geo.UNEVEN_FRICTION,
                        geo.UNEVEN_COLOR,
                    ),
                )

        x_centers, y_centers, heights, y_start, y_end = geo.rough_grid()
        cell_w = geo.SEGMENT_WIDTH / len(x_centers)
        cell_d = (y_end - y_start) / len(y_centers)
        for r, y_c in enumerate(y_centers):
            for c, x_c in enumerate(x_centers):
                h = heights[r][c]
                setattr(
                    self,
                    f"rough_{r}_{c}",
                    _box_cfg(
                        f"{{ENV_REGEX_NS}}/Rough_{r}_{c}",
                        (x_c, y_c, h / 2.0),
                        (cell_w, cell_d, h),
                        geo.ROUGH_FRICTION,
                        geo.ROUGH_COLOR,
                    ),
                )
