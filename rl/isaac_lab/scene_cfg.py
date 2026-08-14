"""Door-navigation scene: room geometry ported from
isaac_unitree_starter/scenes/room_scene.py (same dimensions/doorway placement, same
furniture) into a declarative, clonable Isaac Lab InteractiveSceneCfg -- RoomScene's
imperative USD-authoring calls don't support Isaac Lab's per-env cloning, so the geometry
is re-declared here rather than reused literally; the room dimensions/furniture layout are
unchanged, but a closed door leaf is added (RoomScene's own doorway is a physically open
gap -- fine for a robot just walking through, but "position in front of the door and stop"
needs an actual door object to approach and not pass through, so this borrows
GarageScene's closed-door-leaf treatment, sized to this room's doorway).

The door is centered at local (0, -ROOM_HALF_Y, .) in every cloned env -- see
door_geometry.py for the target-pose math derived from it.
"""

from __future__ import annotations

import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.utils.configclass import configclass

from rl.isaac_lab.door_geometry import (
    DOOR_HEIGHT,
    DOOR_THICKNESS,
    DOORWAY_WIDTH,
    ROOM_HALF_X,
    ROOM_HALF_Y,
    WALL_HEIGHT,
    WALL_THICKNESS,
)
from rl.isaac_lab.props import PROP_LAYOUT, obstacle_box_cfg, prop_cfg
from rl.isaac_lab.robot_cfg import build_go2_articulation_cfg
from rl.isaac_lab.sensors import build_lidar_cfg


def _wall_cfg(prim_path: str, pos: tuple[float, float, float], size: tuple[float, float, float]) -> AssetBaseCfg:
    # No visual_material: PreviewSurfaceCfg spawning hits a Kit/USD Sdr-shader-command signature
    # mismatch in this local Isaac Lab + Kit version pairing (CreateShaderPrimFromSdrCommand got an
    # unexpected 'prim_name' kwarg) -- purely cosmetic, unrelated to the RL task, so left plain/untextured
    # rather than depending on a broken path in this environment.
    return AssetBaseCfg(
        prim_path=prim_path,
        spawn=sim_utils.CuboidCfg(
            size=size,
            collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=True),
        ),
        init_state=AssetBaseCfg.InitialStateCfg(pos=pos),
    )


# Geometry, precomputed once at module scope (mirrors RoomScene._build_walls' math) so the
# @configclass class body below only assigns Cfg fields -- configclass reflects on class-body
# assignments, so stray scratch variables there would risk being picked up as (mis-typed)
# dataclass fields.
_HX, _HY, _T, _H = ROOM_HALF_X, ROOM_HALF_Y, WALL_THICKNESS, WALL_HEIGHT
_DOOR_HALF = DOORWAY_WIDTH / 2.0
_Z_CENTER = _H / 2.0
_SOUTH_SEGMENT_WIDTH = _HX - _DOOR_HALF


@configclass
class DoorNavSceneCfg(InteractiveSceneCfg):
    """Go2 in a room with an open doorway + office furniture, cloned across num_envs
    parallel environments."""

    ground = AssetBaseCfg(
        prim_path="/World/ground",
        spawn=sim_utils.GroundPlaneCfg(),
    )

    robot = build_go2_articulation_cfg(prim_path="{ENV_REGEX_NS}/Robot")

    contact_forces = ContactSensorCfg(prim_path="{ENV_REGEX_NS}/Robot/.*", history_length=3, track_air_time=False)
    lidar = build_lidar_cfg()

    # -- room walls with an open doorway gap (dimensions/placement match RoomScene exactly) --
    wall_north = _wall_cfg("{ENV_REGEX_NS}/WallNorth", (0.0, _HY, _Z_CENTER), (2 * _HX + 2 * _T, _T, _H))
    wall_south_west = _wall_cfg(
        "{ENV_REGEX_NS}/WallSouthWest",
        (-(_DOOR_HALF + _SOUTH_SEGMENT_WIDTH / 2.0), -_HY, _Z_CENTER),
        (_SOUTH_SEGMENT_WIDTH, _T, _H),
    )
    wall_south_east = _wall_cfg(
        "{ENV_REGEX_NS}/WallSouthEast",
        (_DOOR_HALF + _SOUTH_SEGMENT_WIDTH / 2.0, -_HY, _Z_CENTER),
        (_SOUTH_SEGMENT_WIDTH, _T, _H),
    )
    wall_east = _wall_cfg("{ENV_REGEX_NS}/WallEast", (_HX, 0.0, _Z_CENTER), (_T, 2 * _HY, _H))
    wall_west = _wall_cfg("{ENV_REGEX_NS}/WallWest", (-_HX, 0.0, _Z_CENTER), (_T, 2 * _HY, _H))

    door = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/Door",
        spawn=sim_utils.CuboidCfg(
            size=(DOORWAY_WIDTH, DOOR_THICKNESS, DOOR_HEIGHT),
            collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=True),
        ),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, -_HY, _Z_CENTER)),
    )

    sky_light = AssetBaseCfg(
        prim_path="/World/skyLight",
        spawn=sim_utils.DomeLightCfg(intensity=1000.0, color=(0.9, 0.9, 0.95)),
    )

    # -- office furniture (ported from RoomScene._build_furniture, same layout; PROP_LAYOUT in
    # props.py is the single source of truth for names/assets/positions here -- collision is
    # applied post-spawn by events.py's apply_prop_collision startup event, see props.py) --
    prop_table_a = prop_cfg(*PROP_LAYOUT[0])
    prop_table_b = prop_cfg(*PROP_LAYOUT[1])
    prop_chair_a1 = prop_cfg(*PROP_LAYOUT[2])
    prop_chair_a2 = prop_cfg(*PROP_LAYOUT[3])
    prop_chair_b1 = prop_cfg(*PROP_LAYOUT[4])
    prop_chair_b2 = prop_cfg(*PROP_LAYOUT[5])
    obstacle_box = obstacle_box_cfg()
