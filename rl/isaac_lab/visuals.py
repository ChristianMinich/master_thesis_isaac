"""Direct-USD display coloring for the static room geometry.

Isaac Lab's `visual_material=PreviewSurfaceCfg(...)` spawns a shader prim via
`omni.kit.commands.CreateShaderPrimFromSdrCommand`, which has a signature mismatch in this
local Kit build (see scene_cfg.py's `_wall_cfg`). `UsdGeom.Gprim.CreateDisplayColorAttr` is
a plain USD primvar -- no shader prim, no Kit command -- so it sidesteps that bug entirely.
This is exactly how RoomScene itself colors primitives (`_add_box_collider`).
"""

from __future__ import annotations

import torch
from pxr import Gf, UsdGeom

import omni.usd
from isaaclab.envs import ManagerBasedEnv

from rl.isaac_lab.door_geometry import DOOR_COLOR
from rl.isaac_lab.props import OBSTACLE_BOX_COLOR, OBSTACLE_BOX_NAME

WALL_COLOR = (0.6, 0.6, 0.6)
_WALL_NAMES = ("WallNorth", "WallSouthWest", "WallSouthEast", "WallEast", "WallWest")


def _set_display_color(stage, prim_path: str, color: tuple[float, float, float]) -> None:
    prim = stage.GetPrimAtPath(prim_path)
    if not prim.IsValid():
        return
    UsdGeom.Cube(prim).CreateDisplayColorAttr([Gf.Vec3f(*color)])


def color_static_geometry(env: ManagerBasedEnv, env_ids: torch.Tensor) -> None:
    """Startup event: color the door distinctly from the walls (so it reads as a door, not
    another wall segment) and the obstacle box (referenced furniture already ships with its
    own materials, so only the primitive-cuboid prims need this)."""
    stage = omni.usd.get_context().get_stage()
    for env_prim_path in env.scene.env_prim_paths:
        _set_display_color(stage, f"{env_prim_path}/Door", DOOR_COLOR)
        _set_display_color(stage, f"{env_prim_path}/{OBSTACLE_BOX_NAME}", OBSTACLE_BOX_COLOR)
        for wall_name in _WALL_NAMES:
            _set_display_color(stage, f"{env_prim_path}/{wall_name}", WALL_COLOR)


# -- obstacle-course scene (obstacle_scene_cfg.py) -- distinct per-obstacle colors, same
# technique, so the RGB camera actually has a color cue for "this is the door" to learn
# from (see obstacle_observations.py's module docstring on why RGB was kept) rather than
# every prim rendering as the same default gray.
_OBSTACLE_WALL_NAMES = ("WallSouth", "WallNorthWest", "WallNorthEast", "WallEast", "WallWest")
PILLAR_COLOR = (0.3, 0.3, 0.35)
BARRIER_COLOR = (0.8, 0.3, 0.2)
RAMP_COLOR = (0.55, 0.42, 0.28)


def color_obstacle_course_geometry(env: ManagerBasedEnv, env_ids: torch.Tensor) -> None:
    """Startup event: same technique as color_static_geometry, for obstacle_scene_cfg.py's
    corridor -- door, walls, slalom pillars, step-over barrier, and the ramp/platform each
    get their own distinct color."""
    from rl.isaac_lab.obstacle_geometry import DOOR_COLOR as OBSTACLE_DOOR_COLOR

    stage = omni.usd.get_context().get_stage()
    for env_prim_path in env.scene.env_prim_paths:
        _set_display_color(stage, f"{env_prim_path}/Door", OBSTACLE_DOOR_COLOR)
        for wall_name in _OBSTACLE_WALL_NAMES:
            _set_display_color(stage, f"{env_prim_path}/{wall_name}", WALL_COLOR)
        for pillar_name in ("PillarA", "PillarB"):
            _set_display_color(stage, f"{env_prim_path}/{pillar_name}", PILLAR_COLOR)
        _set_display_color(stage, f"{env_prim_path}/Barrier", BARRIER_COLOR)
        for ramp_name in ("RampUp", "Platform", "RampDown"):
            _set_display_color(stage, f"{env_prim_path}/{ramp_name}", RAMP_COLOR)
