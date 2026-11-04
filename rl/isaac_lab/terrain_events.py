"""Reset randomization + one-time visual coloring for the terrain-course task.

Robot always spawns in the clear zone behind every challenge
(terrain_geometry.SPAWN_Y_MIN/MAX) -- every episode must traverse the full sequence to
reach the goal. Like obstacle_events.py's task, this trains locomotion from scratch (no
pretrained low-level policy), so initial heading is randomized only narrowly around facing
the goal wall, and joint reset uses a narrow scale range around the nominal default pose.
"""

from __future__ import annotations

import math

import torch
from pxr import Gf, UsdGeom

import omni.usd
from isaaclab.envs import ManagerBasedEnv
from isaaclab.envs import mdp as base_mdp
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils.configclass import configclass

from rl.isaac_lab import terrain_geometry as geo

SPAWN_WALL_CLEARANCE = 0.5
INITIAL_YAW_RANGE = 0.4  # +/- radians around facing the goal wall (+y, yaw = +pi/2)


def _set_display_color(stage, prim_path: str, color: tuple[float, float, float]) -> None:
    prim = stage.GetPrimAtPath(prim_path)
    if not prim.IsValid():
        return
    UsdGeom.Cube(prim).CreateDisplayColorAttr([Gf.Vec3f(*color)])


def _static_color_map() -> list[tuple[str, tuple[float, float, float]]]:
    """(prim name, color) for every non-procedural prim -- walls, flat surface pads, and
    the two discrete obstacles (threshold, beam). The procedurally generated uneven/rough
    beds are colored separately in color_terrain_course_geometry (their names/counts come
    straight from terrain_geometry.uneven_grid()/rough_grid(), the same source
    terrain_scene_cfg.py used to spawn them)."""
    return [
        ("WallEast", geo.WALL_COLOR),
        ("WallWest", geo.WALL_COLOR),
        ("WallSouth", geo.WALL_COLOR),
        ("GoalWall", geo.GOAL_COLOR),
        ("Pad_Spawn", geo.NEUTRAL_FLOOR_COLOR),
        ("Pad_Wood", geo.WOOD_COLOR),
        ("Pad_Carpet", geo.CARPET_COLOR),
        ("Pad_Tile", geo.TILE_COLOR),
        ("Pad_Rubber", geo.RUBBER_COLOR),
        ("Pad_Threshold", geo.NEUTRAL_FLOOR_COLOR),
        ("Threshold", geo.THRESHOLD_COLOR),
        ("Pad_Beam", geo.NEUTRAL_FLOOR_COLOR),
        ("Beam", geo.BEAM_COLOR),
        ("PlatformLow", geo.PLATFORM_COLOR),
        ("RampUp", geo.RAMP_COLOR),
        ("PlatformHigh", geo.PLATFORM_COLOR),
        ("RampDown", geo.RAMP_COLOR),
        ("Pad_Metal", geo.METAL_COLOR),
        ("Pad_Goal", geo.NEUTRAL_FLOOR_COLOR),
    ]


def color_terrain_course_geometry(env: ManagerBasedEnv, env_ids: torch.Tensor) -> None:
    """Startup event: color every static/obstacle prim distinctly per surface/stage (same
    direct-USD technique as visuals.py's color_static_geometry/color_obstacle_course_geometry
    -- see that module's docstring for why display-color rather than a visual_material)."""
    stage = omni.usd.get_context().get_stage()
    static_colors = _static_color_map()

    _, uneven_rows, uneven_heights, _, _ = geo.uneven_grid()
    n_uneven_rows, n_uneven_cols = len(uneven_heights), len(uneven_heights[0])
    _, rough_rows, rough_heights, _, _ = geo.rough_grid()
    n_rough_rows, n_rough_cols = len(rough_heights), len(rough_heights[0])

    for env_prim_path in env.scene.env_prim_paths:
        for name, color in static_colors:
            _set_display_color(stage, f"{env_prim_path}/{name}", color)
        for r in range(n_uneven_rows):
            for c in range(n_uneven_cols):
                _set_display_color(stage, f"{env_prim_path}/Uneven_{r}_{c}", geo.UNEVEN_COLOR)
        for r in range(n_rough_rows):
            for c in range(n_rough_cols):
                _set_display_color(stage, f"{env_prim_path}/Rough_{r}_{c}", geo.ROUGH_COLOR)


@configclass
class TerrainCourseEventsCfg:
    color_static_geometry = EventTerm(func=color_terrain_course_geometry, mode="startup")

    reset_robot_pose = EventTerm(
        func=base_mdp.reset_root_state_uniform,
        mode="reset",
        params={
            "pose_range": {
                "x": (
                    -(geo.CORRIDOR_HALF_X - SPAWN_WALL_CLEARANCE),
                    geo.CORRIDOR_HALF_X - SPAWN_WALL_CLEARANCE,
                ),
                "y": (geo.SPAWN_Y_MIN, geo.SPAWN_Y_MAX),
                "yaw": (math.pi / 2 - INITIAL_YAW_RANGE, math.pi / 2 + INITIAL_YAW_RANGE),
            },
            "velocity_range": {
                "x": (0.0, 0.0),
                "y": (0.0, 0.0),
                "z": (0.0, 0.0),
                "roll": (0.0, 0.0),
                "pitch": (0.0, 0.0),
                "yaw": (0.0, 0.0),
            },
        },
    )

    reset_robot_joints = EventTerm(
        func=base_mdp.reset_joints_by_scale,
        mode="reset",
        params={"position_range": (0.95, 1.05), "velocity_range": (0.0, 0.0)},
    )

    randomize_base_mass = EventTerm(
        func=base_mdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="base"),
            "mass_distribution_params": (0.85, 1.15),
            "operation": "scale",
        },
    )

    push_robot = EventTerm(
        func=base_mdp.push_by_setting_velocity,
        mode="interval",
        interval_range_s=(6.0, 10.0),
        params={"velocity_range": {"x": (-0.2, 0.2), "y": (-0.2, 0.2)}},
    )
