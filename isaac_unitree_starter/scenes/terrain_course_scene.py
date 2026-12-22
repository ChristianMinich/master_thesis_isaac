"""TerrainCourseScene: a live-viewable, plain-Isaac-Sim port of the RL terrain-course task
(`rl/isaac_lab/terrain_course_env_cfg.py`) -- for actually *looking at* the course with the
keyboard-driven Go2 (main.py), not for training. All geometry here is self-contained
(numbers copied from `rl/isaac_lab/terrain_geometry.py`, not imported -- same
"small documented duplication over a cross-repo import" convention this project's other
scenes already follow, and the two files live in separate packages/entry points with no
shared sys.path setup) so this scene, like RoomScene/GarageScene, is portable on its own.

Ten mandatory surfaces/obstacles in a fixed order between spawn and a goal wall: wood ->
carpet -> tile -> rubber -> raised threshold -> low beam -> uneven bed -> rough bed -> step
+ platform -> ramp climb -> metal -> goal. Every segment spans the full corridor width --
see terrain_geometry.py's module docstring for the complete layout rationale; the numbers
below are copied from there directly.

**Runs along world +X here, not +Y like terrain_geometry.py's Isaac Lab version**:
`Go2Robot`/`Go2Controller` (robots/go2/go2_robot.py) take a spawn *position* only, no
orientation, and default to identity rotation -- confirmed empirically (`--test`'s scripted
forward command moved the robot along +X, not +Y). The RL task can point its corridor at
+Y because it separately randomizes spawn *yaw* toward the goal (see
`terrain_events.py::reset_robot_pose`); this plain viewer has no such hook, so the course
itself is rotated 90 degrees instead of touching the shared robot-spawn code for one scene.

No separate ground-plane reference (unlike RoomScene/GarageScene): the course's own flat
pads already tile the entire walkable floor with zero gaps, so an extra ground collider
underneath would just overlap them for no visual benefit.
"""

from __future__ import annotations

import math
import random

import omni.usd
from isaacsim.core.experimental.utils.stage import define_prim
from pxr import Gf, UsdGeom, UsdLux, UsdPhysics, UsdShade

from core.scene import Scene, SceneInfo

# -- corridor cross-section (copied from rl/isaac_lab/terrain_geometry.py); LATERAL_HALF is
# along Y here (the robot's default forward axis is +X, so "along-course" = X, "width" = Y) --
LATERAL_HALF = 2.2
WALL_THICKNESS = 0.2
WALL_HEIGHT = 2.2
SEGMENT_WIDTH = 2 * LATERAL_HALF - 2 * WALL_THICKNESS

# -- longitudinal layout along +X (contiguous, no gaps) --
SPAWN_X_START = -7.00
SPAWN_X_END = -5.60
DEFAULT_SPAWN_POSITION = [-6.6, 0.0, 0.5]

WOOD_X_END = -4.40
CARPET_X_END = -3.20
TILE_X_END = -2.00
RUBBER_X_END = -0.80

THRESHOLD_PAD_X_END = -0.30
THRESHOLD_X = -0.55
THRESHOLD_DEPTH = 0.15
THRESHOLD_HEIGHT = 0.04

BEAM_PAD_X_END = 0.20
BEAM_X = -0.05
BEAM_DEPTH = 0.12
BEAM_HEIGHT = 0.12

UNEVEN_X_END = 1.60
UNEVEN_AMPLITUDE = 0.02
UNEVEN_CELL = 0.55

ROUGH_X_END = 3.20
ROUGH_AMPLITUDE = 0.05
ROUGH_CELL = 0.55

STEP_HEIGHT = 0.12
PLATFORM_LOW_X_END = 4.20

RAMP_RUN = 1.0
RAMP_RISE = 0.25
RAMP_UP_X_END = PLATFORM_LOW_X_END + RAMP_RUN
PLATFORM_HIGH_X_END = RAMP_UP_X_END + 1.6
RAMP_DOWN_X_END = PLATFORM_HIGH_X_END + RAMP_RUN

METAL_X_END = 9.00
GOAL_ZONE_X_END = 10.40

END_WALL_X = GOAL_ZONE_X_END + 0.6
START_WALL_X = SPAWN_X_START - 0.6
GOAL_POSITION = [9.7, 0.0, 0.0]

# -- colors, one per surface (matches terrain_geometry.py's constants) --
WOOD_COLOR = (0.55, 0.35, 0.18)
CARPET_COLOR = (0.55, 0.05, 0.08)
TILE_COLOR = (0.85, 0.85, 0.90)
RUBBER_COLOR = (0.12, 0.12, 0.12)
THRESHOLD_COLOR = (0.20, 0.55, 0.20)
BEAM_COLOR = (0.80, 0.30, 0.10)
UNEVEN_COLOR = (0.55, 0.50, 0.45)
ROUGH_COLOR = (0.42, 0.32, 0.22)
PLATFORM_COLOR = (0.55, 0.55, 0.58)
RAMP_COLOR = (0.50, 0.50, 0.55)
METAL_COLOR = (0.75, 0.78, 0.82)
GOAL_COLOR = (0.2, 0.7, 0.9)
NEUTRAL_FLOOR_COLOR = (0.65, 0.65, 0.65)
WALL_COLOR = (0.6, 0.6, 0.6)

# -- friction per surface (copied from rl/isaac_lab/terrain_geometry.py's defaults), keyed by
# color because every surface already has its own; NEUTRAL covers spawn/obstacle/goal pads --
FRICTION_BY_COLOR = {
    NEUTRAL_FLOOR_COLOR: 0.8,
    WOOD_COLOR: 0.6,
    CARPET_COLOR: 1.0,
    TILE_COLOR: 0.35,
    RUBBER_COLOR: 1.15,
    THRESHOLD_COLOR: 0.8,
    BEAM_COLOR: 0.8,
    UNEVEN_COLOR: 0.7,
    ROUGH_COLOR: 0.7,
    PLATFORM_COLOR: 0.7,
    RAMP_COLOR: 0.9,
    METAL_COLOR: 0.5,
}

_PAD_THICKNESS = 0.10


def _bind_friction(prim, friction: float) -> None:
    """Bind a (shared, per-value) rigid-body friction material to one collider."""
    stage = prim.GetStage()
    material = UsdShade.Material.Define(stage, f"/World/PhysicsMaterials/mu_{round(friction * 100):03d}")
    api = UsdPhysics.MaterialAPI.Apply(material.GetPrim())
    api.CreateStaticFrictionAttr(friction)
    api.CreateDynamicFrictionAttr(friction)
    api.CreateRestitutionAttr(0.0)
    UsdShade.MaterialBindingAPI.Apply(prim).Bind(material, UsdShade.Tokens.weakerThanDescendants, "physics")


def _add_box(prim_path: str, center, dimensions, color, rotate_y_deg: float = 0.0) -> None:
    """Static collidable Cube prim -- same technique as room_scene.py's `_add_box_collider`,
    extended with an optional rotation about local Y (the ramps tilt to climb along X)."""
    prim = define_prim(prim_path, "Cube")
    cube = UsdGeom.Cube(prim)
    cube.CreateSizeAttr(1.0)
    cube.CreateDisplayColorAttr([Gf.Vec3f(*color)])

    xform = UsdGeom.Xformable(cube)
    xform.ClearXformOpOrder()
    xform.AddTranslateOp().Set(Gf.Vec3d(*center))
    if rotate_y_deg != 0.0:
        xform.AddRotateYOp().Set(rotate_y_deg)
    xform.AddScaleOp().Set(Gf.Vec3f(dimensions[0], dimensions[1], dimensions[2]))

    UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
    if color in FRICTION_BY_COLOR:
        _bind_friction(cube.GetPrim(), FRICTION_BY_COLOR[color])


def _pad(prim_path: str, x_start: float, x_end: float, z_top: float, color, width: float = SEGMENT_WIDTH) -> None:
    """Flat collider pad whose top face sits exactly at z_top -- see terrain_scene_cfg.py's
    identical `_pad_cfg` for the derivation (axes swapped, see module docstring)."""
    length = x_end - x_start
    _add_box(
        prim_path,
        center=((x_start + x_end) / 2.0, 0.0, z_top - _PAD_THICKNESS / 2.0),
        dimensions=(length, width, _PAD_THICKNESS),
        color=color,
    )


def _ramp(prim_path: str, x_start: float, run: float, z_start: float, z_end: float, width: float) -> None:
    """Tilted box from (x_start, z_start) to (x_start+run, z_end) -- same derivation as
    terrain_scene_cfg.py's `_ramp_cfg` (rotating a run-length box by theta=atan2(rise,run)
    about its own center lands its endpoints exactly on the ground/platform junctions),
    rotated about Y instead of X since the climb direction is +X here."""
    rise = z_end - z_start
    theta_deg = math.degrees(math.atan2(rise, run))
    thickness = 0.1
    _add_box(
        prim_path,
        center=(x_start + run / 2.0, 0.0, (z_start + z_end) / 2.0),
        dimensions=(run, width, thickness),
        color=RAMP_COLOR,
        # Rotation about +Y maps local (+x,0) -> world (x*cos(theta), -x*sin(theta)) in the
        # XZ plane, so climbing toward +X (z increasing with x) needs sin(theta) negative,
        # i.e. theta = -atan2(rise, run), not +atan2(rise, run) (which climbs toward -X).
        rotate_y_deg=-theta_deg,
    )


def _grid_heights(x_start: float, x_end: float, cell: float, amplitude: float, rng: random.Random):
    n_rows = max(1, round(SEGMENT_WIDTH / cell))  # across Y (width)
    n_cols = max(1, round((x_end - x_start) / cell))  # along X (course direction)
    row_w = SEGMENT_WIDTH / n_rows
    col_len = (x_end - x_start) / n_cols
    y0 = -SEGMENT_WIDTH / 2.0
    y_centers = [y0 + row_w * (r + 0.5) for r in range(n_rows)]
    x_centers = [x_start + col_len * (c + 0.5) for c in range(n_cols)]
    base_height = max(0.06, amplitude)
    heights = [[max(0.01, base_height + rng.uniform(-amplitude, amplitude)) for _ in range(n_cols)] for _ in range(n_rows)]
    return x_centers, y_centers, heights, col_len, row_w


class TerrainCourseScene(Scene):
    """The mandatory sequential terrain course, ported for live keyboard-driven viewing."""

    name = "terrain_course"

    def build(self) -> SceneInfo:
        self._build_lighting()
        self._build_walls()
        self._build_stage1_surfaces()
        self._build_stage2_obstacles()
        self._build_stage3_challenge()
        self._build_final_stretch()

        return SceneInfo(
            assets_root_path="",
            default_spawn_position=list(DEFAULT_SPAWN_POSITION),
            bounds_half_extent=((END_WALL_X - START_WALL_X) / 2.0, LATERAL_HALF),
            bounds_center=((END_WALL_X + START_WALL_X) / 2.0, 0.0),
            goal_position=list(GOAL_POSITION),
        )

    def _build_lighting(self) -> None:
        """No referenced ground/environment USD here (unlike RoomScene/GarageScene, whose
        `default_environment.usd` reference bundles its own lighting) -- same reasoning as
        ScannedRoomScene's `_build_lighting`: a dim DomeLight plus a few overhead
        SphereLights spaced along the ~18m corridor so the far end isn't left dark."""
        stage = omni.usd.get_context().get_stage()
        dome = UsdLux.DomeLight.Define(stage, "/World/skyLight")
        dome.CreateIntensityAttr(1000.0)
        dome.CreateColorAttr(Gf.Vec3f(0.9, 0.9, 0.95))

        for i, x in enumerate([-3.0, 2.0, 7.0]):
            light = UsdLux.SphereLight.Define(stage, f"/World/courseLight_{i}")
            light.CreateIntensityAttr(15000.0)
            light.CreateRadiusAttr(0.3)
            UsdGeom.Xformable(light).AddTranslateOp().Set(Gf.Vec3d(x, 0.0, WALL_HEIGHT - 0.2))

    def _build_walls(self) -> None:
        hy, t, h = LATERAL_HALF, WALL_THICKNESS, WALL_HEIGHT
        corridor_len = END_WALL_X - START_WALL_X
        x_center = (END_WALL_X + START_WALL_X) / 2.0

        _add_box("/World/Course/WallNorth", (x_center, hy, h / 2.0), (corridor_len, t, h), WALL_COLOR)
        _add_box("/World/Course/WallSouth", (x_center, -hy, h / 2.0), (corridor_len, t, h), WALL_COLOR)
        _add_box("/World/Course/WallStart", (START_WALL_X, 0.0, h / 2.0), (t, 2 * hy, h), WALL_COLOR)
        _add_box("/World/Course/GoalWall", (END_WALL_X, 0.0, h / 2.0), (t, 2 * hy, h), GOAL_COLOR)

        # Runs to the wall itself: stopping at SPAWN_X_START left a 0.5 m hole the hind feet fell into.
        _pad("/World/Course/Pad_Spawn", START_WALL_X, SPAWN_X_END, 0.0, NEUTRAL_FLOOR_COLOR)

    def _build_stage1_surfaces(self) -> None:
        _pad("/World/Course/Pad_Wood", SPAWN_X_END, WOOD_X_END, 0.0, WOOD_COLOR)
        _pad("/World/Course/Pad_Carpet", WOOD_X_END, CARPET_X_END, 0.0, CARPET_COLOR)
        _pad("/World/Course/Pad_Tile", CARPET_X_END, TILE_X_END, 0.0, TILE_COLOR)
        _pad("/World/Course/Pad_Rubber", TILE_X_END, RUBBER_X_END, 0.0, RUBBER_COLOR)

    def _build_stage2_obstacles(self) -> None:
        _pad("/World/Course/Pad_Threshold", RUBBER_X_END, THRESHOLD_PAD_X_END, 0.0, NEUTRAL_FLOOR_COLOR)
        _add_box(
            "/World/Course/Threshold",
            (THRESHOLD_X, 0.0, THRESHOLD_HEIGHT / 2.0),
            (THRESHOLD_DEPTH, SEGMENT_WIDTH, THRESHOLD_HEIGHT),
            THRESHOLD_COLOR,
        )
        _pad("/World/Course/Pad_Beam", THRESHOLD_PAD_X_END, BEAM_PAD_X_END, 0.0, NEUTRAL_FLOOR_COLOR)
        _add_box(
            "/World/Course/Beam", (BEAM_X, 0.0, BEAM_HEIGHT / 2.0), (BEAM_DEPTH, SEGMENT_WIDTH, BEAM_HEIGHT), BEAM_COLOR
        )

        rng = random.Random(20260828)
        x_centers, y_centers, heights, cell_len, cell_w = _grid_heights(
            BEAM_PAD_X_END, UNEVEN_X_END, UNEVEN_CELL, UNEVEN_AMPLITUDE, rng
        )
        for r, y_c in enumerate(y_centers):
            for c, x_c in enumerate(x_centers):
                h = heights[r][c]
                _add_box(f"/World/Course/Uneven_{r}_{c}", (x_c, y_c, h / 2.0), (cell_len, cell_w, h), UNEVEN_COLOR)

    def _build_stage3_challenge(self) -> None:
        rng = random.Random(20260829)
        x_centers, y_centers, heights, cell_len, cell_w = _grid_heights(UNEVEN_X_END, ROUGH_X_END, ROUGH_CELL, ROUGH_AMPLITUDE, rng)
        for r, y_c in enumerate(y_centers):
            for c, x_c in enumerate(x_centers):
                h = heights[r][c]
                _add_box(f"/World/Course/Rough_{r}_{c}", (x_c, y_c, h / 2.0), (cell_len, cell_w, h), ROUGH_COLOR)

        _pad("/World/Course/PlatformLow", ROUGH_X_END, PLATFORM_LOW_X_END, STEP_HEIGHT, PLATFORM_COLOR)
        _ramp("/World/Course/RampUp", PLATFORM_LOW_X_END, RAMP_RUN, STEP_HEIGHT, STEP_HEIGHT + RAMP_RISE, SEGMENT_WIDTH)
        _pad("/World/Course/PlatformHigh", RAMP_UP_X_END, PLATFORM_HIGH_X_END, STEP_HEIGHT + RAMP_RISE, PLATFORM_COLOR)
        _ramp(
            "/World/Course/RampDown", PLATFORM_HIGH_X_END, RAMP_RUN, STEP_HEIGHT + RAMP_RISE, STEP_HEIGHT, SEGMENT_WIDTH
        )

    def _build_final_stretch(self) -> None:
        _pad("/World/Course/Pad_Metal", RAMP_DOWN_X_END, METAL_X_END, 0.0, METAL_COLOR)
        _pad("/World/Course/Pad_Goal", METAL_X_END, END_WALL_X, 0.0, NEUTRAL_FLOOR_COLOR)
