"""Corridor geometry for the terrain-course task (terrain_course_env_cfg.py): a single,
strictly one-directional indoor corridor that forces the Go2 across ten different ground
surfaces/obstacles in a fixed sequence, from a spawn zone to a goal wall.

Unlike obstacle_geometry.py's slalom (a "go around" challenge), every segment here spans
the *entire* usable corridor width (`SEGMENT_WIDTH`, see CORRIDOR_HALF_X/WALL_THICKNESS
below) -- there is deliberately no way to walk around any of them, only across/over them,
per the task's core requirement. The floor is built as one physically contiguous strip of
flush, edge-to-edge pads/obstacles (each segment's start z matches the previous segment's
end z, see terrain_scene_cfg.py) -- no floating geometry, no gaps to fall through.

Layout along y (spawn at the south end, goal wall at the north end), ten mandatory
challenges in progressive-difficulty order:

    spawn zone                         [-7.00, -6.30]  (SPAWN_Y_MIN/MAX)
    Stage 1 -- surface changes only (flat, friction/visual differ):
      1. wood floor                    [-5.60, -4.40]
      2. thick carpet                  [-4.40, -3.20]
      3. tile floor                    [-3.20, -2.00]
      4. rubber mat                    [-2.00, -0.80]
    Stage 2 -- small geometry changes:
      5. raised threshold (4 cm)        y = -0.55 (inside [-0.80,-0.30] pad)
      6. low beam, step-over (12 cm)    y = -0.05 (inside [-0.30, 0.20] pad)
      7. slightly uneven bed (+-2 cm)  [ 0.20, 1.60]
    Stage 3 -- challenging traversal:
      8. rough ground bed (+-5 cm)     [ 1.60, 3.20]
      9. step up (12 cm) -> platform  [ 3.20, 4.20] (z=0.12)
     10. ramp up -> high platform -> ramp down -> step down (z 0.12 -> 0.37 -> 0.12 -> 0)
                                        [ 4.20, 7.80]
      -- final stretch --
      metal surface                    [ 7.80, 9.00]
      goal zone / stand-off target     [ 9.00, 10.40], wall at 11.00

All obstacle heights/amplitudes are overridable via environment variables (same mechanism
obstacle_geometry.py's BARRIER_HEIGHT/RAMP_RISE use) for a difficulty curriculum *across
training runs* -- see each constant below. None of the randomization touches segment
*width* (always the full corridor) or *order*, so no override can ever open a bypass.
"""

from __future__ import annotations

import math
import os
import random

import torch

# -- corridor cross-section --
CORRIDOR_HALF_X = 2.2  # +/- extent along X -> 4.4 m wide, ample clearance for the Go2
WALL_THICKNESS = 0.2
WALL_HEIGHT = 2.2
SEGMENT_WIDTH = 2 * CORRIDOR_HALF_X - 2 * WALL_THICKNESS  # every obstacle spans this full width

# -- longitudinal layout (contiguous, no gaps) --
SPAWN_Y_START = -7.00
SPAWN_Y_END = -5.60
SPAWN_Y_MIN = -6.90  # robot resets somewhere in here -- always behind every challenge
SPAWN_Y_MAX = -6.30

WOOD_Y_END = -4.40
CARPET_Y_END = -3.20
TILE_Y_END = -2.00
RUBBER_Y_END = -0.80

THRESHOLD_PAD_Y_END = -0.30
THRESHOLD_Y = -0.55  # center of the raised strip, inside the [RUBBER_Y_END, THRESHOLD_PAD_Y_END] pad
THRESHOLD_DEPTH = 0.15  # along y
THRESHOLD_HEIGHT = float(os.environ.get("TERRAIN_THRESHOLD_HEIGHT", "0.04"))

BEAM_PAD_Y_END = 0.20
BEAM_Y = -0.05  # center of the beam, inside the [THRESHOLD_PAD_Y_END, BEAM_PAD_Y_END] pad
BEAM_DEPTH = 0.12  # along y
BEAM_HEIGHT = float(os.environ.get("TERRAIN_BEAM_HEIGHT", "0.12"))

UNEVEN_Y_END = 1.60
UNEVEN_AMPLITUDE = float(os.environ.get("TERRAIN_UNEVEN_AMPLITUDE", "0.02"))
UNEVEN_CELL = 0.55  # box footprint (m) -- tiles SEGMENT_WIDTH x (UNEVEN_Y_END - RUBBER pad end)

ROUGH_Y_END = 3.20
ROUGH_AMPLITUDE = float(os.environ.get("TERRAIN_ROUGH_AMPLITUDE", "0.05"))
ROUGH_CELL = 0.55

STEP_HEIGHT = float(os.environ.get("TERRAIN_STEP_HEIGHT", "0.12"))
PLATFORM_LOW_Y_END = 4.20  # low platform top, z = STEP_HEIGHT

RAMP_RUN = 1.0
RAMP_RISE = float(os.environ.get("TERRAIN_RAMP_RISE", "0.25"))
RAMP_UP_Y_END = PLATFORM_LOW_Y_END + RAMP_RUN  # 5.20, z = STEP_HEIGHT + RAMP_RISE
PLATFORM_HIGH_Y_END = RAMP_UP_Y_END + 1.6  # 6.80, z stays at STEP_HEIGHT + RAMP_RISE
RAMP_DOWN_Y_END = PLATFORM_HIGH_Y_END + RAMP_RUN  # 7.80, z back down to STEP_HEIGHT
# a step back down to floor level happens instantaneously at RAMP_DOWN_Y_END (see scene_cfg)

METAL_Y_END = 9.00
GOAL_ZONE_Y_END = 10.40

NORTH_WALL_Y = GOAL_ZONE_Y_END + 0.6  # 11.00
SOUTH_WALL_Y = SPAWN_Y_START - 0.6  # -7.60

STAND_OFF_DISTANCE = 0.75
GOAL_LOCAL_XY = (0.0, NORTH_WALL_Y - STAND_OFF_DISTANCE)
GOAL_LOCAL_YAW = math.pi / 2  # facing +y, i.e. facing the goal wall


def target_pose_w(env_origins: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """World-frame (target_xy [N,2], target_yaw [N]) -- a stand-off pose short of the north wall."""
    device = env_origins.device
    target_xy = env_origins[:, :2] + torch.tensor(GOAL_LOCAL_XY, device=device)
    target_yaw = torch.full((env_origins.shape[0],), GOAL_LOCAL_YAW, device=device)
    return target_xy, target_yaw


# -- friction per flat surface (RigidBodyMaterialCfg static/dynamic friction), overridable
# per-surface for a friction-randomization curriculum across training runs; live per-episode
# randomization is deliberately not used here (the floor is a single replicated static
# structure -- see terrain_scene_cfg.py's module docstring) --
def _friction(name: str, default: float) -> float:
    return float(os.environ.get(f"TERRAIN_FRICTION_{name.upper()}", str(default)))


SPAWN_FRICTION = _friction("spawn", 0.8)
WOOD_FRICTION = _friction("wood", 0.6)
CARPET_FRICTION = _friction("carpet", 1.0)
TILE_FRICTION = _friction("tile", 0.35)
RUBBER_FRICTION = _friction("rubber", 1.15)
THRESHOLD_PAD_FRICTION = _friction("threshold_pad", 0.8)
BEAM_PAD_FRICTION = _friction("beam_pad", 0.8)
UNEVEN_FRICTION = _friction("uneven", 0.7)
ROUGH_FRICTION = _friction("rough", 0.7)
PLATFORM_FRICTION = _friction("platform", 0.7)
RAMP_FRICTION = _friction("ramp", 0.9)  # higher grip -- climbing needs it more than flat ground does
METAL_FRICTION = _friction("metal", 0.5)
GOAL_FRICTION = _friction("goal", 0.8)

# -- visual colors, one per surface, so the course (and any RGB camera later added) reads
# as distinct stages, not uniform gray boxes (matches visuals.py's existing convention) --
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


def _rng(seed: int) -> random.Random:
    """Deterministic per-process RNG for the procedurally generated uneven/rough terrain
    beds: seeded fixed, not from wall-clock time, so a given TERRAIN_*_AMPLITUDE value
    always produces the same geometry (reproducible episodes/evals across runs). Uneven and
    rough use different seeds so their two grids don't end up mirror images of each other."""
    return random.Random(seed)


def _grid_heights(y_start: float, y_end: float, cell: float, amplitude: float, rng: random.Random) -> tuple[
    list[float], list[float], list[list[float]]
]:
    """Tile (SEGMENT_WIDTH x (y_end - y_start)) with a grid of `cell`-sized boxes; return
    (x_centers, y_centers, heights[row][col]) with each height in [max(0.01, h0-amp), h0+amp]
    -- clamped well above zero so no cell can ever collapse to a see-through gap."""
    n_cols = max(1, round(SEGMENT_WIDTH / cell))
    n_rows = max(1, round((y_end - y_start) / cell))
    col_w = SEGMENT_WIDTH / n_cols
    row_d = (y_end - y_start) / n_rows
    x0 = -SEGMENT_WIDTH / 2.0
    x_centers = [x0 + col_w * (c + 0.5) for c in range(n_cols)]
    y_centers = [y_start + row_d * (r + 0.5) for r in range(n_rows)]
    base_height = max(0.06, amplitude)  # a nominal bed thickness the amplitude perturbs around
    heights = [
        [max(0.01, base_height + rng.uniform(-amplitude, amplitude)) for _ in range(n_cols)] for _ in range(n_rows)
    ]
    return x_centers, y_centers, heights


def uneven_grid() -> tuple[list[float], list[float], list[list[float]], float, float]:
    heights = _grid_heights(BEAM_PAD_Y_END, UNEVEN_Y_END, UNEVEN_CELL, UNEVEN_AMPLITUDE, _rng(20260828))
    return (*heights, BEAM_PAD_Y_END, UNEVEN_Y_END)


def rough_grid() -> tuple[list[float], list[float], list[list[float]], float, float]:
    heights = _grid_heights(UNEVEN_Y_END, ROUGH_Y_END, ROUGH_CELL, ROUGH_AMPLITUDE, _rng(20260829))
    return (*heights, UNEVEN_Y_END, ROUGH_Y_END)


# -- sequential checkpoints: local-y crossing thresholds marking "past stage N," each a bit
# beyond the segment's own far edge so the bonus fires only once genuinely clear of it. Used
# both by terrain_rewards.py (one small RewTerm per checkpoint -- see its docstring for why
# that granularity, not one combined term) and available for evaluate.py-style diagnostics
# (furthest checkpoint reached before failure identifies which terrain caused it). --
CHECKPOINTS: list[tuple[str, float]] = [
    ("wood", WOOD_Y_END),
    ("carpet", CARPET_Y_END),
    ("tile", TILE_Y_END),
    ("rubber", RUBBER_Y_END),
    ("threshold", THRESHOLD_Y + THRESHOLD_DEPTH / 2.0 + 0.15),
    ("beam", BEAM_Y + BEAM_DEPTH / 2.0 + 0.15),
    ("uneven", UNEVEN_Y_END),
    ("rough", ROUGH_Y_END),
    ("step_platform", PLATFORM_LOW_Y_END + 0.1),
    ("ramp_climb", RAMP_DOWN_Y_END + 0.15),
    ("metal", METAL_Y_END),
]
CHECKPOINT_BONUS = 15.0
