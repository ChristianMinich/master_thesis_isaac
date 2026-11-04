"""F1 Plant-room scene: BENCHMARK_SPEC.md's simplest Must-priority scene family.

"One or two halls with pipe racks, pumps, cabinets, narrow aisles" -- this
first slice builds a single rectangular hall (no second hall, no pipe racks/
narrow aisles yet, see PLAN_BENCHMARK.md) with three Must-priority target
categories (fire extinguisher, electrical cabinet, pressure gauge), at least
two instances per category (one of which is always a same-class distractor,
per BENCHMARK_SPEC's "Each scene contains look-alike distractors").

Requires a live USD stage -- import and call only via ``<isaacsim>/python.sh``.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

from pxr import Gf, UsdGeom, UsdLux

from navbench.domain.semantics import InstanceRegistry
from navbench.scenes.objects import TARGET_BUILDERS, add_box_collider, current_stage

ROOM_HALF_X = 6.0
ROOM_HALF_Y = 4.5
WALL_THICKNESS = 0.2
WALL_HEIGHT = 2.5
FLOOR_COLOR = (0.55, 0.55, 0.55)
WALL_COLOR = (0.65, 0.63, 0.60)

SPAWN_POSITION = (0.0, 0.0, 0.5)

_WALL_MARGIN = 0.8
"""Keep target objects this far from the walls so their bounding boxes
(and a robot inspecting them) stay fully inside the room."""


@dataclass
class PlantRoomBuild:
    """Everything a caller needs after building one F1 layout."""

    registry: InstanceRegistry
    spawn_position: tuple[float, float, float]
    room_half_extent: tuple[float, float]


def _build_shell(root_path: str) -> None:
    """Floor + four walls, same primitive-box idiom as the rest of this repo's
    scenes (``terrain_course_scene.py``'s ``_add_box``)."""
    stage = current_stage()
    dome = UsdLux.DomeLight.Define(stage, f"{root_path}/skyLight")
    dome.CreateIntensityAttr(1200.0)
    dome.CreateColorAttr(Gf.Vec3f(0.9, 0.9, 0.95))

    floor_thickness = 0.1
    add_box_collider(
        f"{root_path}/Floor",
        (0.0, 0.0, -floor_thickness / 2.0),
        (2 * ROOM_HALF_X, 2 * ROOM_HALF_Y, floor_thickness),
        FLOOR_COLOR,
    )
    hx, hy, t, h = ROOM_HALF_X, ROOM_HALF_Y, WALL_THICKNESS, WALL_HEIGHT
    add_box_collider(f"{root_path}/WallNorth", (0.0, hy, h / 2.0), (2 * hx, t, h), WALL_COLOR)
    add_box_collider(f"{root_path}/WallSouth", (0.0, -hy, h / 2.0), (2 * hx, t, h), WALL_COLOR)
    add_box_collider(f"{root_path}/WallEast", (hx, 0.0, h / 2.0), (t, 2 * hy, h), WALL_COLOR)
    add_box_collider(f"{root_path}/WallWest", (-hx, 0.0, h / 2.0), (t, 2 * hy, h), WALL_COLOR)


def _sample_positions(rng: random.Random, count: int) -> list[tuple[float, float, float]]:
    """Return ``count`` deterministic, mutually-separated floor positions inside
    the room, kept away from the spawn point and from each other."""
    min_sep = 1.5
    positions: list[tuple[float, float, float]] = []
    attempts = 0
    while len(positions) < count and attempts < 500:
        attempts += 1
        x = rng.uniform(-ROOM_HALF_X + _WALL_MARGIN, ROOM_HALF_X - _WALL_MARGIN)
        y = rng.uniform(-ROOM_HALF_Y + _WALL_MARGIN, ROOM_HALF_Y - _WALL_MARGIN)
        if (x - SPAWN_POSITION[0]) ** 2 + (y - SPAWN_POSITION[1]) ** 2 < min_sep**2:
            continue
        if any((x - px) ** 2 + (y - py) ** 2 < min_sep**2 for px, py, _ in positions):
            continue
        positions.append((x, y, 0.0))
    if len(positions) < count:
        raise RuntimeError(
            f"could not place {count} non-overlapping objects in the F1 room after "
            f"{attempts} attempts -- room too small or min_sep too large"
        )
    return positions


def build_plant_room(seed: int, root_path: str = "/World/PlantRoom") -> PlantRoomBuild:
    """Build one deterministic F1 layout and register its target instances.

    Two instances per Must-priority category (fire extinguisher, electrical
    cabinet, pressure gauge) -- six objects total, each category's second
    instance serving as the other's same-class distractor.
    """
    rng = random.Random(seed)
    _build_shell(root_path)

    categories = ["fire_extinguisher", "electrical_cabinet", "pressure_gauge"]
    instances_per_category = 2
    positions = _sample_positions(rng, len(categories) * instances_per_category)
    rng.shuffle(positions)

    registry = InstanceRegistry()
    uid = 0
    position_iter = iter(positions)
    for semantic_class in categories:
        builder = TARGET_BUILDERS[semantic_class]
        for local_idx in range(instances_per_category):
            position = next(position_iter)
            instance = builder(root_path, uid, str(local_idx), position)
            registry.add(instance)
            uid += 1

    return PlantRoomBuild(
        registry=registry,
        spawn_position=SPAWN_POSITION,
        room_half_extent=(ROOM_HALF_X, ROOM_HALF_Y),
    )
