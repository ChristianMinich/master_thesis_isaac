"""Text prompt grounding and clearance map -- pure python, no Isaac Sim."""

from __future__ import annotations

import random
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("scipy")
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "isaac_unitree_starter"))

from clearance_map import ClearanceMap
from text_goals import BODY_CLEARANCE_M, PromptError, SceneObject, resolve


def _box(name, label, x, y, half=0.3):
    return SceneObject(name, label, (x - half, y - half), (x + half, y + half))


OBJECTS = [
    _box("ChairNear", "chair", 1.5, 1.0),
    _box("ChairFar", "chair", -3.0, 0.0),
    _box("Table", "table", 0.0, -2.0),
    _box("Box", "obstacle_box", 3.0, -1.5),
]
POSE = (0.0, 0.0, 0.0)


@pytest.fixture
def room() -> ClearanceMap:
    xs, ys = np.arange(-4, 4.05, 0.1), np.arange(-3, 3.05, 0.1)
    heights = np.zeros((len(xs), len(ys)))
    for o in OBJECTS:
        inside = (xs[:, None] >= o.low[0]) & (xs[:, None] <= o.high[0]) & (ys >= o.low[1]) & (ys <= o.high[1])
        heights[inside] = 0.5
    return ClearanceMap(heights, (-4, -3), 0.0)


@pytest.mark.parametrize(
    "prompt,target",
    [
        ("go to the chair", "ChairNear"),
        ("Walk to the farthest seat!", "ChairFar"),
        ("go to the chair on the left", "ChairNear"),
        ("please inspect the desk", "Table"),
        ("walk towards the red box", "Box"),
        ("go to the box next to the table", "Box"),
    ],
)
def test_prompt_picks_the_object_and_stops_beside_it(room, prompt, target):
    goal = resolve(prompt, OBJECTS, room, POSE)
    assert goal.target == target
    assert room.at(goal.position) >= BODY_CLEARANCE_M
    center = next(o for o in OBJECTS if o.name == target).center
    assert np.hypot(*np.subtract(goal.position, center)) < 1.6


def test_other_means_not_the_previous_one(room):
    assert resolve("go to the other chair", OBJECTS, room, POSE, visited=["ChairNear"]).target == "ChairFar"
    # something else in between must not make it forget which chair it was at
    assert resolve("go to the other chair", OBJECTS, room, POSE, visited=["ChairNear", "TableA"]).target == "ChairFar"


@pytest.mark.parametrize("prompt", ["go to 2, 1.5", "walk to x=2 y=1.5", "2 1.5"])
def test_positions(prompt):
    assert resolve(prompt, [], None, POSE).position == (2.0, 1.5)


@pytest.mark.parametrize("prompt", ["go to the refrigerator", "go to 0, -2", "go to 40, 2", "dance"])
def test_unusable_prompts_are_refused(room, prompt):
    with pytest.raises(PromptError):
        resolve(prompt, OBJECTS, room, POSE)


def test_sampling_keeps_clear_and_line_sees_obstacles(room):
    rng = random.Random(0)
    assert all(room.at(room.sample(rng, 0.45)) >= 0.45 for _ in range(50))
    assert room.line_clearance((0, 0), (0, -2.8)) == 0.0
    assert room.line_clearance((0, 0), (0, 1)) > 0.5


def test_a_label_beats_another_labels_synonym(room):
    """Chairs answer to "stool", but not in a scene that has an actual stool."""
    chair, *_ = [o for o in OBJECTS if o.label == "chair"]
    stool = SceneObject("GreenStool", "stool", chair.low, chair.high)
    assert resolve("go to the green stool", [chair, stool], room, POSE).target == "GreenStool"
    assert resolve("go to the stool", [chair], room, POSE).target == chair.name


@pytest.fixture
def walled() -> ClearanceMap:
    """8 x 6 m, split by a wall along x = 4 with a gap only at the top (y > 4.8)."""
    heights = np.zeros((81, 61))
    heights[39:42, :48] = 1.0
    return ClearanceMap(heights, (0.0, 0.0), 0.0)


def test_route_goes_around_the_wall_and_waypoints_can_be_walked_to(walled):
    here, goal = (2.0, 1.0), (6.0, 1.0)
    assert walled.line_clearance(here, goal) == 0.0
    path = walled.routes_from(here).path_to(goal)
    assert max(y for _, y in path) > 4.8 and min(walled.at(p) for p in path) >= 0.28
    for _ in range(100):  # follow the waypoints in 20 cm steps
        point = walled.routes_from(here).waypoint(goal)
        step = min(0.2, np.hypot(*np.subtract(point, here)))
        here = tuple(np.add(here, step * np.subtract(point, here) / max(np.hypot(*np.subtract(point, here)), 1e-9)))
        assert walled.at(here) > 0.15
        if np.hypot(*np.subtract(goal, here)) < 0.3:
            break
    else:
        pytest.fail(f"never arrived, last at {here}")


def test_route_is_direct_when_nothing_is_in_the_way(walled):
    assert walled.routes_from((1.0, 1.0)).waypoint((2.5, 4.0)) == (2.5, 4.0)


def test_unreachable_places_have_infinite_cost():
    heights = np.zeros((81, 61))
    heights[39:42] = 1.0
    sealed = ClearanceMap(heights, (0.0, 0.0), 0.0)
    assert np.isinf(sealed.routes_from((2.0, 3.0)).cost_to((6.0, 3.0)))
