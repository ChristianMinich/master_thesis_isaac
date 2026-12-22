"""Pure-python tests for the demo video's drawing -- no Isaac Sim."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("cv2")
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "isaac_unitree_starter"))

from demo_video import SIZE, Composer, FloorPlan, State


@pytest.fixture
def plan() -> FloorPlan:
    heights = np.zeros((81, 81))
    heights[38:43, 20:60] = 1.0  # a 1 m high shelf along x = 0
    return FloorPlan(heights, (-2.0, -2.0), 0.05)


def test_view_is_blocked_by_what_stands_in_between(plan):
    assert not plan.sees((-1.8, 0.0, 0.6), (1.5, 0.0))
    assert plan.sees((-1.8, 0.0, 0.6), (-0.5, 0.0))
    assert plan.sees((-1.0, 0.0, 6.0), (1.5, 0.0))  # from high above


def test_map_is_north_up(plan):
    composer = Composer(plan, "title", 0.5)
    (left, low), (right, high) = composer._screen((-1.0, -1.0)), composer._screen((1.0, 1.0))
    assert right > left and high < low


@pytest.mark.parametrize("status", ["waiting", "walking", "goal", "fall"])
def test_every_state_draws_a_full_frame(plan, status):
    image = np.full((48, 64, 3), 128, np.uint8)
    empty = State(prompt="go", status=status)
    full = State(
        prompt="go", status=status, goal=(1.0, 1.0), track=[(0.0, 0.0), (0.5, 0.5)], plan=np.ones((15, 2)),
        distances=[(0.0, 1.4), (1.0, 0.7)], clearance_m=0.4, plan_error_m=0.1,
    )
    for state in (empty, full):
        assert Composer(plan, "title", 0.5).compose(image, image, state).shape == (SIZE[1], SIZE[0], 3)
