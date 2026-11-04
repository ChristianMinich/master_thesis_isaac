import json
from pathlib import Path

import pytest

from navbench.domain.types import Pose
from navbench.episodes.budgets import energy_budget_j, time_budget_s
from navbench.episodes.episode import DistanceBin, Episode, distance_bin
from navbench.episodes.goal import Goal, GoalType


def _episode() -> Episode:
    return Episode(
        episode_id="F1-000001",
        scene_family="F1",
        layout_seed=7,
        start_pose=Pose.from_xy_yaw(0.0, 0.0, 0.0),
        goal=Goal(GoalType.CATEGORY, "fire_extinguisher", "fire_extinguisher"),
        target_instance_name="fire_extinguisher_0",
        shortest_path_m=12.0,
        time_budget_s=time_budget_s(12.0),
        energy_budget_j=energy_budget_j(12.0),
    )


@pytest.mark.parametrize(
    ("distance", "expected"),
    [(0.0, DistanceBin.NEAR), (2.9, DistanceBin.NEAR), (3.0, DistanceBin.NEAR),
     (10.0, DistanceBin.NEAR), (10.1, DistanceBin.MID),
     (30.0, DistanceBin.MID), (30.1, DistanceBin.FAR), (80.0, DistanceBin.FAR)],
)
def test_distance_bin_boundaries(distance: float, expected: DistanceBin) -> None:
    assert distance_bin(distance) == expected


@pytest.mark.parametrize("distance", [80.1, 200.0, -0.1, -5.0])
def test_distance_bin_out_of_range_raises(distance: float) -> None:
    with pytest.raises(ValueError):
        distance_bin(distance)


def test_episode_distance_bin_property() -> None:
    assert _episode().distance_bin == DistanceBin.MID


def test_episode_json_round_trip(tmp_path: Path) -> None:
    episode = _episode()
    path = tmp_path / "episode.json"
    episode.to_json(path)
    loaded = Episode.from_json(path)
    assert loaded == episode
    assert json.loads(path.read_text())["distance_bin"] == "mid"


def test_time_budget_formula() -> None:
    # 60 + 3 * 12 / 0.5 = 60 + 72 = 132
    assert time_budget_s(12.0) == pytest.approx(132.0)


def test_energy_budget_formula() -> None:
    assert energy_budget_j(10.0, per_metre_cost_j=5.0) == pytest.approx(100.0)
