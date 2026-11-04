"""Fixed episode records.

BENCHMARK_SPEC.md "Episode design": "Fixed episode files. Start pose, goal,
layout seed and perturbation seed are stored in JSON and published with the
results." Perturbation seeds are omitted for this slice (P0/nominal only, see
PLAN_BENCHMARK.md) -- the field names below leave room for them without a
later schema break.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any

from navbench.domain.types import Pose
from navbench.episodes.goal import Goal


class DistanceBin(Enum):
    """Shortest-path distance bin (BENCHMARK_SPEC "Episode design")."""

    NEAR = "near"
    MID = "mid"
    FAR = "far"


def distance_bin(shortest_path_m: float) -> DistanceBin:
    """Bin a shortest-path distance per BENCHMARK_SPEC: near 3-10 m, mid 10-30 m,
    far 30-80 m (up to 150 m in tunnels -- not applicable to F1).

    BENCHMARK_SPEC's "near" lower bound of 3 m assumes a multi-family
    benchmark where episodes are deliberately sampled to be at least that far
    apart. F1's single small room has no such guarantee -- `sample_category_
    goal` can legitimately pick a same-class instance closer than 3 m from
    spawn (found live: a 10-episode run crashed here on exactly this case,
    shortest_path_m=2.68). A real, closer-than-expected episode should still
    be scored, not crash the harness, so anything below 3 m is folded into
    NEAR rather than rejected.

    Raises:
        ValueError: if the distance is negative or > 80 m.
    """
    if shortest_path_m < 0.0:
        raise ValueError(f"shortest_path_m={shortest_path_m} cannot be negative")
    if shortest_path_m <= 10.0:
        return DistanceBin.NEAR
    if shortest_path_m <= 30.0:
        return DistanceBin.MID
    if shortest_path_m <= 80.0:
        return DistanceBin.FAR
    raise ValueError(
        f"shortest_path_m={shortest_path_m} is outside BENCHMARK_SPEC's near/mid/far "
        "bins (<= 80 m) for a non-tunnel family"
    )


@dataclass
class Episode:
    """One fixed episode: everything needed to reproduce it exactly.

    Attributes:
        episode_id: Stable identifier, e.g. ``"F1-000042"``.
        scene_family: One of BENCHMARK_SPEC's scene family codes (``"F1"`` for
            this slice).
        layout_seed: Seed passed to the scene's layout generator.
        start_pose: The robot's spawn pose.
        goal: The resolved goal for this episode.
        target_instance_name: Ground-truth ``SemanticInstance.instance_name``
            used to score success (never exposed to the agent under test).
        shortest_path_m: Geodesic distance from ``start_pose`` to the target's
            inspection band, used for distance binning and budgets.
        time_budget_s: Episode time budget (``episodes.budgets.time_budget_s``).
        energy_budget_j: Episode energy budget (``episodes.budgets.energy_budget_j``).
    """

    episode_id: str
    scene_family: str
    layout_seed: int
    start_pose: Pose
    goal: Goal
    target_instance_name: str
    shortest_path_m: float
    time_budget_s: float
    energy_budget_j: float

    @property
    def distance_bin(self) -> DistanceBin:
        """This episode's near/mid/far bin."""
        return distance_bin(self.shortest_path_m)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable mapping."""
        return {
            "episode_id": self.episode_id,
            "scene_family": self.scene_family,
            "layout_seed": self.layout_seed,
            "start_pose": [float(v) for v in self.start_pose.as_array()],
            "goal": self.goal.to_dict(),
            "target_instance_name": self.target_instance_name,
            "shortest_path_m": self.shortest_path_m,
            "distance_bin": self.distance_bin.value,
            "time_budget_s": self.time_budget_s,
            "energy_budget_j": self.energy_budget_j,
        }

    @staticmethod
    def from_dict(data: dict[str, Any]) -> Episode:
        """Inverse of :meth:`to_dict` (``distance_bin`` is derived, not stored)."""
        return Episode(
            episode_id=data["episode_id"],
            scene_family=data["scene_family"],
            layout_seed=data["layout_seed"],
            start_pose=Pose.from_array(data["start_pose"]),
            goal=Goal.from_dict(data["goal"]),
            target_instance_name=data["target_instance_name"],
            shortest_path_m=data["shortest_path_m"],
            time_budget_s=data["time_budget_s"],
            energy_budget_j=data["energy_budget_j"],
        )

    def to_json(self, path: Path) -> None:
        """Write this episode as the fixed episode JSON file."""
        path.write_text(json.dumps(self.to_dict(), indent=2))

    @staticmethod
    def from_json(path: Path) -> Episode:
        """Read a fixed episode JSON file."""
        return Episode.from_dict(json.loads(path.read_text()))
