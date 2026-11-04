"""Episode generation: goal sampling, episode records, time/energy budgets.

BENCHMARK_SPEC.md "Episode design" / "How the goal is given", scoped to the F1
scene family and category goals for the first working slice (see
PLAN_BENCHMARK.md).
"""

from navbench.episodes.budgets import energy_budget_j, time_budget_s
from navbench.episodes.episode import DistanceBin, Episode, distance_bin
from navbench.episodes.goal import Goal, GoalType, sample_category_goal, sample_tag_goal

__all__ = [
    "DistanceBin",
    "Episode",
    "Goal",
    "GoalType",
    "distance_bin",
    "energy_budget_j",
    "sample_category_goal",
    "sample_tag_goal",
    "time_budget_s",
]
