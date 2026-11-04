"""Time and energy budgets.

BENCHMARK_SPEC.md "Episode design":

    Time budget. Starting value: 60 s plus three times the shortest-path
    length at 0.5 m/s. Calibrate it in the pilot.

    Energy budget. Twice the energy the frozen locomotion policy uses on the
    shortest path.
"""

from __future__ import annotations

REFERENCE_SPEED_MPS = 0.5
"""The spec's own reference speed for the time-budget formula (not the 0.8 m/s
command cap -- the budget is deliberately generous relative to top speed)."""

TIME_BUDGET_BASE_S = 60.0
TIME_BUDGET_PATH_MULTIPLIER = 3.0

DEFAULT_ENERGY_PER_METRE_J = 45.0
"""Placeholder per-metre mechanical-energy cost for the frozen locomotion
policy. Not yet measured from a live rollout (see PLAN_BENCHMARK.md) -- chosen
as a round number in the plausible range for a ~15 kg quadruped walking at
~0.5 m/s, so budgets are finite and episodes can terminate, not a validated
figure. Replace with a measured value before any reported result relies on
energy-budget timeouts."""

ENERGY_BUDGET_MULTIPLIER = 2.0


def time_budget_s(shortest_path_m: float) -> float:
    """Return the per-episode time budget in seconds."""
    return TIME_BUDGET_BASE_S + TIME_BUDGET_PATH_MULTIPLIER * shortest_path_m / REFERENCE_SPEED_MPS


def energy_budget_j(
    shortest_path_m: float, per_metre_cost_j: float = DEFAULT_ENERGY_PER_METRE_J
) -> float:
    """Return the per-episode energy budget in joules.

    Args:
        shortest_path_m: Geodesic distance from spawn to the target.
        per_metre_cost_j: Measured (or, until measured, placeholder) mechanical
            energy per metre of the frozen locomotion policy.
    """
    return ENERGY_BUDGET_MULTIPLIER * per_metre_cost_j * shortest_path_m
