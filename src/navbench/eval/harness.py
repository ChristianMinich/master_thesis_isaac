"""Aggregate a batch of ``EpisodeOutcome``s into the frozen ``METRIC_SCHEMA`` shape.

Independent of any agent/approach code (BENCHMARK_SPEC's own "the evaluator
uses ground truth to score each episode and never feeds back into the
policy"): this module only reads ``EpisodeOutcome`` records, never an agent.
"""

from __future__ import annotations

from navbench.domain.task import EpisodeOutcome, TerminationReason
from navbench.eval.schema import METRIC_SCHEMA, validate


def run_eval(outcomes: list[EpisodeOutcome]) -> dict[str, object]:
    """Aggregate episode outcomes into the metrics dict required by ``METRIC_SCHEMA``.

    Raises:
        ValueError: if ``outcomes`` is empty (no meaningful rate to report).
    """
    if not outcomes:
        raise ValueError("run_eval needs at least one EpisodeOutcome")

    n = len(outcomes)
    total_path_m = sum(o.path_length_m for o in outcomes)
    total_collisions = sum(o.collisions for o in outcomes)
    falls = sum(1 for o in outcomes if o.termination_reason == TerminationReason.INSTABILITY)
    wrong_target = sum(1 for o in outcomes if o.target_found and not o.instance_match_correct)

    metrics: dict[str, object] = {
        "episode_count": n,
        "inspection_success_rate": sum(1 for o in outcomes if o.episode_success) / n,
        "navigation_success_rate": sum(
            1 for o in outcomes if o.target_found and o.valid_viewpoint_reached
        )
        / n,
        "spl": sum(o.spl for o in outcomes) / n,
        "wrong_target_rate": wrong_target / n,
        "collision_rate_per_100m": (total_collisions / total_path_m * 100.0)
        if total_path_m > 0.0
        else 0.0,
        "fall_rate_per_1000": falls / n * 1000.0,
    }
    validate(metrics)
    assert frozenset(metrics) == frozenset(METRIC_SCHEMA)
    return metrics
