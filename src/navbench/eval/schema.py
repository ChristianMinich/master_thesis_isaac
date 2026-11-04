"""Frozen metric schema -- BENCHMARK_SPEC.md "Dependent variables".

Scoped to this slice's Must-priority metrics only (DV1-DV4, DV9, DV11, plus
the episode count they were computed over). The other 14 dependent variables
(DV5-DV8, DV10, DV12-DV20) need perturbations, other goal types, rounds, or a
real approach comparison that don't exist yet -- see PLAN_BENCHMARK.md. Same
enforcement pattern as ``src/go2_paradigms/eval/schema.py``: a missing or
unexpected key is an error, not a warning, because a metric that silently
stops being reported is indistinguishable from one nobody remembered to add.
"""

from __future__ import annotations

METRIC_SCHEMA: dict[str, str] = {
    "episode_count": "DV-support: number of episodes the metrics below were computed over",
    "inspection_success_rate": "DV1: nav success + right instance + viewpoint band, fraction",
    "navigation_success_rate": "DV2: STOP within 1.0 m with target in view, fraction",
    "spl": "DV3: success weighted by path length, 0-1",
    "wrong_target_rate": "DV4: STOP at a non-target or wrong-instance stop, fraction",
    "collision_rate_per_100m": "DV9: static-object contacts per 100 m travelled",
    "fall_rate_per_1000": "DV11: falls per 1000 episodes",
}

_SCHEMA_KEYS = frozenset(METRIC_SCHEMA)


class MetricSchemaError(ValueError):
    """Raised by validate() -- a missing or unexpected metric key."""


def validate(metrics: dict[str, object]) -> None:
    """MUST be called on every eval run's output before it's accepted anywhere
    downstream. Raises on the first problem rather than collecting all of them."""
    got = frozenset(metrics)
    missing = _SCHEMA_KEYS - got
    if missing:
        raise MetricSchemaError(f"eval output is missing required metric(s): {sorted(missing)}")
    extra = got - _SCHEMA_KEYS
    if extra:
        raise MetricSchemaError(
            f"eval output has unexpected metric(s) not in METRIC_SCHEMA: {sorted(extra)} "
            "-- add them to eval/schema.py first if they're meant to be permanent, don't "
            "let the schema drift silently"
        )
