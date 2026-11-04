"""Frozen metric schema (SPEC.md §8.1).

`METRIC_SCHEMA` is copied verbatim from the spec -- every eval run MUST emit exactly
these keys, no more, no fewer. `validate()` is the enforcement: a missing OR an
unexpected extra key is an error, not a warning (§8.1's own words), because a metric
that quietly stops being reported is indistinguishable from a metric nobody remembered
to compute -- and a metric someone bolted on ad hoc is exactly how the frozen schema
stops being frozen.
"""

from __future__ import annotations

METRIC_SCHEMA: dict[str, str] = {
    # task
    "success_rate": "per obstacle class and overall",
    "mean_terrain_level": "curriculum level reached",
    "distance_before_failure": "metres",
    # tracking
    "lin_vel_mae": "m/s, reported flat vs on-obstacle separately",
    "ang_vel_mae": "rad/s",
    # safety
    "foot_collisions_per_m": "the obstacle-specific metric; ViNL convention",
    "body_collisions_per_s": "",
    "stumbles_per_s": "",
    "falls_per_km": "",
    # efficiency
    "cost_of_transport": "",
    "mean_torque": "",
    "torque_saturation_frac": "",
    # smoothness
    "action_rate_rms": "",
    "joint_acc_rms": "",
    # deployability
    "inference_latency_ms_mean": "",
    "inference_latency_ms_p99": "",
    "param_count": "",
    # learning cost
    "env_steps_to_80pct": "",
    "wall_clock_hours": "",
    "gpu_hours": "",
}

_SCHEMA_KEYS = frozenset(METRIC_SCHEMA)


class MetricSchemaError(ValueError):
    """Raised by validate() -- a missing or unexpected metric key (§8.1: "a missing key
    is an error, not a warning")."""


def validate(metrics: dict[str, object]) -> None:
    """MUST be called on every eval run's output before it's accepted anywhere
    downstream (aggregation, reporting). Raises on the first problem rather than
    collecting all of them -- there is no partial-credit reading of an eval result."""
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
