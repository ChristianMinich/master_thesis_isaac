"""Cross-seed aggregation for go2-paradigms eval results (SPEC.md §13).

MUST use rliable (`google-research/rliable`) for interquartile mean (IQM) point
estimates with stratified bootstrap confidence intervals -- explicitly NOT mean +/-
std. Spec's own words: "With 5 seeds and heavy-tailed locomotion returns, mean +/- std
will not separate the arms."

Environment note -- TWO separate real incompatibilities found live while standing this
module up, both in rliable's own dependency `arch`, not in this project's code:

1. `arch>=7` calls `pandas.util._decorators.deprecate_kwarg` with the pre-pandas-3
   two-positional-argument signature -- under pandas>=3 this raises
   `TypeError: deprecate_kwarg() missing 1 required positional argument:
   'new_arg_name'` at import time (`from rliable import library`), before any of this
   module's own code even runs. Fix: pin `pandas<3`.
2. `arch>=8` tightened its own bootstrap kwarg type-checking to reject anything that
   isn't an ndarray/DataFrame/Series -- but rliable's own `StratifiedBootstrap`
   unconditionally forwards `random_state=<None or RandomState>` as a kwarg to
   `arch`'s constructor, so `arch>=8` raises `TypeError: Only NumPy arrays and pandas
   DataFrames and Series are supported in keyword arguments. Input `random_state` has
   type <class 'NoneType'>` (or `RandomState`) on **every** call into
   `get_interval_estimates`/`create_performance_profile`, regardless of what this
   project passes. `import rliable` alone does not surface this -- it only breaks at
   call time. Fix: pin `arch<8` as well.

Confirmed this is not just a local quirk: the shared `<isaacsim>/python.sh`
interpreter (used by this project's GPU-training work, an entirely separate
dependency set from this package) already has `rliable` installed with `arch==8.0.0`
and pandas 3.0.3 -- i.e. broken by incompatibility #2 above. That environment was left
untouched (it's shared with concurrent GPU-training agents, out of this package's
scope to modify) -- see PLAN.md's Phase 4.2 notes.

Fix actually in effect for this package: pin `pandas<3` AND `arch<8` alongside
`rliable`. This repo's `.venv-analysis` (repo root) already carries the correct
combination (numpy 2.4.6, pandas 2.3.3, scipy 1.17.1, arch 7.2.0, rliable 1.2.0) --
run anything in `analysis/` with `.venv-analysis/bin/python3`. Do not use the bare
system `python3` (no numpy at all) or `<isaacsim>/python.sh` (broken rliable install,
and an unrelated dependency set regardless).

Input convention follows rliable's own: a `score_dict` maps `arm_name` to an array of
per-seed scalar scores for one metric. rliable's native shape is
`(num_runs x num_tasks)`; a flat 1D `(num_seeds,)` array (the common case here -- one
suite, one metric, no multi-task averaging) is accepted and reshaped automatically.

Metric values from `eval/schema.py`'s `METRIC_SCHEMA` are per-run scalars, except
`lin_vel_mae` and `ang_vel_mae`, which are stored as 2-element `[flat, on_obstacle]`
values (see `eval/probes.py`'s `VelocityTrackingProbe`) -- `flatten_run` below expands
those into `<key>_flat` / `<key>_on_obstacle` so every aggregated metric is a plain
scalar-per-seed series.

`env_steps_to_80pct`, `wall_clock_hours`, and `gpu_hours` are training-history metrics
the eval harness cannot itself produce (see `eval/harness.py`'s docstring) -- until a
run's `metadata.json`/`progress.jsonl` is wired in to backfill them, they are recorded
as NaN in every real eval JSON this session produced. `aggregate_all_metrics` treats a
metric that is NaN across *every* seed of *every* arm as "not yet instrumented" and
reports it as unavailable rather than crashing; a metric that is NaN for only *some*
seeds is treated as a real data problem and raises, since that's silent partial data
loss, not an unimplemented feature.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping, Sequence

import numpy as np
from rliable import library as rly
from rliable import metrics as rliable_metrics

from go2_paradigms.eval.schema import METRIC_SCHEMA, validate

# Keys in METRIC_SCHEMA that are stored as a 2-element [flat, on_obstacle] sequence
# rather than a scalar (§8.1: "reported flat vs on-obstacle separately", one schema key
# each -- see this module's docstring and eval/probes.py's VelocityTrackingProbe).
_SPLIT_METRIC_KEYS: dict[str, tuple[str, str]] = {
    "lin_vel_mae": ("flat", "on_obstacle"),
    "ang_vel_mae": ("flat", "on_obstacle"),
}

# Whether a *larger* value of each flattened metric is the better outcome. Used to
# orient performance profiles and to annotate report tables -- not used by
# compute_iqm_with_ci itself, which is polarity-agnostic (IQM of whatever's handed to
# it). param_count has no "better" direction -- it's reported for context (spec §13:
# "without [param count and update-to-data ratio], 'the world model is more
# sample-efficient' is not a meaningful claim"), not ranked.
HIGHER_IS_BETTER: dict[str, bool] = {
    "success_rate": True,
    "mean_terrain_level": True,
    "distance_before_failure": True,
    "lin_vel_mae_flat": False,
    "lin_vel_mae_on_obstacle": False,
    "ang_vel_mae_flat": False,
    "ang_vel_mae_on_obstacle": False,
    "foot_collisions_per_m": False,
    "body_collisions_per_s": False,
    "stumbles_per_s": False,
    "falls_per_km": False,
    "cost_of_transport": False,
    "mean_torque": False,
    "torque_saturation_frac": False,
    "action_rate_rms": False,
    "joint_acc_rms": False,
    "inference_latency_ms_mean": False,
    "inference_latency_ms_p99": False,
    "env_steps_to_80pct": False,
    "wall_clock_hours": False,
    "gpu_hours": False,
    # param_count intentionally has no entry -- see docstring above.
}


def flatten_metric_value(key: str, value: object) -> dict[str, float]:
    """Expand one METRIC_SCHEMA entry into {flattened_key: scalar}. Scalars pass
    through unchanged under their own key; the two split (flat/on_obstacle) keys
    expand into two scalars each."""
    if key in _SPLIT_METRIC_KEYS:
        suffixes = _SPLIT_METRIC_KEYS[key]
        values = list(value)  # tolerate tensor/list/tuple
        if len(values) != len(suffixes):
            raise ValueError(
                f"metric {key!r} expected {len(suffixes)} components ({suffixes}), "
                f"got {len(values)}: {value!r}"
            )
        return {f"{key}_{suffix}": float(v) for suffix, v in zip(suffixes, values)}
    return {key: float(value)}


def flatten_run(record: Mapping[str, object], *, validate_schema: bool = True) -> dict[str, float]:
    """Validate one eval run against METRIC_SCHEMA (unless disabled) and flatten it
    into a flat {metric_key: scalar} dict, expanding the two split metrics."""
    if validate_schema:
        validate(dict(record))
    flat: dict[str, float] = {}
    for key in METRIC_SCHEMA:
        flat.update(flatten_metric_value(key, record[key]))
    return flat


def flattened_metric_keys() -> list[str]:
    """All metric keys after flattening (22 -- the 20 schema keys, minus the 2 split
    keys, plus the 4 scalars they expand into)."""
    keys: list[str] = []
    for key in METRIC_SCHEMA:
        placeholder = [0.0, 0.0] if key in _SPLIT_METRIC_KEYS else 0.0
        keys.extend(flatten_metric_value(key, placeholder).keys())
    return keys


def _as_score_matrix(scores: Sequence[float] | np.ndarray) -> np.ndarray:
    """Coerce to rliable's (num_runs x num_tasks) convention. A 1D (num_seeds,) input
    -- one task -- is reshaped to (num_seeds, 1); an already-2D input passes through."""
    arr = np.asarray(scores, dtype=float)
    if arr.ndim == 1:
        arr = arr[:, None]
    elif arr.ndim != 2:
        raise ValueError(
            f"expected a 1D (num_seeds,) or 2D (num_seeds, num_tasks) score array, "
            f"got shape {arr.shape}"
        )
    return arr


def compute_iqm_with_ci(
    score_dict: Mapping[str, Sequence[float] | np.ndarray],
    *,
    reps: int = 50_000,
    confidence_interval_size: float = 0.95,
    random_state: int | np.random.RandomState | None = None,
    min_seeds: int = 2,
) -> tuple[dict[str, float], dict[str, np.ndarray]]:
    """IQM point estimate + stratified bootstrap confidence interval, per arm, for one
    metric (SPEC.md §13). This is the single required entry point: it MUST be used
    instead of mean +/- std anywhere an arm-to-arm comparison is reported.

    Args:
        score_dict: {arm_name: per-seed scalar scores}, one metric's values across
            seeds. Accepts a flat (num_seeds,) sequence per arm -- the normal case
            here, one suite/one metric -- or rliable's native (num_seeds, num_tasks)
            matrix for multi-task aggregation.
        reps: bootstrap replications (rliable's tutorial default is 50000 for final
            reported CIs; use fewer for quick iteration, e.g. while developing).
        confidence_interval_size: CI coverage, e.g. 0.95 for a 95% CI.
        random_state: int seed or np.random.RandomState, for reproducible CIs.
        min_seeds: minimum seeds required per arm (default 2 -- bootstrap needs at
            least this many resample; spec's actual target is 5).

    Returns:
        point_estimates: {arm_name: IQM scalar}.
        interval_estimates: {arm_name: np.ndarray shape (2,) -> [lower, upper]}.
    """
    if not score_dict:
        raise ValueError("score_dict is empty -- nothing to aggregate")

    matrices: dict[str, np.ndarray] = {}
    for arm, scores in score_dict.items():
        matrix = _as_score_matrix(scores)
        if matrix.shape[0] < min_seeds:
            raise ValueError(
                f"arm {arm!r} has only {matrix.shape[0]} seed(s) -- need at least "
                f"{min_seeds} for a bootstrap CI (spec's target is 5)"
            )
        if np.isnan(matrix).any():
            raise ValueError(
                f"arm {arm!r} has NaN score(s) among its seeds -- aggregate_all_metrics "
                "treats all-NaN-across-every-arm as 'not yet instrumented', but a "
                "partial NaN here means real seed data is missing, not that the metric "
                "is unimplemented"
            )
        matrices[arm] = matrix

    if isinstance(random_state, int):
        random_state = np.random.RandomState(random_state)

    def iqm_fn(scores: np.ndarray) -> np.ndarray:
        return np.array([rliable_metrics.aggregate_iqm(scores)])

    raw_points, raw_intervals = rly.get_interval_estimates(
        matrices,
        iqm_fn,
        reps=reps,
        confidence_interval_size=confidence_interval_size,
        random_state=random_state,
    )
    point_estimates = {arm: float(v[0]) for arm, v in raw_points.items()}
    # iqm_fn returns a length-1 array (one "frame"), so get_interval_estimates hands
    # back CIs shaped (2, 1) per arm -- squeeze to the documented (2,) [lower, upper].
    interval_estimates = {arm: np.asarray(ci).reshape(2) for arm, ci in raw_intervals.items()}
    return point_estimates, interval_estimates


@dataclass(frozen=True)
class AggregatedMetric:
    """Per-metric aggregation result across all arms for one suite."""

    metric: str
    higher_is_better: bool | None  # None for metrics with no "better" direction (param_count)
    n_seeds: dict[str, int]
    iqm: dict[str, float] = field(default_factory=dict)
    ci_lower: dict[str, float] = field(default_factory=dict)
    ci_upper: dict[str, float] = field(default_factory=dict)
    available: bool = True
    unavailable_reason: str | None = None


def aggregate_all_metrics(
    arm_runs: Mapping[str, Sequence[Mapping[str, object]]],
    *,
    reps: int = 50_000,
    confidence_interval_size: float = 0.95,
    random_state: int | np.random.RandomState | None = None,
    min_seeds: int = 2,
) -> dict[str, AggregatedMetric]:
    """Aggregate every flattened METRIC_SCHEMA key across seeds, for every arm, in one
    call -- what `report.py`'s metric table is built from.

    Args:
        arm_runs: {arm_name: [one validated METRIC_SCHEMA dict per seed]}.
        reps, confidence_interval_size, random_state: forwarded to
            `compute_iqm_with_ci` for every metric.
        min_seeds: forwarded to `compute_iqm_with_ci`.

    Returns:
        {flattened_metric_key: AggregatedMetric}. A metric that is NaN across every
        seed of every arm (the training-history metrics before `metadata.json` is
        wired in) comes back with `available=False` instead of raising.
    """
    if not arm_runs:
        raise ValueError("arm_runs is empty -- nothing to aggregate")

    flattened: dict[str, list[dict[str, float]]] = {
        arm: [flatten_run(run) for run in runs] for arm, runs in arm_runs.items()
    }
    metric_keys = list(next(iter(flattened.values()))[0].keys())

    results: dict[str, AggregatedMetric] = {}
    for metric in metric_keys:
        per_arm_values = {arm: [run[metric] for run in runs] for arm, runs in flattened.items()}
        all_values = [v for values in per_arm_values.values() for v in values]

        if all(np.isnan(v) for v in all_values):
            results[metric] = AggregatedMetric(
                metric=metric,
                higher_is_better=HIGHER_IS_BETTER.get(metric),
                n_seeds={arm: len(v) for arm, v in per_arm_values.items()},
                available=False,
                unavailable_reason=(
                    "NaN for every seed of every arm -- not yet backfilled from "
                    "training metadata (see eval/harness.py's training_metadata arg)"
                ),
            )
            continue

        n_seeds = {arm: len(v) for arm, v in per_arm_values.items()}
        point_estimates, interval_estimates = compute_iqm_with_ci(
            per_arm_values,
            reps=reps,
            confidence_interval_size=confidence_interval_size,
            random_state=random_state,
            min_seeds=min_seeds,
        )
        results[metric] = AggregatedMetric(
            metric=metric,
            higher_is_better=HIGHER_IS_BETTER.get(metric),
            n_seeds=n_seeds,
            iqm=point_estimates,
            ci_lower={arm: float(ci[0]) for arm, ci in interval_estimates.items()},
            ci_upper={arm: float(ci[1]) for arm, ci in interval_estimates.items()},
        )
    return results


def orient_for_profile(scores: np.ndarray, higher_is_better: bool) -> np.ndarray:
    """rliable's performance profiles assume a larger raw score is always better
    (fraction of runs with score > tau). Negate lower-is-better metrics (e.g.
    falls_per_km, cost_of_transport) before building tau thresholds/profiles so 'more
    of the arm's mass above tau' still means 'better' after orientation."""
    return scores if higher_is_better else -scores


def compute_sample_efficiency_curve(
    score_matrix_dict: Mapping[str, np.ndarray],
    *,
    reps: int = 2_000,
    confidence_interval_size: float = 0.95,
    random_state: int | np.random.RandomState | None = None,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """IQM + CI at every checkpoint ("frame") along a sample-efficiency curve, per
    rliable's own recommended pattern for `plot_utils.plot_sample_efficiency_curve`.

    Args:
        score_matrix_dict: {arm_name: array shape (num_seeds, num_frames)} -- one
            score per seed per checkpoint, already interpolated onto a common set of
            frames for that axis (see `report.align_to_common_frames`, since env-steps,
            wall-clock, and GPU-hours checkpoints do NOT line up across seeds/arms even
            when the training schedule is nominally identical).

    Returns:
        iqm_scores: {arm_name: array shape (num_frames,)}.
        iqm_cis: {arm_name: array shape (2, num_frames)}.
    """
    if isinstance(random_state, int):
        random_state = np.random.RandomState(random_state)

    def iqm_fn(scores: np.ndarray) -> np.ndarray:
        return np.array(
            [rliable_metrics.aggregate_iqm(scores[..., frame]) for frame in range(scores.shape[-1])]
        )

    return rly.get_interval_estimates(
        dict(score_matrix_dict),
        iqm_fn,
        reps=reps,
        confidence_interval_size=confidence_interval_size,
        random_state=random_state,
    )


def compute_performance_profile(
    score_dict: Mapping[str, np.ndarray],
    tau_list: Sequence[float] | np.ndarray,
    *,
    higher_is_better: bool = True,
    reps: int = 2_000,
    confidence_interval_size: float = 0.95,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Performance profile (fraction of runs/tasks exceeding threshold tau) + bootstrap
    CIs, via rliable's `library.create_performance_profile`. Orients lower-is-better
    metrics first (see `orient_for_profile`) so tau still reads left-to-right as
    'worse -> better' regardless of the underlying metric's polarity."""
    oriented = {
        arm: orient_for_profile(_as_score_matrix(scores), higher_is_better)
        for arm, scores in score_dict.items()
    }
    tau_arr = np.asarray(tau_list, dtype=float)
    if not higher_is_better:
        tau_arr = -tau_arr[::-1]
    return rly.create_performance_profile(
        oriented,
        tau_arr,
        reps=reps,
        confidence_interval_size=confidence_interval_size,
    )
