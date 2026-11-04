"""Per-suite analysis reports (SPEC.md §13), built on top of `analysis/aggregate.py`.

Emits, per suite:
  1. a metric table -- arms x every flattened `METRIC_SCHEMA` key, IQM + bootstrap CI
     per cell (never mean +/- std, per `aggregate.py`'s own docstring).
  2. sample-efficiency curves on **three separate axes** -- env steps, wall-clock
     hours, GPU hours -- rendered as three independent figures. Spec §13 is explicit
     these must never be collapsed into one "sample efficiency" number, so there is no
     function anywhere in this module that averages or combines them.
  3. performance profiles (fraction of runs clearing a threshold tau), via rliable's
     own `create_performance_profile`.
  4. a capacity table: param count and update-to-data ratio per arm, alongside the
     results table -- spec §13: "without them, 'the world model is more
     sample-efficient' is not a meaningful claim."

Run this module's code with `.venv-analysis/bin/python3` (see `aggregate.py`'s
docstring for why -- rliable + a pandas<3 pin, not the bare system python3 which has
no numpy at all, and not isaaclab's own python.sh, an unrelated dependency set).

Two inputs this module needs that don't come from an eval JSON at all (the frozen
`METRIC_SCHEMA` deliberately has no room for them, per §8.1's "no more, no fewer"):
  - `SampleEfficiencyLog` (env_steps / wall_clock_hours / gpu_hours / score
    checkpoints over the course of one training run) -- would come from a run's
    `progress.jsonl`, once Phase 6 scaffolding writes one.
  - `ArmTrainingMeta` (num_env_steps, num_gradient_updates) for the update-to-data
    ratio -- would come from a run's `metadata.json` (SPEC.md §9).
Both are accepted as plain, explicitly-constructed inputs here rather than read from a
particular file layout, since neither file format is settled elsewhere in this repo
yet -- wiring a loader for the real format is a follow-up once Phase 6.1/6.2 exist,
not blocked on anything in this module.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Mapping, Sequence

import matplotlib

matplotlib.use("Agg")  # this module renders to files, never to an interactive display
import matplotlib.pyplot as plt
import numpy as np
from rliable import plot_utils

from go2_paradigms.analysis import aggregate as agg
from go2_paradigms.eval.schema import METRIC_SCHEMA, validate

AXES = ("env_steps", "wall_clock_hours", "gpu_hours")
_AXIS_LABELS = {
    "env_steps": "Environment steps",
    "wall_clock_hours": "Wall-clock (hours)",
    "gpu_hours": "GPU-hours",
}

# A curated subset of flattened metrics to render as performance profiles by default
# -- one per section of the schema (task / safety / efficiency), not all 22, since a
# profile plot per metric is a lot of figures; callers can pass an explicit list to
# `build_performance_profiles` to get more.
DEFAULT_PROFILE_METRICS = ("success_rate", "falls_per_km", "cost_of_transport")


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #


def load_run_file(path: str | Path) -> dict[str, object]:
    """Read one eval-run JSON and validate it against METRIC_SCHEMA before accepting
    it anywhere downstream (schema.py's own MUST)."""
    record = json.loads(Path(path).read_text())
    validate(record)
    return record


def load_arm_seed_files(paths: Sequence[str | Path]) -> list[dict[str, object]]:
    """Load and validate a list of per-seed eval-run JSONs for one arm, in the given
    order (callers should sort deterministically, e.g. by seed number, before
    calling)."""
    return [load_run_file(p) for p in paths]


def discover_arm_seed_files(directory: str | Path, arm: str, suite: str) -> list[Path]:
    """Glob `<arm>_<suite>*.json` under `directory`, sorted -- matches both this
    session's real single-seed convention (`a0_in_distribution.json`) and the
    synthetic multi-seed fixtures (`a0_in_distribution_seed{N}.SYNTHETIC.json`)."""
    return sorted(Path(directory).glob(f"{arm}_{suite}*.json"))


# --------------------------------------------------------------------------- #
# 1. Metric table
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class MetricTable:
    suite: str
    arms: tuple[str, ...]
    rows: dict[str, agg.AggregatedMetric]  # keyed by flattened metric name

    def to_json(self) -> dict:
        return {
            "suite": self.suite,
            "arms": list(self.arms),
            "rows": {name: asdict(row) for name, row in self.rows.items()},
        }

    def to_markdown(self) -> str:
        lines = [f"## Metric table -- suite `{self.suite}`", ""]
        header = "| metric | " + " | ".join(self.arms) + " |"
        sep = "|---|" + "---|" * len(self.arms)
        lines += [header, sep]
        for name, row in self.rows.items():
            arrow = "" if row.higher_is_better is None else ("↑" if row.higher_is_better else "↓")
            cells = []
            for arm in self.arms:
                if not row.available:
                    cells.append("n/a")
                    continue
                iqm = row.iqm[arm]
                lo, hi = row.ci_lower[arm], row.ci_upper[arm]
                n = row.n_seeds[arm]
                cells.append(f"{iqm:.4g} [{lo:.4g}, {hi:.4g}] (n={n})")
            note = "" if row.available else f" _{row.unavailable_reason}_"
            lines.append(f"| {name} {arrow} | " + " | ".join(cells) + f" |{note}")
        return "\n".join(lines)


def build_metric_table(
    suite: str,
    arm_runs: Mapping[str, Sequence[Mapping[str, object]]],
    *,
    reps: int = 50_000,
    confidence_interval_size: float = 0.95,
    random_state: int | np.random.RandomState | None = None,
    min_seeds: int = 2,
) -> MetricTable:
    """IQM + bootstrap-CI table, arms x every flattened METRIC_SCHEMA key, per
    SPEC.md §13. Thin wrapper around `aggregate.aggregate_all_metrics` that also
    carries suite/arm identity for rendering."""
    rows = agg.aggregate_all_metrics(
        arm_runs,
        reps=reps,
        confidence_interval_size=confidence_interval_size,
        random_state=random_state,
        min_seeds=min_seeds,
    )
    return MetricTable(suite=suite, arms=tuple(arm_runs.keys()), rows=rows)


# --------------------------------------------------------------------------- #
# 2. Sample-efficiency curves -- three separate axes, never collapsed
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class SampleEfficiencyLog:
    """One arm, one seed's training-time checkpoints. All four arrays are parallel
    and the same length; `env_steps`/`wall_clock_hours`/`gpu_hours` need not be
    aligned across seeds or arms -- `align_to_common_frames` handles that."""

    env_steps: np.ndarray
    wall_clock_hours: np.ndarray
    gpu_hours: np.ndarray
    score: np.ndarray

    def __post_init__(self) -> None:
        lengths = {len(self.env_steps), len(self.wall_clock_hours), len(self.gpu_hours), len(self.score)}
        if len(lengths) != 1:
            raise ValueError(f"SampleEfficiencyLog arrays must be the same length, got {lengths}")


def align_to_common_frames(
    seed_logs: Sequence[SampleEfficiencyLog], axis: str, common_frames: np.ndarray
) -> np.ndarray:
    """Interpolate each seed's (axis, score) curve onto a shared `common_frames` grid
    via `np.interp` (edge values used outside each seed's observed range -- flat
    extrapolation, since a checkpoint schedule that ran short shouldn't be treated as
    having crashed to zero). Returns array shape (num_seeds, len(common_frames))."""
    if axis not in AXES:
        raise ValueError(f"axis must be one of {AXES}, got {axis!r}")
    rows = []
    for log in seed_logs:
        x = getattr(log, axis)
        order = np.argsort(x)
        rows.append(np.interp(common_frames, x[order], log.score[order]))
    return np.asarray(rows)


def compute_three_axis_sample_efficiency(
    arm_logs: Mapping[str, Sequence[SampleEfficiencyLog]],
    *,
    num_frames: int = 20,
    reps: int = 2_000,
    confidence_interval_size: float = 0.95,
    random_state: int | np.random.RandomState | None = None,
) -> dict[str, tuple[np.ndarray, dict[str, np.ndarray], dict[str, np.ndarray]]]:
    """Build IQM + CI sample-efficiency curves independently on each of the three
    axes. Returns {axis: (common_frames, iqm_scores_per_arm, iqm_cis_per_arm)} --
    exactly three independent entries, deliberately not combined into one.
    """
    results: dict[str, tuple[np.ndarray, dict[str, np.ndarray], dict[str, np.ndarray]]] = {}
    for axis in AXES:
        all_values = np.concatenate(
            [getattr(log, axis) for logs in arm_logs.values() for log in logs]
        )
        common_frames = np.linspace(all_values.min(), all_values.max(), num_frames)
        score_matrix_dict = {
            arm: align_to_common_frames(logs, axis, common_frames) for arm, logs in arm_logs.items()
        }
        iqm_scores, iqm_cis = agg.compute_sample_efficiency_curve(
            score_matrix_dict,
            reps=reps,
            confidence_interval_size=confidence_interval_size,
            random_state=random_state,
        )
        results[axis] = (common_frames, iqm_scores, iqm_cis)
    return results


def plot_sample_efficiency_curves(
    curves: Mapping[str, tuple[np.ndarray, dict[str, np.ndarray], dict[str, np.ndarray]]],
    out_dir: str | Path,
    *,
    score_label: str = "IQM score",
    file_prefix: str = "sample_efficiency",
) -> dict[str, Path]:
    """Render one PNG per axis (never one combined figure -- see module docstring).
    `curves` is `compute_three_axis_sample_efficiency`'s return value."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}
    for axis, (frames, iqm_scores, iqm_cis) in curves.items():
        fig, ax = plt.subplots(figsize=(6, 4))
        plot_utils.plot_sample_efficiency_curve(
            frames,
            iqm_scores,
            iqm_cis,
            algorithms=list(iqm_scores.keys()),
            xlabel=_AXIS_LABELS[axis],
            ylabel=score_label,
            ax=ax,
        )
        ax.legend()  # plot_sample_efficiency_curve sets per-line labels but never calls legend() itself
        out_path = out_dir / f"{file_prefix}_{axis}.png"
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        paths[axis] = out_path
    return paths


# --------------------------------------------------------------------------- #
# 3. Performance profiles
# --------------------------------------------------------------------------- #


def build_performance_profile(
    arm_runs: Mapping[str, Sequence[Mapping[str, object]]],
    metric: str,
    *,
    tau_list: Sequence[float] | np.ndarray | None = None,
    num_tau: int = 21,
    reps: int = 2_000,
    confidence_interval_size: float = 0.95,
) -> tuple[np.ndarray, dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Performance profile for one flattened metric across all arms. Defaults
    `tau_list` to 21 evenly spaced thresholds spanning the observed range of the
    metric across all arms/seeds."""
    flattened = {arm: [agg.flatten_run(r) for r in runs] for arm, runs in arm_runs.items()}
    score_dict = {arm: np.array([r[metric] for r in runs]) for arm, runs in flattened.items()}
    higher_is_better = agg.HIGHER_IS_BETTER.get(metric, True)

    if tau_list is None:
        all_scores = np.concatenate(list(score_dict.values()))
        tau_list = np.linspace(all_scores.min(), all_scores.max(), num_tau)
    tau_arr = np.asarray(tau_list, dtype=float)

    profiles, profile_cis = agg.compute_performance_profile(
        score_dict,
        tau_arr,
        higher_is_better=higher_is_better,
        reps=reps,
        confidence_interval_size=confidence_interval_size,
    )
    return tau_arr, profiles, profile_cis


def plot_performance_profile(
    tau: np.ndarray,
    profiles: Mapping[str, np.ndarray],
    profile_cis: Mapping[str, np.ndarray],
    metric: str,
    out_path: str | Path,
) -> Path:
    fig, ax = plt.subplots(figsize=(6, 4))
    plot_utils.plot_performance_profiles(
        dict(profiles),
        tau,
        performance_profile_cis=dict(profile_cis),
        xlabel=f"{metric} threshold (oriented so right = better)",
        ax=ax,
    )
    ax.legend()  # plot_performance_profiles sets per-line labels but never calls legend() itself
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


def build_performance_profiles(
    arm_runs: Mapping[str, Sequence[Mapping[str, object]]],
    out_dir: str | Path,
    *,
    metrics: Sequence[str] = DEFAULT_PROFILE_METRICS,
    reps: int = 2_000,
) -> dict[str, dict[str, object]]:
    """Build + plot performance profiles for a curated list of metrics (defaults to
    `DEFAULT_PROFILE_METRICS`). Returns {metric: {"tau": ..., "profiles": ...,
    "profile_cis": ..., "png": Path}}."""
    out_dir = Path(out_dir)
    results: dict[str, dict[str, object]] = {}
    for metric in metrics:
        tau, profiles, cis = build_performance_profile(arm_runs, metric, reps=reps)
        png_path = plot_performance_profile(
            tau, profiles, cis, metric, out_dir / f"performance_profile_{metric}.png"
        )
        results[metric] = {"tau": tau, "profiles": profiles, "profile_cis": cis, "png": png_path}
    return results


# --------------------------------------------------------------------------- #
# 4. Capacity: param count + update-to-data ratio
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class ArmTrainingMeta:
    """Fields spec §9 requires every run's `metadata.json` to carry, that are
    relevant to the update-to-data ratio -- not part of METRIC_SCHEMA (§8.1's schema
    is deliberately eval-only, no training internals)."""

    num_env_steps: int
    num_gradient_updates: int


@dataclass(frozen=True)
class ArmCapacity:
    arm: str
    param_count: int
    num_env_steps: int | None = None
    num_gradient_updates: int | None = None
    update_to_data_ratio: float | None = None
    note: str | None = None


def build_capacity_table(
    arm_runs: Mapping[str, Sequence[Mapping[str, object]]],
    training_metadata: Mapping[str, ArmTrainingMeta] | None = None,
) -> dict[str, ArmCapacity]:
    """Param count (read straight off the eval schema, must agree across every seed
    of an arm -- a mismatch means seeds ran different architectures by mistake, which
    is a real bug, not something to silently average away) and update-to-data ratio
    (num_gradient_updates / num_env_steps, from `training_metadata` if supplied --
    spec §13: without this, "more sample-efficient" isn't a meaningful claim)."""
    training_metadata = training_metadata or {}
    table: dict[str, ArmCapacity] = {}
    for arm, runs in arm_runs.items():
        param_counts = {int(r["param_count"]) for r in runs}
        if len(param_counts) != 1:
            raise ValueError(
                f"arm {arm!r} has inconsistent param_count across seeds: {param_counts} "
                "-- seeds should share one architecture"
            )
        param_count = next(iter(param_counts))

        meta = training_metadata.get(arm)
        if meta is None:
            table[arm] = ArmCapacity(
                arm=arm,
                param_count=param_count,
                note="no training_metadata supplied -- update-to-data ratio unavailable "
                "until a run's metadata.json (SPEC.md §9) is wired in",
            )
        else:
            ratio = meta.num_gradient_updates / meta.num_env_steps if meta.num_env_steps else None
            table[arm] = ArmCapacity(
                arm=arm,
                param_count=param_count,
                num_env_steps=meta.num_env_steps,
                num_gradient_updates=meta.num_gradient_updates,
                update_to_data_ratio=ratio,
            )
    return table


def capacity_table_to_markdown(table: Mapping[str, ArmCapacity]) -> str:
    lines = [
        "## Capacity / update-to-data ratio",
        "",
        "| arm | param_count | num_env_steps | num_gradient_updates | update-to-data ratio |",
        "|---|---|---|---|---|",
    ]
    for arm, cap in table.items():
        ratio = "n/a" if cap.update_to_data_ratio is None else f"{cap.update_to_data_ratio:.4g}"
        steps = "n/a" if cap.num_env_steps is None else str(cap.num_env_steps)
        updates = "n/a" if cap.num_gradient_updates is None else str(cap.num_gradient_updates)
        note = f" _{cap.note}_" if cap.note else ""
        lines.append(f"| {arm} | {cap.param_count} | {steps} | {updates} | {ratio} |{note}")
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# Orchestration
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class ReportPaths:
    metric_table_md: Path
    metric_table_json: Path
    capacity_table_md: Path
    capacity_table_json: Path
    performance_profile_pngs: dict[str, Path] = field(default_factory=dict)
    sample_efficiency_pngs: dict[str, Path] = field(default_factory=dict)


def generate_report(
    suite: str,
    arm_runs: Mapping[str, Sequence[Mapping[str, object]]],
    out_dir: str | Path,
    *,
    training_metadata: Mapping[str, ArmTrainingMeta] | None = None,
    sample_efficiency_logs: Mapping[str, Sequence[SampleEfficiencyLog]] | None = None,
    profile_metrics: Sequence[str] = DEFAULT_PROFILE_METRICS,
    reps: int = 50_000,
    profile_reps: int = 2_000,
    confidence_interval_size: float = 0.95,
    random_state: int | np.random.RandomState | None = None,
    min_seeds: int = 2,
) -> ReportPaths:
    """Build every artifact SPEC.md §13 asks for, for one suite, and write them under
    `out_dir`. `sample_efficiency_logs` is optional -- omit it (as this session must,
    with only single final-eval snapshots per arm so far) and that section is simply
    skipped rather than fabricated."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    table = build_metric_table(
        suite,
        arm_runs,
        reps=reps,
        confidence_interval_size=confidence_interval_size,
        random_state=random_state,
        min_seeds=min_seeds,
    )
    metric_table_md = out_dir / "metric_table.md"
    metric_table_md.write_text(table.to_markdown())
    metric_table_json = out_dir / "metric_table.json"
    metric_table_json.write_text(json.dumps(table.to_json(), indent=2))

    capacity = build_capacity_table(arm_runs, training_metadata)
    capacity_table_md = out_dir / "capacity_table.md"
    capacity_table_md.write_text(capacity_table_to_markdown(capacity))
    capacity_table_json = out_dir / "capacity_table.json"
    capacity_table_json.write_text(json.dumps({a: asdict(c) for a, c in capacity.items()}, indent=2))

    profile_results = build_performance_profiles(
        arm_runs, out_dir, metrics=profile_metrics, reps=profile_reps
    )
    performance_profile_pngs = {m: r["png"] for m, r in profile_results.items()}

    sample_efficiency_pngs: dict[str, Path] = {}
    if sample_efficiency_logs is not None:
        curves = compute_three_axis_sample_efficiency(
            sample_efficiency_logs, reps=profile_reps, random_state=random_state
        )
        sample_efficiency_pngs = plot_sample_efficiency_curves(curves, out_dir)

    return ReportPaths(
        metric_table_md=metric_table_md,
        metric_table_json=metric_table_json,
        capacity_table_md=capacity_table_md,
        capacity_table_json=capacity_table_json,
        performance_profile_pngs=performance_profile_pngs,
        sample_efficiency_pngs=sample_efficiency_pngs,
    )
