"""Tests for analysis/aggregate.py + analysis/report.py (PLAN.md Phase 4.2/4.3).

Needs numpy + rliable, neither of which is on the bare system `python3` (no numpy at
all) or guaranteed on isaaclab's own `python.sh` (a disjoint dependency set with no
reason to carry rliable/pandas). Run this file with `.venv-analysis/bin/python3 -m
pytest tests/go2_paradigms/test_analysis.py` -- the `importorskip` calls below make it
skip cleanly rather than error if run under an interpreter that lacks them (e.g. the
rest of the project's suite via isaaclab's python.sh).

All data here is fabricated in-memory (no /tmp files, no GPU, no isaaclab) so these
tests are hermetic -- they exercise the exact same code path real 5-seed results will
use once Phase 4.1 produces them, per this module's own docstrings.
"""

from __future__ import annotations

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("rliable")

from go2_paradigms.analysis import aggregate as agg  # noqa: E402
from go2_paradigms.analysis import report as rpt  # noqa: E402
from go2_paradigms.eval.schema import METRIC_SCHEMA, MetricSchemaError  # noqa: E402


def _rliable_bootstrap_actually_works() -> bool:
    """`import rliable` can succeed while `rliable.library.get_interval_estimates`
    still raises at call time -- found live: `rliable` depends on `arch` for its
    stratified bootstrap, and `arch>=8` tightened its own kwarg type-checking to
    reject anything that isn't an ndarray/DataFrame/Series, including the
    `random_state=None` (or `RandomState(...)`) that `rliable`'s own
    `StratifiedBootstrap.__init__` unconditionally forwards -- so `arch>=8` breaks
    every call into rliable's bootstrap, not just this project's use of it. A plain
    `import rliable` check can't catch this; only actually calling it can."""
    try:
        agg.compute_iqm_with_ci({"probe": np.array([1.0, 2.0, 3.0])}, reps=10, min_seeds=2)
        return True
    except Exception:
        return False


if not _rliable_bootstrap_actually_works():
    pytest.skip(
        "rliable's stratified bootstrap doesn't actually work in this interpreter "
        "(needs `arch<8` pinned alongside `pandas<3` -- see aggregate.py's module "
        "docstring). Run these tests with the repo's `.venv-analysis/bin/python3`, "
        "which already has both pins correct, not this interpreter's rliable/arch.",
        allow_module_level=True,
    )


def _make_run(overrides: dict[str, object] | None = None) -> dict[str, object]:
    """One METRIC_SCHEMA-valid run, all zeros/defaults except overrides."""
    record: dict[str, object] = {}
    for key in METRIC_SCHEMA:
        if key in ("lin_vel_mae", "ang_vel_mae"):
            record[key] = [0.5, 0.6]
        elif key == "param_count":
            record[key] = 100_000
        elif key in ("env_steps_to_80pct", "wall_clock_hours", "gpu_hours"):
            record[key] = float("nan")
        else:
            record[key] = 0.5
    if overrides:
        record.update(overrides)
    return record


# --------------------------------------------------------------------------- #
# flatten_run / schema interplay
# --------------------------------------------------------------------------- #


def test_flatten_run_expands_split_metrics_and_keeps_scalars():
    record = _make_run({"lin_vel_mae": [0.1, 0.2], "ang_vel_mae": [0.3, 0.4], "success_rate": 0.75})
    flat = agg.flatten_run(record)
    assert flat["lin_vel_mae_flat"] == 0.1
    assert flat["lin_vel_mae_on_obstacle"] == 0.2
    assert flat["ang_vel_mae_flat"] == 0.3
    assert flat["ang_vel_mae_on_obstacle"] == 0.4
    assert flat["success_rate"] == 0.75
    assert "lin_vel_mae" not in flat and "ang_vel_mae" not in flat
    assert len(flat) == len(METRIC_SCHEMA) - 2 + 4  # 20 - 2 split keys + 4 expanded scalars


def test_flatten_run_rejects_schema_violation():
    with pytest.raises(MetricSchemaError):
        agg.flatten_run({"bogus": 1.0})


def test_flattened_metric_keys_matches_flatten_run_output():
    flat = agg.flatten_run(_make_run())
    assert sorted(agg.flattened_metric_keys()) == sorted(flat.keys())


# --------------------------------------------------------------------------- #
# compute_iqm_with_ci
# --------------------------------------------------------------------------- #


def test_compute_iqm_with_ci_separates_clearly_different_arms():
    rng = np.random.default_rng(0)
    score_dict = {
        "low": rng.normal(0.2, 0.02, size=5),
        "high": rng.normal(0.8, 0.02, size=5),
    }
    point_estimates, interval_estimates = agg.compute_iqm_with_ci(
        score_dict, reps=2_000, random_state=0
    )
    assert point_estimates["low"] < 0.4 < 0.6 < point_estimates["high"]
    # non-overlapping CIs -- the whole point of using IQM+bootstrap over mean+/-std
    # per spec §13: 5 seeds with a real effect size should visibly separate the arms.
    assert interval_estimates["low"][1] < interval_estimates["high"][0]


def test_compute_iqm_with_ci_requires_min_seeds():
    with pytest.raises(ValueError, match="need at least"):
        agg.compute_iqm_with_ci({"a": np.array([1.0, 2.0])}, min_seeds=5)


def test_compute_iqm_with_ci_rejects_partial_nan():
    with pytest.raises(ValueError, match="NaN"):
        agg.compute_iqm_with_ci({"a": np.array([1.0, 2.0, np.nan, 4.0, 5.0])})


def test_compute_iqm_with_ci_returns_two_sided_ci_array():
    _, intervals = agg.compute_iqm_with_ci(
        {"a": np.array([1.0, 2.0, 3.0, 4.0, 5.0])}, reps=500, random_state=0
    )
    assert intervals["a"].shape == (2,)
    assert intervals["a"][0] <= intervals["a"][1]


# --------------------------------------------------------------------------- #
# aggregate_all_metrics
# --------------------------------------------------------------------------- #


def test_aggregate_all_metrics_marks_untracked_training_history_as_unavailable():
    arm_runs = {
        "a": [_make_run({"success_rate": 0.5 + 0.01 * i}) for i in range(5)],
        "b": [_make_run({"success_rate": 0.7 + 0.01 * i}) for i in range(5)],
    }
    results = agg.aggregate_all_metrics(arm_runs, reps=500, random_state=0)
    for key in ("env_steps_to_80pct", "wall_clock_hours", "gpu_hours"):
        assert not results[key].available
        assert "not yet backfilled" in results[key].unavailable_reason

    assert results["success_rate"].available
    assert results["success_rate"].iqm["a"] < results["success_rate"].iqm["b"]


def test_aggregate_all_metrics_covers_every_flattened_key():
    arm_runs = {"a": [_make_run() for _ in range(5)]}
    results = agg.aggregate_all_metrics(arm_runs, reps=200, random_state=0)
    assert set(results.keys()) == set(agg.flattened_metric_keys())


# --------------------------------------------------------------------------- #
# performance profiles
# --------------------------------------------------------------------------- #


def test_performance_profile_higher_is_better_orientation():
    score_dict = {"good": np.array([0.9] * 5), "bad": np.array([0.1] * 5)}
    tau = np.linspace(0.0, 1.0, 5)
    profiles, _ = agg.compute_performance_profile(score_dict, tau, higher_is_better=True, reps=200)
    # "good" should clear every threshold up to 0.9, "bad" should clear almost none.
    assert profiles["good"][0] == 1.0
    assert profiles["bad"][-1] == 0.0


def test_performance_profile_lower_is_better_orientation():
    # falls_per_km-shaped: lower is better. "safe" arm has fewer falls than "risky".
    score_dict = {"safe": np.array([10.0] * 5), "risky": np.array([100.0] * 5)}
    tau = np.linspace(0.0, 150.0, 4)
    profiles, _ = agg.compute_performance_profile(score_dict, tau, higher_is_better=False, reps=200)
    # at the most permissive (smallest) tau, both should clear; "safe" should keep
    # clearing tighter (oriented) thresholds than "risky".
    assert profiles["safe"][0] == 1.0
    assert profiles["safe"].sum() >= profiles["risky"].sum()


# --------------------------------------------------------------------------- #
# sample-efficiency curves (3 axes, never collapsed)
# --------------------------------------------------------------------------- #


def test_align_to_common_frames_interpolates_misaligned_seeds():
    logs = [
        rpt.SampleEfficiencyLog(
            env_steps=np.array([0.0, 100.0]),
            wall_clock_hours=np.array([0.0, 1.0]),
            gpu_hours=np.array([0.0, 1.0]),
            score=np.array([0.0, 1.0]),
        ),
        rpt.SampleEfficiencyLog(
            env_steps=np.array([0.0, 50.0, 100.0]),  # different checkpoint grid
            wall_clock_hours=np.array([0.0, 0.5, 1.0]),
            gpu_hours=np.array([0.0, 0.5, 1.0]),
            score=np.array([0.0, 0.5, 1.0]),
        ),
    ]
    common_frames = np.array([0.0, 50.0, 100.0])
    aligned = rpt.align_to_common_frames(logs, "env_steps", common_frames)
    assert aligned.shape == (2, 3)
    np.testing.assert_allclose(aligned[0], [0.0, 0.5, 1.0])  # linear interp of seed 0
    np.testing.assert_allclose(aligned[1], [0.0, 0.5, 1.0])  # seed 1 already on-grid


def test_sample_efficiency_log_rejects_mismatched_lengths():
    with pytest.raises(ValueError):
        rpt.SampleEfficiencyLog(
            env_steps=np.array([0.0, 1.0]),
            wall_clock_hours=np.array([0.0, 1.0]),
            gpu_hours=np.array([0.0, 1.0]),
            score=np.array([0.0]),
        )


def test_compute_three_axis_sample_efficiency_produces_exactly_three_independent_axes():
    rng = np.random.default_rng(0)

    def fake_logs(final_score):
        return [
            rpt.SampleEfficiencyLog(
                env_steps=np.linspace(0, 100, 5),
                wall_clock_hours=np.linspace(0, 10, 5),
                gpu_hours=np.linspace(0, 5, 5),
                score=np.linspace(0.1, final_score, 5) + rng.normal(0, 0.01, 5),
            )
            for _ in range(5)
        ]

    arm_logs = {"a": fake_logs(0.9), "b": fake_logs(0.3)}
    curves = rpt.compute_three_axis_sample_efficiency(arm_logs, num_frames=6, reps=200, random_state=0)
    assert set(curves.keys()) == set(rpt.AXES)
    for axis, (frames, iqm_scores, iqm_cis) in curves.items():
        assert frames.shape == (6,)
        assert iqm_scores["a"].shape == (6,)
        assert iqm_cis["a"].shape == (2, 6)
    # the three axes must be genuinely independent computations, not the same curve
    # relabeled -- their frame grids differ because env_steps/wall_clock/gpu_hours
    # have different scales in this fixture.
    env_frames = curves["env_steps"][0]
    wall_frames = curves["wall_clock_hours"][0]
    assert not np.allclose(env_frames, wall_frames)


# --------------------------------------------------------------------------- #
# capacity table
# --------------------------------------------------------------------------- #


def test_capacity_table_without_metadata_reports_ratio_unavailable():
    arm_runs = {"a": [_make_run({"param_count": 42}) for _ in range(3)]}
    table = rpt.build_capacity_table(arm_runs)
    assert table["a"].param_count == 42
    assert table["a"].update_to_data_ratio is None
    assert "metadata.json" in table["a"].note


def test_capacity_table_computes_update_to_data_ratio():
    arm_runs = {"a": [_make_run({"param_count": 42}) for _ in range(3)]}
    meta = {"a": rpt.ArmTrainingMeta(num_env_steps=1000, num_gradient_updates=250)}
    table = rpt.build_capacity_table(arm_runs, meta)
    assert table["a"].update_to_data_ratio == pytest.approx(0.25)


def test_capacity_table_raises_on_param_count_mismatch_across_seeds():
    arm_runs = {"a": [_make_run({"param_count": 1}), _make_run({"param_count": 2})]}
    with pytest.raises(ValueError, match="inconsistent param_count"):
        rpt.build_capacity_table(arm_runs)


# --------------------------------------------------------------------------- #
# full report generation, end to end
# --------------------------------------------------------------------------- #


def test_generate_report_writes_every_artifact(tmp_path):
    rng = np.random.default_rng(0)
    arm_runs = {
        "a": [_make_run({"success_rate": 0.5 + rng.normal(0, 0.02), "falls_per_km": 60.0}) for _ in range(5)],
        "b": [_make_run({"success_rate": 0.8 + rng.normal(0, 0.02), "falls_per_km": 20.0}) for _ in range(5)],
    }
    paths = rpt.generate_report(
        "in_distribution", arm_runs, tmp_path, reps=300, profile_reps=200, random_state=0
    )
    assert paths.metric_table_md.exists() and paths.metric_table_md.stat().st_size > 0
    assert paths.metric_table_json.exists()
    assert paths.capacity_table_md.exists()
    assert paths.capacity_table_json.exists()
    for png in paths.performance_profile_pngs.values():
        assert png.exists() and png.stat().st_size > 1000  # a real rendered figure, not an empty file
    assert "success_rate" in paths.metric_table_md.read_text()
    assert "a" in paths.metric_table_md.read_text() and "b" in paths.metric_table_md.read_text()
