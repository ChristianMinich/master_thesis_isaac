"""Tests for scripts/aggregate_phase4.py -- the glue that turns real run_matrix.py /
evaluate_matrix.py on-disk output into analysis.report's inputs (PLAN.md Phase 4.1).

Pure Python, no isaaclab -- run with `.venv-analysis/bin/python3` (same interpreter
analysis/aggregate.py and report.py themselves require).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

pytest.importorskip("rliable")
pytest.importorskip("matplotlib")

from aggregate_phase4 import load_metadata, load_sample_efficiency_log, main  # noqa: E402


def _write_run(matrix_root: Path, arm: str, seed: int, algo: str, num_envs: int, rows: list[dict]) -> None:
    run_dir = matrix_root / f"{arm.lower()}_seed{seed}"
    run_dir.mkdir(parents=True)
    (run_dir / "metadata.json").write_text(
        json.dumps({"arm_id": arm, "algo": algo, "num_envs": num_envs, "num_iterations": len(rows), "num_gradient_updates": len(rows)})
    )
    with (run_dir / "progress.jsonl").open("w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")


def test_load_metadata_agrees_across_seeds(tmp_path: Path) -> None:
    for seed in (0, 1):
        _write_run(tmp_path, "A0", seed, "ppo", 1024, [{"iteration": 0, "mean_reward_per_step": 0.0, "iter_time_s": 1.0}])
    meta = load_metadata(tmp_path, "A0", [0, 1])
    assert meta["algo"] == "ppo"
    assert meta["num_envs"] == 1024


def test_load_metadata_raises_on_seed_disagreement(tmp_path: Path) -> None:
    _write_run(tmp_path, "A0", 0, "ppo", 1024, [{"iteration": 0, "mean_reward_per_step": 0.0, "iter_time_s": 1.0}])
    _write_run(tmp_path, "A0", 1, "ppo", 2048, [{"iteration": 0, "mean_reward_per_step": 0.0, "iter_time_s": 1.0}])
    with pytest.raises(ValueError, match="disagrees"):
        load_metadata(tmp_path, "A0", [0, 1])


def test_load_sample_efficiency_log_new_schema_uses_cumulative_fields_directly(tmp_path: Path) -> None:
    """scripts/train.py now writes *_cumulative fields directly -- the loader should
    just read them, not re-derive."""
    rows = [
        {"iteration": 0, "env_steps_cumulative": 100, "wall_clock_s_cumulative": 3600.0, "mean_reward_per_step": 0.1},
        {"iteration": 1, "env_steps_cumulative": 200, "wall_clock_s_cumulative": 7200.0, "mean_reward_per_step": 0.2},
    ]
    _write_run(tmp_path, "C0", 0, "dreamer", 1024, rows)
    log = load_sample_efficiency_log(tmp_path / "c0_seed0" / "progress.jsonl", 1024, "dreamer")
    assert list(log.env_steps) == [100, 200]
    assert list(log.wall_clock_hours) == [1.0, 2.0]  # 3600s/7200s -> 1h/2h exactly
    assert list(log.score) == [0.1, 0.2]


def test_load_sample_efficiency_log_old_ppo_schema_reconstructs_exactly(tmp_path: Path) -> None:
    """Old-schema (pre-cumulative-fields) ppo/dreamer progress.jsonl -- reconstructed
    via (iteration+1)*num_envs*24 and a running cumsum of iter_time_s. This is the
    real A0-seed0 case (launched before the *_cumulative fields were added)."""
    rows = [
        {"iteration": 0, "mean_reward_per_step": -0.05, "iter_time_s": 1.2},
        {"iteration": 1, "mean_reward_per_step": -0.03, "iter_time_s": 1.3},
    ]
    _write_run(tmp_path, "A0", 0, "ppo", 1024, rows)
    log = load_sample_efficiency_log(tmp_path / "a0_seed0" / "progress.jsonl", 1024, "ppo")
    assert list(log.env_steps) == [1024 * 24, 2 * 1024 * 24]
    assert log.wall_clock_hours[0] == pytest.approx(1.2 / 3600.0)
    assert log.wall_clock_hours[1] == pytest.approx((1.2 + 1.3) / 3600.0)  # cumulative, not per-row


def test_load_sample_efficiency_log_rejects_empty_file(tmp_path: Path) -> None:
    run_dir = tmp_path / "a0_seed0"
    run_dir.mkdir(parents=True)
    (run_dir / "progress.jsonl").write_text("")
    with pytest.raises(ValueError, match="empty"):
        load_sample_efficiency_log(run_dir / "progress.jsonl", 1024, "ppo")


def test_full_pipeline_end_to_end_produces_real_artifacts(tmp_path: Path) -> None:
    """Builds a real (if tiny) run-matrix-shaped tree -- metadata.json + progress.jsonl
    + eval JSON per seed, for two arms -- and runs main() against it, same as a real
    Phase 4.1 invocation would, verifying every artifact generate_report promises
    actually lands on disk and is non-trivial (matches this repo's own
    'verify by running, not by reading the code' discipline)."""
    matrix_root = tmp_path / "matrix"
    eval_root = tmp_path / "eval"
    out_dir = tmp_path / "report"
    eval_root.mkdir()

    base_metrics = {
        "success_rate": 0.5, "mean_terrain_level": 0.7, "distance_before_failure": 5.0,
        "lin_vel_mae": [0.5, 0.5], "ang_vel_mae": [0.6, 0.6], "foot_collisions_per_m": 100.0,
        "body_collisions_per_s": 50.0, "stumbles_per_s": 0.02, "falls_per_km": 70.0,
        "mean_torque": 5.0, "torque_saturation_frac": 0.01, "cost_of_transport": 700.0,
        "action_rate_rms": 0.13, "joint_acc_rms": 65.0, "inference_latency_ms_mean": 0.2,
        "inference_latency_ms_p99": 0.4, "param_count": 500000, "env_steps_to_80pct": float("nan"),
        "wall_clock_hours": float("nan"), "gpu_hours": float("nan"),
    }

    for arm, algo, bump in [("A0", "ppo", 0.0), ("C0", "dreamer", -0.1)]:
        for seed in range(3):
            rows = [{"iteration": it, "mean_reward_per_step": -0.05 + it * 0.01, "iter_time_s": 1.0} for it in range(5)]
            _write_run(matrix_root, arm, seed, algo, 1024, rows)
            m = dict(base_metrics)
            m["success_rate"] = max(0.0, min(1.0, m["success_rate"] + bump + seed * 0.01))
            (eval_root / f"{arm.lower()}_in_distribution_seed{seed}.json").write_text(json.dumps(m))

    rc = main(
        [
            "--matrix-root", str(matrix_root),
            "--eval-root", str(eval_root),
            "--out-dir", str(out_dir),
            "--arms", "A0,C0",
            "--min-seeds", "3",
        ]
    )
    assert rc == 0

    metric_table_md = (out_dir / "metric_table.md").read_text()
    assert "A0" in metric_table_md and "C0" in metric_table_md
    capacity_table_md = (out_dir / "capacity_table.md").read_text()
    assert "500000" in capacity_table_md  # param_count made it through, not silently dropped

    for name in (
        "performance_profile_success_rate.png",
        "sample_efficiency_env_steps.png",
        "sample_efficiency_wall_clock_hours.png",
        "sample_efficiency_gpu_hours.png",
    ):
        png_path = out_dir / name
        assert png_path.exists()
        assert png_path.stat().st_size > 1000  # a real rendered figure, not a blank/corrupt file
