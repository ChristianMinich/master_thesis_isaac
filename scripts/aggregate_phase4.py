"""Glue script: turn `scripts/run_matrix.py` + `scripts/evaluate_matrix.py`'s real
on-disk outputs into the inputs `analysis.report.generate_report` needs (PLAN.md Phase
4.1, closing the gap Package D's Phase 4.2/4.3 entry explicitly flagged as still open:
"wiring real SampleEfficiencyLog from progress.jsonl... and real ArmTrainingMeta").

Pure Python, no isaaclab/torch/GPU -- run with `.venv-analysis/bin/python3` (same
interpreter `analysis/aggregate.py`/`report.py` themselves require, per their own
docstrings' rliable/arch version pins).

Three real on-disk sources, one per arm (seed 0 stands in for the whole arm's
metadata, since num_envs/num_iterations/num_gradient_updates are constant across
seeds of the same arm by construction -- a mismatch would itself be a real bug worth
surfacing, so this asserts rather than silently picking one):
  1. `<matrix_root>/<arm>_seed<N>/metadata.json`  -> `ArmTrainingMeta`
  2. `<matrix_root>/<arm>_seed<N>/progress.jsonl`  -> `SampleEfficiencyLog` (score =
     mean_reward_per_step, the one field name shared by every training loop in this
     repo's `scripts/train.py`)
  3. `<eval_root>/<arm>_in_distribution_seed<N>.json` (written by evaluate_matrix.py)
     -> `arm_runs` for `build_metric_table`/`build_performance_profiles`

Run with:
    .venv-analysis/bin/python3 scripts/aggregate_phase4.py \\
        --matrix-root /tmp/go2_paradigms_phase4_matrix \\
        --eval-root /tmp/go2_paradigms_phase4_eval \\
        --out-dir /tmp/go2_paradigms_phase4_report \\
        --arms A0,A1,B0,C0
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

import numpy as np  # noqa: E402

from go2_paradigms.analysis import report  # noqa: E402

PPO_NUM_STEPS_PER_ENV = 24  # matches scripts/train.py's PPO_NUM_STEPS_PER_ENV


def load_metadata(matrix_root: Path, arm: str, seeds: list[int]) -> dict:
    """Load `metadata.json` for every seed of `arm` and assert they agree on the
    fields that feed `ArmTrainingMeta` -- a mismatch means seeds were launched with
    different configs by mistake, which build_capacity_table would otherwise average
    away silently."""
    metas = []
    for seed in seeds:
        path = matrix_root / f"{arm.lower()}_seed{seed}" / "metadata.json"
        metas.append(json.loads(path.read_text()))
    for key in ("algo", "num_envs", "num_gradient_updates"):
        values = {m[key] for m in metas if key in m}
        if len(values) > 1:
            raise ValueError(f"arm {arm!r}: metadata.json disagrees on {key!r} across seeds: {values}")
    return metas[0]


def load_sample_efficiency_log(progress_path: Path, num_envs: int, algo: str) -> "report.SampleEfficiencyLog":
    """Reconstruct one seed's (env_steps, wall_clock_hours, gpu_hours, score) curve
    from a real `progress.jsonl`. Prefers the `*_cumulative` fields `scripts/train.py`
    now writes directly; falls back to reconstructing them exactly (ppo/dreamer, via a
    running cumsum of `iter_time_s`) or approximately (fasttd3's sparse per-`log_every`
    snapshots, no cumulative fields) for any older run that predates that addition --
    this repo's own Phase 4.1 matrix has exactly one such run (A0 seed 0, launched
    before this script's train.py edit landed)."""
    rows = [json.loads(line) for line in progress_path.read_text().splitlines() if line.strip()]
    if not rows:
        raise ValueError(f"{progress_path} is empty")

    env_steps, wall_clock_hours, gpu_hours, score = [], [], [], []
    cumulative_wall_s = 0.0
    for row in rows:
        if "env_steps_cumulative" in row:
            es = row["env_steps_cumulative"]
        elif "iteration" in row:
            es = (row["iteration"] + 1) * num_envs * PPO_NUM_STEPS_PER_ENV
        else:
            es = (row["env_step"] + 1) * num_envs

        if "wall_clock_s_cumulative" in row:
            wc_s = row["wall_clock_s_cumulative"]
        elif "iter_time_s" in row:
            cumulative_wall_s += row["iter_time_s"]
            wc_s = cumulative_wall_s
        else:
            # fasttd3 fallback: only this row's own step_time_s is known (sparse
            # log_every snapshots) -- approximate cumulative wall-clock as
            # env_step_index * that snapshot's per-step cost. Flagged as approximate,
            # not exact, in the module docstring above.
            wc_s = row["env_step"] * row.get("step_time_s", 0.0)

        env_steps.append(es)
        wall_clock_hours.append(wc_s / 3600.0)
        gpu_hours.append(wc_s / 3600.0)  # single GPU, no parallelism, identical to wall-clock
        score.append(row["mean_reward_per_step"])

    return report.SampleEfficiencyLog(
        env_steps=np.asarray(env_steps, dtype=float),
        wall_clock_hours=np.asarray(wall_clock_hours, dtype=float),
        gpu_hours=np.asarray(gpu_hours, dtype=float),
        score=np.asarray(score, dtype=float),
    )


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--matrix-root", type=Path, required=True)
    parser.add_argument("--eval-root", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--arms", required=True, help='Comma-separated arm ids, e.g. "A0,A1,B0,C0".')
    parser.add_argument("--suite", default="in_distribution")
    parser.add_argument("--min-seeds", type=int, default=2, help="Passed through to generate_report -- lower for a smoke test against fewer real seeds.")
    args = parser.parse_args(argv)

    arms = [a.strip() for a in args.arms.split(",")]
    arm_runs: dict[str, list[dict]] = {}
    training_metadata: dict[str, report.ArmTrainingMeta] = {}
    sample_efficiency_logs: dict[str, list[report.SampleEfficiencyLog]] = {}

    for arm in arms:
        eval_paths = report.discover_arm_seed_files(args.eval_root, arm.lower(), args.suite)
        if not eval_paths:
            print(f"[aggregate-phase4] WARNING: no eval files found for arm {arm} under {args.eval_root} -- skipping", file=sys.stderr)
            continue
        arm_runs[arm] = report.load_arm_seed_files(eval_paths)
        seeds = sorted(int(p.stem.rsplit("seed", 1)[1]) for p in eval_paths)

        meta = load_metadata(args.matrix_root, arm, seeds)
        training_metadata[arm] = report.ArmTrainingMeta(
            num_env_steps=meta.get("num_env_steps", meta.get("num_iterations", 0) * meta["num_envs"] * PPO_NUM_STEPS_PER_ENV),
            num_gradient_updates=meta["num_gradient_updates"],
        )

        logs = []
        for seed in seeds:
            progress_path = args.matrix_root / f"{arm.lower()}_seed{seed}" / "progress.jsonl"
            logs.append(load_sample_efficiency_log(progress_path, meta["num_envs"], meta["algo"]))
        sample_efficiency_logs[arm] = logs

        print(f"[aggregate-phase4] arm={arm}: {len(arm_runs[arm])} eval seeds, {len(logs)} progress logs", flush=True)

    if not arm_runs:
        print("[aggregate-phase4] ERROR: no arms had any eval data -- nothing to report", file=sys.stderr)
        return 1

    paths = report.generate_report(
        args.suite,
        arm_runs,
        args.out_dir,
        training_metadata=training_metadata,
        sample_efficiency_logs=sample_efficiency_logs,
        min_seeds=args.min_seeds,
    )
    print(f"[aggregate-phase4] wrote report to {args.out_dir}", flush=True)
    print(f"[aggregate-phase4]   metric table: {paths.metric_table_md}", flush=True)
    print(f"[aggregate-phase4]   capacity table: {paths.capacity_table_md}", flush=True)
    print(f"[aggregate-phase4]   performance profiles: {list(paths.performance_profile_pngs.values())}", flush=True)
    print(f"[aggregate-phase4]   sample-efficiency curves: {list(paths.sample_efficiency_pngs.values())}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
