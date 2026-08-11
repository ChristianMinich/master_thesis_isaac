"""generate_dataset_batch.py: run multiple generate_dataset.py jobs -- one per
(target, controller) combination, each a separate Isaac Sim/Kit subprocess --
to build one larger, more varied YOLO dataset than a single run, and, with
--parallel > 1, run several of those Kit processes concurrently on the same
GPU to cut wall-clock time versus running every combination back-to-back.

Each job writes its own shard under <out-dir>/_shards/<target>__<controller>__<index>/
via a full `generate_dataset.py` invocation; once every job finishes,
perception_dataset/merge_dataset.py combines all shards' images + labels
(remapping class ids across differing per-target class lists, since --target
and --controller are independent axes -- see generate_dataset.py) into one
dataset.yaml under <out-dir>.

Doesn't itself import isaacsim -- only orchestrates subprocesses and merges
plain files -- but is still meant to be run with the Isaac Sim python.sh so
the generate_dataset.py subprocesses it spawns inherit its Kit-configured
environment (LD_LIBRARY_PATH, PYTHONPATH, etc.), same as running
generate_dataset.py directly.

Usage:
    <isaacsim>/python.sh generate_dataset_batch.py \\
        --targets go2_room,go2_garage --controllers random_walk,orbit \\
        --frames-per-job 200 --parallel 2 --out-dir datasets/combined
    <isaacsim>/python.sh generate_dataset_batch.py --test   # quick smoke run
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from controllers.registry import CONTROLLER_NAMES
from perception_dataset.merge_dataset import merge_datasets
from perception_dataset.targets import TARGET_REGISTRY
from perception_dataset.video_export import concat_mp4s

STARTER_ROOT = Path(__file__).resolve().parent
GENERATE_DATASET_SCRIPT = STARTER_ROOT / "generate_dataset.py"
DEFAULT_DATASETS_ROOT = STARTER_ROOT / "datasets"


def _parse_csv_list(value: str | None, valid: list[str], flag_name: str) -> list[str]:
    if not value:
        return list(valid)
    names = [v.strip() for v in value.split(",") if v.strip()]
    unknown = sorted(set(names) - set(valid))
    if unknown:
        raise ValueError(f"{flag_name}: unknown value(s) {unknown}, available: {valid}")
    return names


def _run_job(
    job_name: str, target: str, controller: str, shard_dir: Path, seed: int, args: argparse.Namespace
) -> tuple[str, int, Path]:
    shard_dir.mkdir(parents=True, exist_ok=True)
    log_path = shard_dir.parent / f"{job_name}.log"
    cmd = [
        sys.executable, str(GENERATE_DATASET_SCRIPT),
        "--target", target,
        "--controller", controller,
        "--num-frames", str(args.frames_per_job),
        "--train-split", str(args.train_split),
        "--seed", str(seed),
        "--out-dir", str(shard_dir),
        "--settle-steps", str(args.settle_steps),
        "--debug-preview-count", str(args.debug_preview_count),
    ]
    if args.randomize_go2_pose:
        cmd += ["--randomize-go2-pose", "--go2-pose-every", str(args.go2_pose_every)]
    if args.video:
        cmd.append("--video")

    print(f">>> [batch] starting job {job_name!r} (log: {log_path})", flush=True)
    with open(log_path, "w") as log_file:
        result = subprocess.run(cmd, stdout=log_file, stderr=subprocess.STDOUT, cwd=str(STARTER_ROOT))
    status = "OK" if result.returncode == 0 else f"FAILED (exit {result.returncode}, see {log_path})"
    print(f">>> [batch] job {job_name!r} {status}", flush=True)
    return job_name, result.returncode, shard_dir


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run generate_dataset.py across target x controller combinations "
        "(optionally in parallel) and merge the results into one dataset."
    )
    parser.add_argument(
        "--targets", default=None, help=f"Comma-separated targets (default: all of {sorted(TARGET_REGISTRY)})"
    )
    parser.add_argument(
        "--controllers", default=None, help=f"Comma-separated controllers (default: all of {list(CONTROLLER_NAMES)})"
    )
    parser.add_argument("--frames-per-job", type=int, default=200, help="--num-frames passed to each job")
    parser.add_argument("--parallel", type=int, default=2, help="Max concurrent Isaac Sim subprocess instances")
    parser.add_argument(
        "--out-dir", default=None, help="Merged dataset output dir (default: isaac_unitree_starter/datasets/combined)"
    )
    parser.add_argument(
        "--seed-base", type=int, default=0, help="First job's seed; each subsequent job gets seed_base + job_index"
    )
    parser.add_argument("--train-split", type=float, default=0.85, help="--train-split passed to each job")
    parser.add_argument("--settle-steps", type=int, default=20, help="--settle-steps passed to each job")
    parser.add_argument("--debug-preview-count", type=int, default=5, help="--debug-preview-count passed to each job")
    parser.add_argument("--randomize-go2-pose", action="store_true", help="--randomize-go2-pose passed to each job")
    parser.add_argument("--go2-pose-every", type=int, default=10, help="--go2-pose-every passed to each job")
    parser.add_argument(
        "--video",
        action="store_true",
        help="Have each job render its own preview.mp4, then concatenate them into one combined preview",
    )
    parser.add_argument("--clean-shards", action="store_true", help="Delete per-job shard directories after a successful merge")
    parser.add_argument("--test", action="store_true", help="Quick validation pass: 1 target x 1 controller x 5 frames")
    args = parser.parse_args()

    targets = _parse_csv_list(args.targets, sorted(TARGET_REGISTRY), "--targets")
    controllers = _parse_csv_list(args.controllers, sorted(CONTROLLER_NAMES), "--controllers")

    if args.test:
        targets = targets[:1]
        controllers = controllers[:1]
        args.frames_per_job = 5
        args.parallel = 1
        args.debug_preview_count = 0
        args.video = False

    out_dir = Path(args.out_dir).resolve() if args.out_dir else DEFAULT_DATASETS_ROOT / "combined"
    shards_root = out_dir / "_shards"
    shards_root.mkdir(parents=True, exist_ok=True)

    jobs = []
    for job_index, (target, controller) in enumerate((t, c) for t in targets for c in controllers):
        job_name = f"{target}__{controller}__{job_index}"
        jobs.append((job_name, target, controller, shards_root / job_name, args.seed_base + job_index))

    print(
        f">>> [batch] running {len(jobs)} job(s) across targets={targets} controllers={controllers} "
        f"(parallel={args.parallel}, frames-per-job={args.frames_per_job})",
        flush=True,
    )

    results = []
    with ThreadPoolExecutor(max_workers=max(1, args.parallel)) as pool:
        futures = [pool.submit(_run_job, *job, args) for job in jobs]
        for future in as_completed(futures):
            results.append(future.result())

    failed = [name for name, code, _ in results if code != 0]
    if failed:
        raise RuntimeError(
            f"generate_dataset_batch: {len(failed)}/{len(jobs)} job(s) failed: {failed} "
            f"-- see per-job logs under {shards_root}"
        )

    shard_dirs = [shard_dir for _, _, shard_dir in sorted(results, key=lambda r: r[0])]

    print(">>> [batch] merging shards into combined dataset", flush=True)
    summary = merge_datasets(shard_dirs, out_dir)
    print(f">>> [batch] merged dataset written to {out_dir}: {summary}", flush=True)

    if args.test:
        assert summary["num_frames"] > 0, "expected at least one merged frame"
        assert (out_dir / "dataset.yaml").is_file()

    if args.video:
        shard_videos = [d / "preview.mp4" for d in shard_dirs if (d / "preview.mp4").is_file()]
        concat_mp4s(shard_videos, out_dir / "preview.mp4")

    if args.clean_shards:
        shutil.rmtree(shards_root, ignore_errors=True)
        print(f">>> [batch] removed shard directories under {shards_root}", flush=True)

    print(f">>> [batch] DONE -- {out_dir}", flush=True)


if __name__ == "__main__":
    main()
