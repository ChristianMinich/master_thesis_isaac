"""Launch (a subset of) SPEC.md §10's run matrix by shelling out to `scripts/train.py`
once per (arm, seed) (PLAN.md Phase 6.2).

This script does NOT import isaaclab/torch/rsl_rl itself -- it only builds argv lists
and runs them as subprocesses through Isaac Sim's bundled Python, so it works under
plain `python3` (no `PYTHONPATH=src <isaacsim>/python.sh` needed for this file itself;
each launched child process still goes through python.sh as usual).

Runs are launched **sequentially, never concurrently** -- PLAN.md's own parallel-work
table is explicit that "the real constraint isn't files, it's the one GPU" (a single
RTX 5090, already carrying an unrelated ~8.5GB baseline load); two lightweight
256-1024-env jobs at once is about the ceiling this project has actually tested,
nowhere near what running the whole matrix in parallel would need.

Only arms with a real, non-stub `Agent` implementation are launchable right now:

    A0 (PPO, scan)     A1 (PPO, blind)     A2 (PPO, depth)     B0 (FastTD3, scan)

Every other row in SPEC.md §10 is either eval-only by design (A0-real) or blocked on
work explicitly tracked elsewhere in PLAN.md (A3 needs `modules/cenet.py`, Phase 6.3;
A4 needs a symmetry-augmentation hook, Phase 6.4; C0/C1 need the RSSM aux-loss wiring,
Phase 3.2-3.4, currently in progress as PLAN.md's Package A; D0-D2 are Phase 5, VLA,
explicitly last and in a separate environment). Requesting one of those prints a clear
skip reason and moves on -- it does not crash the whole matrix run. Re-check
`src/go2_paradigms/agents/*.py` for `NotImplementedError` bodies before trusting this
list stays accurate; another agent/session may finish one of these arms later, in which
case this file's `RUN_MATRIX` / `IMPLEMENTED` should be updated to match (see PLAN.md's
Package A/B/C for who owns finishing which arm).

Examples:

    # Launch A0 and B0 at smoke scale (tiny budget), 1 seed, to sanity check wiring.
    python3 scripts/run_matrix.py --arms A0,B0 --smoke --seeds 0

    # Print the commands the full-budget 5-seed matrix would run, without running them.
    python3 scripts/run_matrix.py --arms A0,A1,A2,B0 --seeds 0,1,2,3,4 --dry-run

    # Actually launch the full go/no-go pair at full budget, 1 seed each.
    python3 scripts/run_matrix.py --arms A0,A1 --seeds 0
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
TRAIN_SCRIPT = REPO_ROOT / "scripts" / "train.py"
ISAACSIM_PYTHON = Path("/home/deepspace/Dokumente/dettler/isaacsim/python.sh")

# One entry per SPEC.md §10 run-matrix row this script knows how to talk about at all.
# `envs`/`budget` are the spec's full-scale values; `--smoke` overrides them at launch
# time rather than duplicating a second table here.
RUN_MATRIX: dict[str, dict] = {
    "A0": {"algo": "ppo", "obs_group": "policy_scan", "envs": 4096, "purpose": "reference baseline"},
    "A0-real": {"algo": None, "purpose": "cost of the privileged input", "blocked": "eval-only (realism wrapper, §5.8) -- not a training run, never launched via train.py"},
    "A1": {"algo": "ppo", "obs_group": "policy_blind", "envs": 4096, "purpose": "exteroception ablation"},
    "A2": {"algo": "ppo", "obs_group": "policy_depth", "envs": 512, "purpose": "perception realism"},
    "A3": {"algo": "ppo_estimator", "obs_group": "policy_blind", "envs": 1024, "purpose": "likely winner -- headline deployability-gap goal"},
    "A4": {"algo": "ppo", "obs_group": "policy_scan", "envs": 4096, "purpose": "data augmentation", "blocked": "symmetry-augmentation training hook not built yet (PLAN.md Phase 6.4) -- running plain PPOAgent here would silently mislabel a vanilla-PPO run as A4"},
    "B0": {"algo": "fasttd3", "obs_group": "policy_scan", "envs": 1024, "purpose": "off-policy control"},
    "C0": {"algo": "dreamer", "obs_group": "policy_scan", "envs": 1024, "purpose": "WM, sample-efficiency axis"},
    "C1": {"algo": None, "purpose": "WM, planning variant", "blocked": "no TD-MPC2 VecEnv adapter exists yet (SPEC.md §11)"},
    "D0": {"algo": None, "purpose": "Tier B", "blocked": "VLAAgent.act() is NotImplementedError -- needs a separate Isaac Lab 1.1.0 env + NaVILA-Bench (PLAN.md Phase 5.1), out of scope for this env entirely"},
    "D1": {"algo": None, "purpose": "Tier B", "blocked": "VLAAgent.act() is NotImplementedError -- needs vendored lerobot SmolVLA + a fixed demo set (PLAN.md Phase 5.2)"},
    "D2": {"algo": None, "purpose": "Tier B upper bound", "blocked": "eval-only oracle baseline by design (SPEC.md §5.1's docstring) -- deliberately never an Agent, never goes through assert_deployable, never launched via train.py"},
}

# Arms this script can actually dispatch to scripts/train.py right now.
IMPLEMENTED = frozenset(arm for arm, spec in RUN_MATRIX.items() if spec.get("algo") is not None and "blocked" not in spec)

# Iteration/step budgets at "smoke" scale -- enough to prove the wiring runs end to end
# without crashing, not enough to learn anything (see scripts/train.py's own smoke-test
# use in PLAN.md Phase 6.2's evidence for the numbers this was validated against).
_SMOKE_NUM_ENVS = 64
_SMOKE_PPO_ITERATIONS = 3
_SMOKE_FASTTD3_STEPS = 30


def build_command(arm: str, seed: int, args: argparse.Namespace) -> list[str]:
    spec = RUN_MATRIX[arm]
    out_dir = args.out_root / f"{arm.lower()}_seed{seed}"
    cmd = [
        str(ISAACSIM_PYTHON),
        str(TRAIN_SCRIPT),
        "--arm", arm,
        "--algo", spec["algo"],
        "--obs-group", spec["obs_group"],
        "--seed", str(seed),
        "--out-dir", str(out_dir),
    ]
    num_envs = _SMOKE_NUM_ENVS if args.smoke else (args.num_envs or spec["envs"])
    cmd += ["--num-envs", str(num_envs)]
    if spec["algo"] == "fasttd3":
        num_steps = _SMOKE_FASTTD3_STEPS if args.smoke else (args.num_env_steps or 12000)
        cmd += ["--num-env-steps", str(num_steps)]
        if args.smoke:
            cmd += ["--buffer-size-per-env", "200", "--log-every", "10"]
    else:
        num_iters = _SMOKE_PPO_ITERATIONS if args.smoke else (args.num_iterations or 500)
        cmd += ["--num-iterations", str(num_iters)]
    return cmd


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--arms", required=True, help='Comma-separated arm ids, e.g. "A0,A1,B0", or "all" for every known row.')
    parser.add_argument("--seeds", default="0", help='Comma-separated seeds, e.g. "0,1,2,3,4" (SPEC.md §9 default matrix).')
    parser.add_argument("--smoke", action="store_true", help=f"Override to a tiny budget ({_SMOKE_NUM_ENVS} envs, {_SMOKE_PPO_ITERATIONS} PPO iters / {_SMOKE_FASTTD3_STEPS} FastTD3 steps) to sanity-check wiring instead of actually training.")
    parser.add_argument("--num-envs", type=int, default=None, help="Override envs for every launched arm (default: each arm's SPEC.md §10 value, or --smoke's).")
    parser.add_argument("--num-iterations", type=int, default=None, help="[ppo arms] override iteration count.")
    parser.add_argument("--num-env-steps", type=int, default=None, help="[fasttd3 arms] override env-step count.")
    parser.add_argument("--out-root", type=Path, default=Path("/tmp/go2_paradigms_run_matrix"), help="Parent dir; each (arm, seed) gets its own subdir.")
    parser.add_argument("--dry-run", action="store_true", help="Print the commands that would run, without running them.")
    return parser.parse_args(argv)


def main(argv: list[str]) -> int:
    args = parse_args(argv)
    requested = list(RUN_MATRIX) if args.arms.strip().lower() == "all" else [a.strip() for a in args.arms.split(",") if a.strip()]
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]

    unknown = [a for a in requested if a not in RUN_MATRIX]
    if unknown:
        print(f"[run_matrix] ERROR: unknown arm id(s) {unknown}; known ids: {sorted(RUN_MATRIX)}", file=sys.stderr)
        return 2

    launched, skipped, failed = [], [], []
    for arm in requested:
        if arm not in IMPLEMENTED:
            reason = RUN_MATRIX[arm].get("blocked", "not implemented")
            print(f"[run_matrix] SKIP {arm}: {reason}")
            skipped.append(arm)
            continue
        for seed in seeds:
            cmd = build_command(arm, seed, args)
            env_str = "PYTHONPATH=src"
            print(f"[run_matrix] {'(dry-run) ' if args.dry_run else ''}{env_str} {' '.join(cmd)}", flush=True)
            if args.dry_run:
                launched.append((arm, seed))
                continue
            t0 = time.time()
            result = subprocess.run(cmd, cwd=REPO_ROOT, env={**_subprocess_env()})
            elapsed = time.time() - t0
            if result.returncode != 0:
                print(f"[run_matrix] FAILED {arm} seed={seed} (exit {result.returncode}, {elapsed:.1f}s)", file=sys.stderr)
                failed.append((arm, seed))
            else:
                print(f"[run_matrix] done {arm} seed={seed} ({elapsed:.1f}s)", flush=True)
                launched.append((arm, seed))

    print(
        f"[run_matrix] summary: launched={launched} skipped={skipped} failed={failed}",
        flush=True,
    )
    return 1 if failed else 0


def _subprocess_env() -> dict[str, str]:
    import os

    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT / "src")
    return env


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
