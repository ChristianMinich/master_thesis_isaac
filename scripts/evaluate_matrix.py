"""Evaluate every checkpoint `scripts/run_matrix.py` produced through the real Phase 1
eval harness, generalizing `evaluate_ppo.py`/`evaluate_fasttd3.py`/`evaluate_dreamer.py`
(PLAN.md Phase 0.3/2.6/3.4) into one script that walks a whole run-matrix output tree.

Reads each `<out_root>/<arm>_seed<N>/metadata.json` to learn which agent class and
obs_group to reconstruct (never guessed from the directory name alone -- metadata.json
is the source of truth per SPEC.md §9), loads `<arm_lower>_final.pt`, runs it through
`eval.harness.run_eval` on the `in_distribution` suite (same `max_init_terrain_level=0`
pin as every prior single-seed comparison in this repo, so Phase 4.1's numbers land on
the same footing), and writes one eval JSON per (arm, seed) named
`<arm_lower>_in_distribution_seed<N>.json` -- the exact glob
`analysis.report.discover_arm_seed_files` already expects.

Run with:
    PYTHONPATH=src <isaacsim>/python.sh scripts/evaluate_matrix.py \\
        --matrix-root /tmp/go2_paradigms_phase4_matrix --out-dir /tmp/go2_paradigms_phase4_eval

This is a GPU-bound script (boots Isaac Sim once, reuses one env across all checkpoints
of the same obs_group to avoid rebuilding the sim per checkpoint) -- do not run it
concurrently with another training/eval job on this repo's one GPU (PLAN.md's own
constraint).
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from isaaclab.app import AppLauncher  # noqa: E402

app_launcher = AppLauncher(
    headless=True,
    experience="/home/deepspace/Dokumente/dettler/IsaacLab/apps/isaaclab.python.headless.kit",
)
simulation_app = app_launcher.app

from isaaclab.envs import ManagerBasedRLEnv  # noqa: E402
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper  # noqa: E402

from go2_paradigms.agents.dreamer_agent import DreamerAgent  # noqa: E402
from go2_paradigms.agents.fasttd3_agent import FastTD3Agent  # noqa: E402
from go2_paradigms.agents.ppo_agent import PPOAgent  # noqa: E402
from go2_paradigms.eval.harness import run_eval  # noqa: E402
from go2_paradigms.eval.suites import IN_DISTRIBUTION, build_env_cfg  # noqa: E402

_AGENT_CLASSES = {"ppo": PPOAgent, "fasttd3": FastTD3Agent, "dreamer": DreamerAgent}

_RUN_DIR_RE = re.compile(r"^(?P<arm>[a-z0-9]+)_seed(?P<seed>\d+)$")


def discover_runs(matrix_root: Path) -> list[tuple[str, int, Path]]:
    """Find every `<arm>_seed<N>/metadata.json` under `matrix_root`. Returns
    (arm_lower, seed, run_dir) tuples, sorted for deterministic eval order."""
    runs = []
    for child in sorted(matrix_root.iterdir()):
        if not child.is_dir():
            continue
        m = _RUN_DIR_RE.match(child.name)
        if not m or not (child / "metadata.json").exists():
            continue
        runs.append((m.group("arm"), int(m.group("seed")), child))
    return runs


def evaluate_one(run_dir: Path, num_envs: int, num_steps: int) -> dict[str, object]:
    metadata = json.loads((run_dir / "metadata.json").read_text())
    algo, obs_group, arm_id = metadata["algo"], metadata["obs_group"], metadata["arm_id"]
    ckpt_path = run_dir / f"{arm_id.lower()}_final.pt"
    if not ckpt_path.exists():
        raise FileNotFoundError(f"{ckpt_path} missing -- training for {run_dir.name} likely didn't finish")

    cfg = build_env_cfg(IN_DISTRIBUTION)
    cfg.scene.num_envs = num_envs
    cfg.sim.device = "cuda:0"
    raw_env = ManagerBasedRLEnv(cfg=cfg)
    env = RslRlVecEnvWrapper(raw_env, clip_actions=None)

    agent_cls = _AGENT_CLASSES[algo]
    agent = agent_cls(arm_id=arm_id, obs_group=obs_group, critic_group="critic", env=env, device="cuda:0")
    agent.load(ckpt_path)

    metrics = run_eval(agent, env, raw_env, obs_group=obs_group, num_steps=num_steps)
    env.close()
    return {k: (v.tolist() if hasattr(v, "tolist") else v) for k, v in metrics.items()}


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--matrix-root", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--num-envs", type=int, default=256)
    parser.add_argument("--num-steps", type=int, default=1000)
    parser.add_argument("--arms", default=None, help='Comma-separated arm ids to restrict to (lowercase, e.g. "a0,c0"); default: every discovered run.')
    args = parser.parse_args(argv)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    runs = discover_runs(args.matrix_root)
    if args.arms:
        wanted = {a.strip().lower() for a in args.arms.split(",")}
        runs = [r for r in runs if r[0] in wanted]

    print(f"[eval-matrix] found {len(runs)} runs under {args.matrix_root}", flush=True)
    failed = []
    for arm, seed, run_dir in runs:
        out_path = args.out_dir / f"{arm}_in_distribution_seed{seed}.json"
        if out_path.exists():
            print(f"[eval-matrix] SKIP {arm} seed={seed}: {out_path} already exists", flush=True)
            continue
        print(f"[eval-matrix] evaluating {arm} seed={seed} from {run_dir}", flush=True)
        try:
            metrics = evaluate_one(run_dir, args.num_envs, args.num_steps)
        except Exception as exc:  # noqa: BLE001 -- keep going, report all failures at the end
            print(f"[eval-matrix] FAILED {arm} seed={seed}: {exc}", file=sys.stderr, flush=True)
            failed.append((arm, seed, str(exc)))
            continue
        out_path.write_text(json.dumps(metrics, indent=2))
        print(f"[eval-matrix] wrote {out_path} (success_rate={metrics.get('success_rate'):.3f})", flush=True)

    print(f"[eval-matrix] DONE: {len(runs) - len(failed)} succeeded, {len(failed)} failed", flush=True)
    if failed:
        for arm, seed, err in failed:
            print(f"[eval-matrix]   FAILED {arm} seed={seed}: {err}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    rc = main(sys.argv[1:])
    simulation_app.close()
    raise SystemExit(rc)
