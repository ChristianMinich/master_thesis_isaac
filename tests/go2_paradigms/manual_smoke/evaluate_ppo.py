"""Deterministic eval of a PPO checkpoint through the real eval/ harness (PLAN.md
Phase 1.5 first step -- generalizes evaluate_a0.py's ad hoc metrics into the schema-
validated pipeline). Uses the `in_distribution` suite (fixed seed, terrain pinned to
the level the arm actually trained on).

Run with:
    <isaacsim>/python.sh tests/go2_paradigms/manual_smoke/evaluate_ppo.py <arm_id> <obs_group> <checkpoint.pt> [num_envs] [num_steps]
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT / "src"))

from isaaclab.app import AppLauncher

app_launcher = AppLauncher(
    headless=True,
    experience="/home/deepspace/Dokumente/dettler/IsaacLab/apps/isaaclab.python.headless.kit",
)
simulation_app = app_launcher.app

from isaaclab.envs import ManagerBasedRLEnv  # noqa: E402
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper  # noqa: E402

from go2_paradigms.agents.ppo_agent import PPOAgent  # noqa: E402
from go2_paradigms.eval.harness import run_eval  # noqa: E402
from go2_paradigms.eval.schema import METRIC_SCHEMA  # noqa: E402
from go2_paradigms.eval.suites import IN_DISTRIBUTION, build_env_cfg  # noqa: E402


def main(arm_id: str, obs_group: str, checkpoint: str, num_envs: int, num_steps: int) -> None:
    cfg = build_env_cfg(IN_DISTRIBUTION)
    cfg.scene.num_envs = num_envs
    cfg.sim.device = "cuda:0"
    raw_env = ManagerBasedRLEnv(cfg=cfg)
    env = RslRlVecEnvWrapper(raw_env, clip_actions=None)

    agent = PPOAgent(arm_id=arm_id, obs_group=obs_group, critic_group="critic", env=env, device="cuda:0")
    agent.load(checkpoint)

    metrics = run_eval(agent, env, raw_env, obs_group=obs_group, num_steps=num_steps)
    printable = {k: (v.tolist() if hasattr(v, "tolist") else v) for k, v in metrics.items()}
    print(json.dumps({"arm_id": arm_id, "obs_group": obs_group, "checkpoint": checkpoint, "metrics": printable}, indent=2))

    out_path = Path(f"/tmp/go2_paradigms_eval/{arm_id.lower()}_in_distribution.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(printable, indent=2))
    print(f"[eval] wrote {out_path}", flush=True)
    env.close()


if __name__ == "__main__":
    arm = sys.argv[1] if len(sys.argv) > 1 else "A0"
    group = sys.argv[2] if len(sys.argv) > 2 else "policy_scan"
    ckpt = sys.argv[3] if len(sys.argv) > 3 else "/tmp/go2_paradigms_train_a0/a0_final.pt"
    n_envs = int(sys.argv[4]) if len(sys.argv) > 4 else 256
    n_steps = int(sys.argv[5]) if len(sys.argv) > 5 else 1000
    main(arm, group, ckpt, n_envs, n_steps)
    simulation_app.close()
