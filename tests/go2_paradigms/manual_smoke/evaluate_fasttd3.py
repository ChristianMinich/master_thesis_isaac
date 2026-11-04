"""Deterministic eval of a FastTD3 checkpoint through the real eval/ harness (PLAN.md
Phase 2.6), mirroring evaluate_ppo.py for the PPO arms.

Run with:
    <isaacsim>/python.sh tests/go2_paradigms/manual_smoke/evaluate_fasttd3.py <checkpoint.pt> [num_envs] [num_steps]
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

from go2_paradigms.agents.fasttd3_agent import FastTD3Agent  # noqa: E402
from go2_paradigms.eval.harness import run_eval  # noqa: E402
from go2_paradigms.eval.suites import IN_DISTRIBUTION, build_env_cfg  # noqa: E402


def main(checkpoint: str, num_envs: int, num_steps: int) -> None:
    cfg = build_env_cfg(IN_DISTRIBUTION)
    cfg.scene.num_envs = num_envs
    cfg.sim.device = "cuda:0"
    raw_env = ManagerBasedRLEnv(cfg=cfg)
    env = RslRlVecEnvWrapper(raw_env, clip_actions=None)

    agent = FastTD3Agent(
        arm_id="B0", obs_group="policy_scan", critic_group="critic", env=env, device="cuda:0", buffer_size=100
    )
    agent.load(checkpoint)

    metrics = run_eval(agent, env, raw_env, obs_group="policy_scan", num_steps=num_steps)
    printable = {k: (v.tolist() if hasattr(v, "tolist") else v) for k, v in metrics.items()}
    print(json.dumps({"arm_id": "B0", "checkpoint": checkpoint, "metrics": printable}, indent=2))

    out_path = Path("/tmp/go2_paradigms_eval/b0_in_distribution.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(printable, indent=2))
    print(f"[eval] wrote {out_path}", flush=True)
    env.close()


if __name__ == "__main__":
    ckpt = sys.argv[1] if len(sys.argv) > 1 else "/tmp/go2_paradigms_train_b0/b0_final.pt"
    n_envs = int(sys.argv[2]) if len(sys.argv) > 2 else 256
    n_steps = int(sys.argv[3]) if len(sys.argv) > 3 else 1000
    main(ckpt, n_envs, n_steps)
    simulation_app.close()
