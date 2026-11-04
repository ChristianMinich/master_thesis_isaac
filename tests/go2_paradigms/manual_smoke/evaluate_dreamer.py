"""Deterministic eval of a C0 (DreamerAgent) checkpoint through the real eval/ harness,
same pattern as evaluate_ppo.py/evaluate_fasttd3.py -- uses `in_distribution` (fixed
seed, max_init_terrain_level=0, matched to A0/A1/B0's own comparison point) so C0's
numbers land in the same table.

Run with:
    <isaacsim>/python.sh tests/go2_paradigms/manual_smoke/evaluate_dreamer.py [checkpoint.pt] [num_envs] [num_steps]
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

from go2_paradigms.agents.dreamer_agent import DreamerAgent  # noqa: E402
from go2_paradigms.eval.harness import run_eval  # noqa: E402
from go2_paradigms.eval.suites import IN_DISTRIBUTION, build_env_cfg  # noqa: E402

OBS_GROUP = "policy_scan"


def main(checkpoint: str, num_envs: int, num_steps: int) -> None:
    cfg = build_env_cfg(IN_DISTRIBUTION)
    cfg.scene.num_envs = num_envs
    cfg.sim.device = "cuda:0"
    raw_env = ManagerBasedRLEnv(cfg=cfg)
    env = RslRlVecEnvWrapper(raw_env, clip_actions=None)

    agent = DreamerAgent(arm_id="C0", obs_group=OBS_GROUP, critic_group="critic", env=env, device="cuda:0")
    agent.load(checkpoint)

    metrics = run_eval(agent, env, raw_env, obs_group=OBS_GROUP, num_steps=num_steps)
    printable = {k: (v.tolist() if hasattr(v, "tolist") else v) for k, v in metrics.items()}
    print(json.dumps({"arm_id": "C0", "obs_group": OBS_GROUP, "checkpoint": checkpoint, "metrics": printable}, indent=2))

    out_path = Path("/tmp/go2_paradigms_eval/c0_in_distribution.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(printable, indent=2))
    print(f"[eval] wrote {out_path}", flush=True)
    env.close()


if __name__ == "__main__":
    ckpt = sys.argv[1] if len(sys.argv) > 1 else "/tmp/go2_paradigms_train_c0/c0_final.pt"
    n_envs = int(sys.argv[2]) if len(sys.argv) > 2 else 256
    n_steps = int(sys.argv[3]) if len(sys.argv) > 3 else 1000
    main(ckpt, n_envs, n_steps)
    simulation_app.close()
