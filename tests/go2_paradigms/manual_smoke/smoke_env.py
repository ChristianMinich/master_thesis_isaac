"""Headless smoke test: build the real go2_obstacle_v1 ManagerBasedRLEnv, reset it,
step it a few times, and confirm the observation groups have the exact dims SPEC.md
§5.3 promises. Not a pytest file -- run directly with isaacsim's python.sh.
"""

from __future__ import annotations

import sys

sys.path.insert(0, "/home/deepspace/Dokumente/dettler/master_thesis_isaac/src")

from isaaclab.app import AppLauncher

app_launcher = AppLauncher(headless=True, experience="/home/deepspace/Dokumente/dettler/IsaacLab/apps/isaaclab.python.headless.kit")
simulation_app = app_launcher.app

import torch  # noqa: E402
from isaaclab.envs import ManagerBasedRLEnv  # noqa: E402

from go2_paradigms.env.go2_obstacle_env_cfg import Go2ObstacleEnvCfg_PLAY  # noqa: E402

EXPECTED_DIMS = {
    "policy_blind": 495,
    "policy_scan": 682,
    "critic": 263,
    "wm_encoder": 232,
}


def main() -> None:
    cfg = Go2ObstacleEnvCfg_PLAY()
    cfg.scene.num_envs = 4
    cfg.sim.device = "cpu"
    print("[smoke] building ManagerBasedRLEnv ...", flush=True)
    env = ManagerBasedRLEnv(cfg=cfg)
    print("[smoke] env constructed OK", flush=True)

    obs, extras = env.reset()
    print("[smoke] reset OK, obs groups:", list(obs.keys()), flush=True)
    for group, expected in EXPECTED_DIMS.items():
        actual = obs[group].shape[-1]
        status = "OK" if actual == expected else "MISMATCH"
        print(f"[smoke] obs[{group!r}].shape[-1] = {actual} (expected {expected}) -> {status}", flush=True)

    for i in range(5):
        actions = torch.zeros(cfg.scene.num_envs, env.action_manager.total_action_dim, device=env.device)
        obs, rew, terminated, truncated, extras = env.step(actions)
        print(f"[smoke] step {i}: reward mean={rew.mean().item():.4f}", flush=True)

    print("[smoke] reward_config_hash:", cfg.reward_config_hash, flush=True)
    env.close()
    print("[smoke] ALL CHECKS COMPLETED", flush=True)


if __name__ == "__main__":
    main()
    simulation_app.close()
