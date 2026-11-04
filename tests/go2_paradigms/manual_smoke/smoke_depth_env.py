from __future__ import annotations

import sys

sys.path.insert(0, "/home/deepspace/Dokumente/dettler/master_thesis_isaac/src")

from isaaclab.app import AppLauncher

app_launcher = AppLauncher(
    headless=True,
    enable_cameras=True,
    experience="/home/deepspace/Dokumente/dettler/IsaacLab/apps/isaaclab.python.headless.rendering.kit",
)
simulation_app = app_launcher.app

import torch  # noqa: E402
from isaaclab.envs import ManagerBasedRLEnv  # noqa: E402

from go2_paradigms.env.go2_obstacle_env_cfg import Go2ObstacleDepthEnvCfg  # noqa: E402


def main() -> None:
    cfg = Go2ObstacleDepthEnvCfg()
    cfg.scene.num_envs = 2
    cfg.sim.device = "cpu"
    print("[smoke-depth] building ManagerBasedRLEnv ...", flush=True)
    env = ManagerBasedRLEnv(cfg=cfg)
    print("[smoke-depth] env constructed OK", flush=True)

    obs, extras = env.reset()
    print("[smoke-depth] reset OK, obs groups:", list(obs.keys()), flush=True)
    print("[smoke-depth] policy_depth dims:", obs["policy_depth"].shape, flush=True)
    print("[smoke-depth] depth_image shape:", obs["depth_image"].shape, flush=True)

    actions = torch.zeros(cfg.scene.num_envs, env.action_manager.total_action_dim, device=env.device)
    obs, rew, terminated, truncated, extras = env.step(actions)
    print("[smoke-depth] step OK, reward finite:", bool(torch.isfinite(rew).all()), flush=True)

    env.close()
    print("[smoke-depth] ALL CHECKS COMPLETED", flush=True)


if __name__ == "__main__":
    main()
    simulation_app.close()
