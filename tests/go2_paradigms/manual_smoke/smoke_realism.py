from __future__ import annotations

import sys

sys.path.insert(0, "/home/deepspace/Dokumente/dettler/master_thesis_isaac/src")

from isaaclab.app import AppLauncher

app_launcher = AppLauncher(headless=True, experience="/home/deepspace/Dokumente/dettler/IsaacLab/apps/isaaclab.python.headless.kit")
simulation_app = app_launcher.app

import torch  # noqa: E402
from isaaclab.envs import ManagerBasedRLEnv  # noqa: E402
from isaaclab.managers import ObservationTermCfg as ObsTerm  # noqa: E402
from isaaclab.managers import SceneEntityCfg  # noqa: E402

from go2_paradigms.env.go2_obstacle_env_cfg import Go2ObstacleEnvCfg_PLAY  # noqa: E402
from go2_paradigms.env.realism import RealisticHeightScan  # noqa: E402


def main() -> None:
    cfg = Go2ObstacleEnvCfg_PLAY()
    cfg.scene.num_envs = 4
    cfg.sim.device = "cpu"
    # Swap policy_scan's height_scan for the A0-real degraded version.
    cfg.observations.policy_scan.height_scan = ObsTerm(
        func=RealisticHeightScan, params={"sensor_cfg": SceneEntityCfg("height_scanner")}, clip=(-1.0, 1.0)
    )
    print("[smoke-real] building ManagerBasedRLEnv ...", flush=True)
    env = ManagerBasedRLEnv(cfg=cfg)
    obs, extras = env.reset()
    print("[smoke-real] reset OK, policy_scan dims:", obs["policy_scan"].shape, flush=True)

    actions = torch.zeros(cfg.scene.num_envs, env.action_manager.total_action_dim, device=env.device)
    for i in range(12):  # > UPDATE_DECIMATION (5) so the zero-order-hold path fires at least twice
        obs, rew, terminated, truncated, extras = env.step(actions)
        print(f"[smoke-real] step {i}: policy_scan finite={bool(torch.isfinite(obs['policy_scan']).all())} "
              f"reward finite={bool(torch.isfinite(rew).all())}", flush=True)

    env.close()
    print("[smoke-real] ALL CHECKS COMPLETED", flush=True)


if __name__ == "__main__":
    main()
    simulation_app.close()
