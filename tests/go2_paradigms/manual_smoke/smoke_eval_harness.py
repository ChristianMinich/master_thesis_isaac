from __future__ import annotations

import sys
sys.path.insert(0, "/home/deepspace/Dokumente/dettler/master_thesis_isaac/src")

from isaaclab.app import AppLauncher

app_launcher = AppLauncher(headless=True, experience="/home/deepspace/Dokumente/dettler/IsaacLab/apps/isaaclab.python.headless.kit")
simulation_app = app_launcher.app

import torch  # noqa: E402
from isaaclab.envs import ManagerBasedRLEnv  # noqa: E402
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper  # noqa: E402

from go2_paradigms.env.go2_obstacle_env_cfg import Go2ObstacleEnvCfg_PLAY  # noqa: E402
from go2_paradigms.eval.harness import run_eval  # noqa: E402
from go2_paradigms.eval.schema import METRIC_SCHEMA  # noqa: E402


class ZeroAgent:
    """Minimal structural Agent -- just enough to exercise the harness without needing
    a real PPOAgent/rsl_rl construction for this quick pipeline check."""

    def __init__(self, num_actions: int, num_envs: int, device) -> None:
        self._zeros = torch.zeros(num_envs, num_actions, device=device)
        self.param_count = 0

    def act(self, obs, *, deterministic: bool):
        from go2_paradigms.core.types import ActionBatch
        return ActionBatch(raw=self._zeros, processed=self._zeros)


def main() -> None:
    cfg = Go2ObstacleEnvCfg_PLAY()
    cfg.scene.num_envs = 64
    cfg.sim.device = "cuda:0"
    cfg.seed = 7
    raw_env = ManagerBasedRLEnv(cfg=cfg)
    env = RslRlVecEnvWrapper(raw_env, clip_actions=None)

    agent = ZeroAgent(env.num_actions, cfg.scene.num_envs, env.unwrapped.device)
    metrics = run_eval(agent, env, raw_env, obs_group="policy_scan", num_steps=200)

    print("[smoke-harness] metrics:", flush=True)
    for k in METRIC_SCHEMA:
        print(f"    {k:30s} = {metrics[k]}", flush=True)
    print("[smoke-harness] ALL KEYS PRESENT AND VALIDATED", flush=True)
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
