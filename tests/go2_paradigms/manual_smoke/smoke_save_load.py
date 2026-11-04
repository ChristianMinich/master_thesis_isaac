from __future__ import annotations

import sys

sys.path.insert(0, "/home/deepspace/Dokumente/dettler/master_thesis_isaac/src")

from isaaclab.app import AppLauncher

app_launcher = AppLauncher(headless=True, experience="/home/deepspace/Dokumente/dettler/IsaacLab/apps/isaaclab.python.headless.kit")
simulation_app = app_launcher.app

import torch  # noqa: E402
from isaaclab.envs import ManagerBasedRLEnv  # noqa: E402
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper  # noqa: E402

from go2_paradigms.agents.ppo_agent import PPOAgent  # noqa: E402
from go2_paradigms.env.go2_obstacle_env_cfg import Go2ObstacleEnvCfg_PLAY  # noqa: E402


def main() -> None:
    cfg = Go2ObstacleEnvCfg_PLAY()
    cfg.scene.num_envs = 4
    cfg.sim.device = "cpu"
    env = RslRlVecEnvWrapper(ManagerBasedRLEnv(cfg=cfg), clip_actions=None)

    agent_a = PPOAgent(arm_id="A0", obs_group="policy_scan", critic_group="critic", env=env, device="cpu")
    agent_b = PPOAgent(arm_id="A0", obs_group="policy_scan", critic_group="critic", env=env, device="cpu")

    # Force agent_b's weights to actually differ before load (fresh-init parity turned
    # out to be coincidental/deterministic in this rsl_rl version, which would make a
    # naive "did load do anything" check pass vacuously).
    with torch.no_grad():
        for p in agent_b.alg.actor.parameters():
            p.add_(1.0)
    p_a = next(agent_a.alg.actor.parameters()).clone()
    p_b_before = next(agent_b.alg.actor.parameters()).clone()
    print("[smoke-save] perturbed agent_b differs from agent_a:", not torch.equal(p_a, p_b_before), flush=True)

    ckpt_path = "/tmp/go2_paradigms_smoke/a0_ckpt.pt"
    agent_a.save(ckpt_path)
    agent_b.load(ckpt_path)
    p_b_after = next(agent_b.alg.actor.parameters())
    print("[smoke-save] after load, agent_b matches agent_a:", torch.equal(p_a, p_b_after), flush=True)

    env.close()
    print("[smoke-save] ALL CHECKS COMPLETED", flush=True)


if __name__ == "__main__":
    main()
    simulation_app.close()
