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
from go2_paradigms.core.interfaces import assert_deployable  # noqa: E402
from go2_paradigms.core.types import ObsBatch, Transition  # noqa: E402
from go2_paradigms.env.go2_obstacle_env_cfg import Go2ObstacleEnvCfg_PLAY  # noqa: E402


def main() -> None:
    cfg = Go2ObstacleEnvCfg_PLAY()
    cfg.scene.num_envs = 8
    cfg.sim.device = "cpu"
    raw_env = ManagerBasedRLEnv(cfg=cfg)
    env = RslRlVecEnvWrapper(raw_env, clip_actions=None)
    obs_td = env.get_observations()
    print("[smoke-ppo] env ready. obs dims:", {k: tuple(v.shape) for k, v in obs_td.items()}, flush=True)

    # A1: PPO, blind actor input -- exteroception ablation arm.
    agent = PPOAgent(
        arm_id="A1",
        obs_group="policy_blind",
        critic_group="critic",
        env=env,
        num_steps_per_env=4,
        device="cpu",
    )
    print("[smoke-ppo] PPOAgent constructed OK. param_count =", agent.param_count, flush=True)
    assert_deployable(agent)
    print("[smoke-ppo] assert_deployable OK. deployed_input_terms =", sorted(agent.deployed_input_terms), flush=True)

    obs_batch = ObsBatch(dict(obs_td))
    det_action = agent.act(obs_batch, deterministic=True)
    print("[smoke-ppo] deterministic act() OK, action shape:", tuple(det_action.applied().shape), flush=True)

    stoch_action = agent.act(obs_batch, deterministic=False)
    print("[smoke-ppo] stochastic act() OK, action shape:", tuple(stoch_action.applied().shape), flush=True)

    # Drive a tiny real rollout: 4 env steps feeding observe_transition, then update().
    for _ in range(4):
        action_batch = agent.act(obs_batch, deterministic=False)
        next_obs_td, reward, dones, extras = env.step(action_batch.applied())
        next_obs_batch = ObsBatch(dict(next_obs_td))
        transition = Transition(
            obs=obs_batch,
            action=action_batch,
            reward=reward,
            next_obs=next_obs_batch,
            done=dones,
            timed_out=extras.get("time_outs", torch.zeros_like(dones)),
            extras=extras,
        )
        agent.observe_transition(transition)
        obs_batch = next_obs_batch

    logs = agent.update()
    print("[smoke-ppo] update() OK, logs:", logs, flush=True)

    export_path = "/tmp/go2_paradigms_smoke/a1_policy.onnx"
    agent.export_onnx(export_path)
    import os
    print("[smoke-ppo] export_onnx OK, file exists:", os.path.isfile(export_path), flush=True)

    env.close()
    print("[smoke-ppo] ALL CHECKS COMPLETED", flush=True)


if __name__ == "__main__":
    main()
    simulation_app.close()
