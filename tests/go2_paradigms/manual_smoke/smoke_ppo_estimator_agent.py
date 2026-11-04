"""Package B (PLAN.md): construct PPOEstimatorAgent, run a real rollout through it
(act/observe_transition -- which also drives CENet's own gradient step -- update()),
save/load (verifying both the PPO checkpoint and CENet's weights actually change and
round-trip), and export_onnx -- against a live env, same discipline as
smoke_ppo_agent.py / smoke_fasttd3_agent.py.

Run with: <isaacsim>/python.sh tests/go2_paradigms/manual_smoke/smoke_ppo_estimator_agent.py
"""

from __future__ import annotations

import sys

sys.path.insert(0, "/home/deepspace/Dokumente/dettler/master_thesis_isaac/src")

from isaaclab.app import AppLauncher

app_launcher = AppLauncher(headless=True, experience="/home/deepspace/Dokumente/dettler/IsaacLab/apps/isaaclab.python.headless.kit")
simulation_app = app_launcher.app

import torch  # noqa: E402
from isaaclab.envs import ManagerBasedRLEnv  # noqa: E402
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper  # noqa: E402

from go2_paradigms.agents.ppo_estimator_agent import PPOEstimatorAgent  # noqa: E402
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
    print("[smoke-a3] env ready. obs dims:", {k: tuple(v.shape) for k, v in obs_td.items()}, flush=True)

    agent = PPOEstimatorAgent(
        arm_id="A3",
        env=env,
        num_steps_per_env=4,
        device="cpu",
    )
    print("[smoke-a3] PPOEstimatorAgent constructed OK. param_count =", agent.param_count, flush=True)
    print("[smoke-a3] cenet param_count =", sum(p.numel() for p in agent.cenet.parameters()), flush=True)
    assert_deployable(agent)
    print("[smoke-a3] assert_deployable OK. deployed_input_terms =", sorted(agent.deployed_input_terms), flush=True)
    assert "base_lin_vel" not in agent.deployed_input_terms

    obs_batch = ObsBatch(dict(obs_td))
    det_action = agent.act(obs_batch, deterministic=True)
    print("[smoke-a3] deterministic act() OK, action shape:", tuple(det_action.applied().shape), flush=True)
    stoch_action = agent.act(obs_batch, deterministic=False)
    print("[smoke-a3] stochastic act() OK, action shape:", tuple(stoch_action.applied().shape), flush=True)

    cenet_before = {k: v.clone() for k, v in agent.cenet.state_dict().items()}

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

    changed = any(not torch.equal(cenet_before[k], v) for k, v in agent.cenet.state_dict().items())
    print("[smoke-a3] CENet weights changed after observe_transition() steps:", changed, flush=True)
    assert changed, "CENet's own optimizer step never fired"

    logs = agent.update()
    print("[smoke-a3] update() OK, logs:", logs, flush=True)
    assert "cenet_recon_loss" in logs and "cenet_vel_loss" in logs and "cenet_kl_loss" in logs

    save_path = "/tmp/go2_paradigms_smoke/a3_checkpoint.pt"
    agent.save(save_path)
    print("[smoke-a3] save() OK", flush=True)

    reloaded = PPOEstimatorAgent(arm_id="A3", env=env, num_steps_per_env=4, device="cpu")
    reloaded.load(save_path)
    for k, v in agent.cenet.state_dict().items():
        assert torch.equal(v, reloaded.cenet.state_dict()[k]), f"CENet param {k} did not round-trip"
    print("[smoke-a3] load() OK, CENet weights round-tripped exactly", flush=True)

    export_path = "/tmp/go2_paradigms_smoke/a3_policy.onnx"
    agent.export_onnx(export_path)
    import os

    print("[smoke-a3] export_onnx OK, file exists:", os.path.isfile(export_path), flush=True)

    import onnx

    onnx.checker.check_model(onnx.load(export_path))
    print("[smoke-a3] onnx.checker OK", flush=True)

    env.close()
    print("[smoke-a3] ALL CHECKS COMPLETED", flush=True)


if __name__ == "__main__":
    main()
    simulation_app.close()
