"""Phase 2.4: construct FastTD3Agent, run a real rollout through it, update(), save/load,
export_onnx -- against a live env, same discipline as smoke_ppo_agent.py.

Run with: <isaacsim>/python.sh tests/go2_paradigms/manual_smoke/smoke_fasttd3_agent.py
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT / "src"))

from isaaclab.app import AppLauncher

app_launcher = AppLauncher(headless=True, experience="/home/deepspace/Dokumente/dettler/IsaacLab/apps/isaaclab.python.headless.kit")
simulation_app = app_launcher.app

import torch  # noqa: E402
from isaaclab.envs import ManagerBasedRLEnv  # noqa: E402
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper  # noqa: E402

from go2_paradigms.agents.fasttd3_agent import FastTD3Agent  # noqa: E402
from go2_paradigms.core.interfaces import assert_deployable  # noqa: E402
from go2_paradigms.core.types import ObsBatch, Transition  # noqa: E402
from go2_paradigms.env.go2_obstacle_env_cfg import Go2ObstacleEnvCfg_PLAY  # noqa: E402


def main() -> None:
    cfg = Go2ObstacleEnvCfg_PLAY()
    cfg.scene.num_envs = 32
    cfg.sim.device = "cuda:0"
    raw_env = ManagerBasedRLEnv(cfg=cfg)
    env = RslRlVecEnvWrapper(raw_env, clip_actions=None)

    # buffer_size default (1024*50 transitions *per env*) is sized for a real training
    # run's num_envs (1024+) -- at this smoke test's 32 envs it would still allocate
    # the same per-env depth and blew up to ~12GB for two agents' buffers stacked on an
    # already-busy GPU (found by actually constructing a second agent, not by estimating
    # up front). A small buffer is plenty to prove the update() path works.
    agent = FastTD3Agent(
        arm_id="B0", obs_group="policy_scan", critic_group="critic", env=env, device="cuda:0",
        learning_starts=10, num_updates=2, batch_size=1024, buffer_size=2000,
    )
    print("[smoke-td3] FastTD3Agent constructed OK, param_count =", agent.param_count, flush=True)
    assert_deployable(agent)
    print("[smoke-td3] assert_deployable OK, deployed_input_terms =", sorted(agent.deployed_input_terms), flush=True)

    obs_batch = ObsBatch(dict(env.get_observations()))
    det_action = agent.act(obs_batch, deterministic=True)
    print("[smoke-td3] deterministic act() OK, action shape:", tuple(det_action.applied().shape), flush=True)
    stoch_action = agent.act(obs_batch, deterministic=False)
    print("[smoke-td3] stochastic act() OK, action shape:", tuple(stoch_action.applied().shape), flush=True)

    logs = {}
    for step in range(20):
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
        if logs:
            print(f"[smoke-td3] step {step}: update logs = {logs}", flush=True)

    assert logs, "expected at least one non-empty update() after learning_starts"
    print("[smoke-td3] update() produced real losses after learning_starts OK", flush=True)

    ckpt_path = "/tmp/go2_paradigms_smoke/b0_ckpt.pt"
    agent.save(ckpt_path)
    agent2 = FastTD3Agent(
        arm_id="B0", obs_group="policy_scan", critic_group="critic", env=env, device="cuda:0", buffer_size=2000
    )
    with torch.no_grad():
        for p in agent2.actor.parameters():
            p.add_(1.0)
    p_before = next(agent2.actor.parameters()).clone()
    agent2.load(ckpt_path)
    p_after = next(agent2.actor.parameters())
    print("[smoke-td3] save/load round-trip changed weights:", not torch.equal(p_before, p_after), flush=True)

    onnx_path = "/tmp/go2_paradigms_smoke/b0_policy.onnx"
    agent.export_onnx(onnx_path)
    import os
    print("[smoke-td3] export_onnx OK, file exists:", os.path.isfile(onnx_path), flush=True)

    env.close()
    print("[smoke-td3] ALL CHECKS COMPLETED", flush=True)


if __name__ == "__main__":
    main()
    simulation_app.close()
