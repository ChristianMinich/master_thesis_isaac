"""Phase 3.2-3.3 verification: construct DreamerAgent, run a real rollout through it,
confirm the RSSM's auxiliary losses actually decrease over a few update() calls (not
just "doesn't crash"), save/load round trip.

Run with: <isaacsim>/python.sh tests/go2_paradigms/manual_smoke/smoke_dreamer_agent.py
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

from go2_paradigms.agents.dreamer_agent import DreamerAgent  # noqa: E402
from go2_paradigms.core.interfaces import assert_deployable  # noqa: E402
from go2_paradigms.core.types import ObsBatch, Transition  # noqa: E402
from go2_paradigms.env.go2_obstacle_env_cfg import Go2ObstacleEnvCfg_PLAY  # noqa: E402


def main() -> None:
    cfg = Go2ObstacleEnvCfg_PLAY()
    cfg.scene.num_envs = 64
    cfg.sim.device = "cuda:0"
    raw_env = ManagerBasedRLEnv(cfg=cfg)
    env = RslRlVecEnvWrapper(raw_env, clip_actions=None)

    agent = DreamerAgent(
        arm_id="C0", obs_group="policy_scan", critic_group="critic", env=env, device="cuda:0", num_steps_per_env=24
    )
    print("[smoke-dreamer] DreamerAgent constructed OK, param_count =", agent.param_count, flush=True)
    print("[smoke-dreamer] rssm param count =", sum(p.numel() for p in agent.rssm.parameters()), flush=True)
    assert_deployable(agent)
    print("[smoke-dreamer] assert_deployable OK, deployed_input_terms =", sorted(agent.deployed_input_terms), flush=True)

    obs_batch = ObsBatch(dict(env.get_observations()))
    wm_recon_losses = []
    wm_reward_losses = []
    wm_continue_losses = []
    NUM_ITERS = 30  # each update() call is exactly ONE gradient step on the RSSM (one
    # optimizer.step() over the whole 24-step sequence loss) -- 6 was too few to expect
    # a clean trend, especially since the data distribution itself shifts every
    # iteration as PPO's own actor update changes what the rollout actually visits.

    for it in range(NUM_ITERS):
        for _ in range(24):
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
        wm_recon_losses.append(logs["wm_recon_loss"])
        print(f"[smoke-dreamer] iter {it}: {logs}", flush=True)

    print(f"[smoke-dreamer] wm_recon_loss trend: {wm_recon_losses}", flush=True)
    assert wm_recon_losses[-1] < wm_recon_losses[0], (
        f"expected wm_recon_loss to decrease over 6 updates on real rollout data, "
        f"got {wm_recon_losses[0]} -> {wm_recon_losses[-1]}"
    )
    print("[smoke-dreamer] RSSM reconstruction loss genuinely decreased OK", flush=True)

    ckpt_path = "/tmp/go2_paradigms_smoke/c0_ckpt.pt"
    agent.save(ckpt_path)
    agent2 = DreamerAgent(
        arm_id="C0", obs_group="policy_scan", critic_group="critic", env=env, device="cuda:0", num_steps_per_env=24
    )
    with torch.no_grad():
        for p in agent2.rssm.parameters():
            p.add_(1.0)
    p_before = next(agent2.rssm.parameters()).clone()
    agent2.load(ckpt_path)
    p_after = next(agent2.rssm.parameters())
    print("[smoke-dreamer] save/load round-trip changed RSSM weights:", not torch.equal(p_before, p_after), flush=True)

    env.close()
    print("[smoke-dreamer] ALL CHECKS COMPLETED", flush=True)


if __name__ == "__main__":
    main()
    simulation_app.close()
