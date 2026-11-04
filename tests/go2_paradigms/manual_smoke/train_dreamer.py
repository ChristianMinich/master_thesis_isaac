"""Real (not smoke-length) C0 (world-model-auxiliary PPO) training run, matched to
A0's exact budget (PLAN.md Phase 0.1: num_envs=1024, 500 iterations, 24 steps/env,
obs_group=policy_scan, seed=42) for a fair Phase 3.4 sample-efficiency comparison.

Run with:
    <isaacsim>/python.sh tests/go2_paradigms/manual_smoke/train_dreamer.py [num_iterations] [num_envs] [out_dir]

Per SPEC.md §13: never collapse env-steps / wall-clock / GPU-hours into one number.
This script logs all three explicitly, per iteration and cumulatively, alongside the
same mean_reward_per_step / mean_episode_length / mean_terrain_level metrics
train_ppo.py logs for A0/A1, plus DreamerAgent's own wm_* auxiliary losses so the
world-model training signal itself is visible, not just PPO's.

GPU-hours here means wall-clock-hours on this single GPU (no multi-GPU parallelism
in this project) -- the standard RL-paper convention, not a separate power-draw
integral.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT / "src"))

from isaaclab.app import AppLauncher

app_launcher = AppLauncher(
    headless=True,
    experience="/home/deepspace/Dokumente/dettler/IsaacLab/apps/isaaclab.python.headless.kit",
)
simulation_app = app_launcher.app

import torch  # noqa: E402
from isaaclab.envs import ManagerBasedRLEnv  # noqa: E402
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper  # noqa: E402

from go2_paradigms.agents.dreamer_agent import DreamerAgent  # noqa: E402
from go2_paradigms.core.types import ObsBatch, Transition  # noqa: E402
from go2_paradigms.env.go2_obstacle_env_cfg import Go2ObstacleEnvCfg  # noqa: E402

NUM_STEPS_PER_ENV = 24
OBS_GROUP = "policy_scan"  # matches A0 -- C0 is a world-model-augmented variant of the
# same scan-based arm, not a separate observation regime (SPEC.md §10 run matrix).


def main(num_iterations: int, num_envs: int, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    progress_path = out_dir / "progress.jsonl"

    cfg = Go2ObstacleEnvCfg()
    cfg.scene.num_envs = num_envs
    cfg.sim.device = "cuda:0"
    cfg.seed = 42
    print(f"[train-c0] obs_group={OBS_GROUP} num_envs={num_envs} device={cfg.sim.device}", flush=True)
    t_build_start = time.time()
    raw_env = ManagerBasedRLEnv(cfg=cfg)
    env = RslRlVecEnvWrapper(raw_env, clip_actions=None)
    print(f"[train-c0] env built in {time.time() - t_build_start:.1f}s", flush=True)

    agent = DreamerAgent(
        arm_id="C0",
        obs_group=OBS_GROUP,
        critic_group="critic",
        env=env,
        num_steps_per_env=NUM_STEPS_PER_ENV,
        device="cuda:0",
    )
    print(
        f"[train-c0] DreamerAgent built, param_count={agent.param_count}, "
        f"rssm_param_count={sum(p.numel() for p in agent.rssm.parameters())}",
        flush=True,
    )

    obs_batch = ObsBatch(dict(env.get_observations()))
    device = env.unwrapped.device
    steps_since_reset = torch.zeros(num_envs, device=device)

    total_env_steps = 0
    t_train_start = time.time()

    with progress_path.open("w") as progress_file:
        for it in range(num_iterations):
            it_start = time.time()
            reward_sum = torch.zeros((), device=device)
            length_at_done: list[float] = []

            for _ in range(NUM_STEPS_PER_ENV):
                action_batch = agent.act(obs_batch, deterministic=False)
                next_obs_td, reward, dones, extras = env.step(action_batch.applied())
                next_obs_batch = ObsBatch(dict(next_obs_td))
                timed_out = extras.get("time_outs", torch.zeros_like(dones))
                transition = Transition(
                    obs=obs_batch,
                    action=action_batch,
                    reward=reward,
                    next_obs=next_obs_batch,
                    done=dones,
                    timed_out=timed_out,
                    extras=extras,
                )
                agent.observe_transition(transition)
                obs_batch = next_obs_batch

                steps_since_reset += 1
                dones_bool = dones.bool()
                if dones_bool.any():
                    length_at_done.extend(steps_since_reset[dones_bool].tolist())
                    steps_since_reset[dones_bool] = 0

                reward_sum += reward.sum()
                total_env_steps += num_envs

            logs = agent.update()

            wall_clock_s = time.time() - t_train_start
            mean_reward = (reward_sum / (num_envs * NUM_STEPS_PER_ENV)).item()
            mean_ep_len_steps = sum(length_at_done) / len(length_at_done) if length_at_done else float("nan")
            mean_terrain_level = raw_env.scene.terrain.terrain_levels.float().mean().item()

            record = {
                "iteration": it,
                "env_steps_cumulative": total_env_steps,
                "wall_clock_s_cumulative": wall_clock_s,
                "gpu_hours_cumulative": wall_clock_s / 3600.0,
                "mean_reward_per_step": mean_reward,
                "episodes_finished": len(length_at_done),
                "mean_episode_length_steps": mean_ep_len_steps,
                "mean_terrain_level": mean_terrain_level,
                "value_loss": logs.get("value_loss", logs.get("value", None)),
                "surrogate_loss": logs.get("surrogate_loss", logs.get("surrogate", None)),
                "wm_recon_loss": logs.get("wm_recon_loss"),
                "wm_reward_loss": logs.get("wm_reward_loss"),
                "wm_continue_loss": logs.get("wm_continue_loss"),
                "wm_kl_loss": logs.get("wm_kl_loss"),
                "iter_time_s": time.time() - it_start,
            }
            progress_file.write(json.dumps(record) + "\n")
            progress_file.flush()
            if it % 5 == 0 or it == num_iterations - 1:
                print(
                    f"[train-c0] it={it:4d} env_steps={total_env_steps:9d} wall_clock={wall_clock_s:7.1f}s "
                    f"mean_reward/step={mean_reward:+.4f} ep_finished={len(length_at_done):4d} "
                    f"mean_ep_len={mean_ep_len_steps:6.1f} mean_terrain_level={mean_terrain_level:.3f} "
                    f"wm_recon={record['wm_recon_loss']:.4f} wm_reward={record['wm_reward_loss']:.4f} "
                    f"({record['iter_time_s']:.2f}s/it)",
                    flush=True,
                )

    ckpt_path = out_dir / "c0_final.pt"
    agent.save(ckpt_path)
    print(f"[train-c0] saved checkpoint to {ckpt_path}", flush=True)
    env.close()
    print("[train-c0] DONE", flush=True)


if __name__ == "__main__":
    n_iter = int(sys.argv[1]) if len(sys.argv) > 1 else 500
    n_envs = int(sys.argv[2]) if len(sys.argv) > 2 else 1024
    out = Path(sys.argv[3]) if len(sys.argv) > 3 else Path("/tmp/go2_paradigms_train_c0")
    main(n_iter, n_envs, out)
    simulation_app.close()
