"""Real (not smoke-length) FastTD3 training run of arm B0 (scan) on go2_obstacle_v1
(PLAN.md Phase 2.5).

Run with:
    <isaacsim>/python.sh tests/go2_paradigms/manual_smoke/train_fasttd3.py [num_env_steps] [num_envs] [buffer_size_per_env]

Unlike PPO's iteration-based loop (N steps collected, then one update), FastTD3 updates
every single env step once past `learning_starts` -- so progress here is logged every
N env-steps directly, not per-iteration. `buffer_size_per_env` defaults small (2000):
this project's obs dims (682 actor / 263 critic) are far larger than what FastTD3's own
defaults (buffer_size=1024*50) were tuned for on typical MuJoCo/HumanoidBench state
sizes (~50-100 dims) -- the stock default would allocate several hundred GB at this
project's observation size. Sized down deliberately, not a bug.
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

from go2_paradigms.agents.fasttd3_agent import FastTD3Agent  # noqa: E402
from go2_paradigms.core.types import ObsBatch, Transition  # noqa: E402
from go2_paradigms.env.go2_obstacle_env_cfg import Go2ObstacleEnvCfg  # noqa: E402

LOG_EVERY = 50


def main(num_env_steps: int, num_envs: int, buffer_size_per_env: int, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    progress_path = out_dir / "progress.jsonl"

    cfg = Go2ObstacleEnvCfg()
    cfg.scene.num_envs = num_envs
    cfg.sim.device = "cuda:0"
    cfg.seed = 42
    print(f"[train-td3] num_envs={num_envs} buffer_size_per_env={buffer_size_per_env}", flush=True)
    t0 = time.time()
    raw_env = ManagerBasedRLEnv(cfg=cfg)
    env = RslRlVecEnvWrapper(raw_env, clip_actions=None)
    print(f"[train-td3] env built in {time.time() - t0:.1f}s", flush=True)

    agent = FastTD3Agent(
        arm_id="B0",
        obs_group="policy_scan",
        critic_group="critic",
        env=env,
        device="cuda:0",
        buffer_size=buffer_size_per_env,
    )
    print(f"[train-td3] FastTD3Agent B0 built, param_count={agent.param_count}", flush=True)

    obs_batch = ObsBatch(dict(env.get_observations()))
    device = env.unwrapped.device
    steps_since_reset = torch.zeros(num_envs, device=device)

    with progress_path.open("w") as progress_file:
        reward_window: list[float] = []
        length_at_done: list[float] = []
        for step in range(num_env_steps):
            it_start = time.time()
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

            reward_window.append(reward.mean().item())
            steps_since_reset += 1
            dones_bool = dones.bool()
            if dones_bool.any():
                length_at_done.extend(steps_since_reset[dones_bool].tolist())
                steps_since_reset[dones_bool] = 0

            logs = agent.update()

            if step % LOG_EVERY == 0 or step == num_env_steps - 1:
                mean_terrain_level = raw_env.scene.terrain.terrain_levels.float().mean().item()
                mean_reward = sum(reward_window) / len(reward_window) if reward_window else float("nan")
                mean_ep_len = sum(length_at_done) / len(length_at_done) if length_at_done else float("nan")
                record = {
                    "env_step": step,
                    "mean_reward_per_step": mean_reward,
                    "episodes_finished": len(length_at_done),
                    "mean_episode_length_steps": mean_ep_len,
                    "mean_terrain_level": mean_terrain_level,
                    "qf_loss": logs.get("qf_loss"),
                    "actor_loss": logs.get("actor_loss"),
                    "step_time_s": time.time() - it_start,
                }
                progress_file.write(json.dumps(record) + "\n")
                progress_file.flush()
                print(
                    f"[train-td3] step={step:6d} mean_reward/step={mean_reward:+.4f} "
                    f"ep_finished={len(length_at_done):4d} mean_ep_len={mean_ep_len:6.1f} "
                    f"mean_terrain_level={mean_terrain_level:.3f} qf_loss={logs.get('qf_loss')} "
                    f"({record['step_time_s']:.3f}s/step)",
                    flush=True,
                )
                reward_window = []
                length_at_done = []

    ckpt_path = out_dir / "b0_final.pt"
    agent.save(ckpt_path)
    print(f"[train-td3] saved checkpoint to {ckpt_path}", flush=True)
    env.close()
    print("[train-td3] DONE", flush=True)


if __name__ == "__main__":
    n_steps = int(sys.argv[1]) if len(sys.argv) > 1 else 12000
    n_envs = int(sys.argv[2]) if len(sys.argv) > 2 else 256
    buf = int(sys.argv[3]) if len(sys.argv) > 3 else 2000
    out = Path(sys.argv[4]) if len(sys.argv) > 4 else Path("/tmp/go2_paradigms_train_b0")
    main(n_steps, n_envs, buf, out)
    simulation_app.close()
