"""Deterministic inference + metrics evaluation for a saved A0 checkpoint.

NOT the spec's full eval/ harness (eval/schema.py's frozen METRIC_SCHEMA, eval/probes.py,
eval/suites.py -- §8 -- doesn't exist yet). This is a practical proxy built from what
does exist: PPOAgent.load() + deterministic act() + the env's own termination/reward
signals, run head-to-head against a fresh (untrained) agent as a baseline so the
numbers mean something.

Run with:
    <isaacsim>/python.sh tests/go2_paradigms/manual_smoke/evaluate_a0.py <checkpoint.pt> [num_envs] [num_steps]
"""

from __future__ import annotations

import json
import sys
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

from go2_paradigms.agents.ppo_agent import PPOAgent  # noqa: E402
from go2_paradigms.core.types import ObsBatch  # noqa: E402
from go2_paradigms.env.go2_obstacle_env_cfg import Go2ObstacleEnvCfg_PLAY  # noqa: E402


def _build_env(num_envs: int, seed: int, max_init_terrain_level: int | None = None):
    cfg = Go2ObstacleEnvCfg_PLAY()  # enable_corruption=False, no push events -- §8.2 convention
    cfg.scene.num_envs = num_envs
    cfg.sim.device = "cuda:0"
    cfg.seed = seed
    if max_init_terrain_level is not None:
        # A fresh env re-spreads envs across ALL 10 curriculum levels at construction
        # (TerrainImporterCfg.max_init_terrain_level), regardless of what level the
        # training run's population had actually converged to. Evaluating a checkpoint
        # against that default is comparing it on a terrain-difficulty distribution it
        # was never actually good at by the end of training -- exactly the train/eval
        # mismatch spec §8.2's fixed evaluation suites exist to prevent. Pin this to
        # match training's converged level when the point is "did training help."
        cfg.scene.terrain.max_init_terrain_level = max_init_terrain_level
    raw_env = ManagerBasedRLEnv(cfg=cfg)
    return raw_env, RslRlVecEnvWrapper(raw_env, clip_actions=None)


def evaluate(agent: PPOAgent, raw_env, env, num_steps: int) -> dict:
    num_envs = raw_env.num_envs
    device = env.unwrapped.device
    obs_batch = ObsBatch(dict(env.get_observations()))

    steps_since_reset = torch.zeros(num_envs, device=device)
    finished_lengths: list[float] = []
    fall_count = 0
    timeout_count = 0
    reward_sum = torch.zeros((), device=device)
    lin_vel_err_sum = torch.zeros((), device=device)
    terrain_level_samples: list[float] = []

    for _ in range(num_steps):
        action_batch = agent.act(obs_batch, deterministic=True)
        next_obs_td, reward, dones, extras = env.step(action_batch.applied())
        obs_batch = ObsBatch(dict(next_obs_td))

        reward_sum += reward.sum()
        robot = raw_env.scene["robot"]
        cmd = raw_env.command_manager.get_command("base_velocity")
        lin_vel_err_sum += torch.linalg.norm(cmd[:, :2] - robot.data.root_lin_vel_b.torch[:, :2], dim=-1).sum()

        steps_since_reset += 1
        dones_bool = dones.bool()
        if dones_bool.any():
            finished_lengths.extend(steps_since_reset[dones_bool].tolist())
            steps_since_reset[dones_bool] = 0
            timed_out = extras.get("time_outs", torch.zeros_like(dones)).bool()
            fell = dones_bool & ~timed_out
            fall_count += int(fell.sum().item())
            timeout_count += int(timed_out.sum().item())

        terrain_level_samples.append(raw_env.scene.terrain.terrain_levels.float().mean().item())

    total_dones = fall_count + timeout_count
    return {
        "mean_reward_per_step": (reward_sum / (num_envs * num_steps)).item(),
        "mean_lin_vel_tracking_error": (lin_vel_err_sum / (num_envs * num_steps)).item(),
        "mean_episode_length_steps": sum(finished_lengths) / len(finished_lengths) if finished_lengths else float("nan"),
        "mean_episode_length_s": (sum(finished_lengths) / len(finished_lengths) / 50.0) if finished_lengths else float("nan"),
        "episodes_finished": total_dones,
        "fall_rate": fall_count / total_dones if total_dones else float("nan"),
        "timeout_rate": timeout_count / total_dones if total_dones else float("nan"),
        "mean_terrain_level": sum(terrain_level_samples) / len(terrain_level_samples),
    }


def main(checkpoint: str, num_envs: int, num_steps: int, max_init_terrain_level: int | None) -> None:
    print(
        f"[eval] checkpoint={checkpoint} num_envs={num_envs} num_steps={num_steps} "
        f"({num_steps / 50.0:.1f}s) max_init_terrain_level={max_init_terrain_level}",
        flush=True,
    )

    print("[eval] === trained agent ===", flush=True)
    raw_env_a, env_a = _build_env(num_envs, seed=123, max_init_terrain_level=max_init_terrain_level)
    trained_agent = PPOAgent(arm_id="A0", obs_group="policy_scan", critic_group="critic", env=env_a, device="cuda:0")
    trained_agent.load(checkpoint)
    trained_metrics = evaluate(trained_agent, raw_env_a, env_a, num_steps)
    env_a.close()
    print(json.dumps(trained_metrics, indent=2), flush=True)

    print("[eval] === fresh (untrained) baseline agent, same seed ===", flush=True)
    raw_env_b, env_b = _build_env(num_envs, seed=123, max_init_terrain_level=max_init_terrain_level)
    fresh_agent = PPOAgent(arm_id="A0", obs_group="policy_scan", critic_group="critic", env=env_b, device="cuda:0")
    fresh_metrics = evaluate(fresh_agent, raw_env_b, env_b, num_steps)
    env_b.close()
    print(json.dumps(fresh_metrics, indent=2), flush=True)

    out = {"trained": trained_metrics, "fresh_baseline": fresh_metrics}
    out_path = Path("/tmp/go2_paradigms_eval/metrics_level0.json") if max_init_terrain_level == 0 else Path("/tmp/go2_paradigms_eval/metrics.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2))
    print(f"[eval] wrote {out_path}", flush=True)
    print("[eval] DONE", flush=True)


if __name__ == "__main__":
    ckpt = sys.argv[1] if len(sys.argv) > 1 else "/tmp/go2_paradigms_train_a0/a0_final.pt"
    n_envs = int(sys.argv[2]) if len(sys.argv) > 2 else 256
    n_steps = int(sys.argv[3]) if len(sys.argv) > 3 else 500
    init_level = int(sys.argv[4]) if len(sys.argv) > 4 else None
    main(ckpt, n_envs, n_steps, init_level)
    simulation_app.close()
