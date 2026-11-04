"""Real (not smoke-length) PPO training run for any obs_group on go2_obstacle_v1.
Generalizes train_a0.py (PLAN.md Phase 0.2) so A0 (scan) and A1 (blind) run through
the exact same code -- the whole point of the go/no-go gate is that they differ only
in which observation group they subscribe to (§0 rule 1), never in training machinery.

Run with:
    <isaacsim>/python.sh tests/go2_paradigms/manual_smoke/train_ppo.py <arm_id> <obs_group> [num_iterations] [num_envs] [out_dir]

Examples:
    train_ppo.py A0 policy_scan 500 1024
    train_ppo.py A1 policy_blind 500 1024

Logs, per iteration: mean per-step reward across all envs/steps (the RL objective
itself), mean episode length (are episodes surviving longer, i.e. fewer
falls/collisions), and mean_terrain_level (§5.7's curriculum metric -- "the single
best training-progress metric" per SPEC.md, since a rising level means the robot is
actually crossing further into the obstacle course, not just standing still longer).
Writes progress.jsonl (one line per iteration) and saves a checkpoint at the end.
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

from go2_paradigms.agents.ppo_agent import PPOAgent  # noqa: E402
from go2_paradigms.core.types import ObsBatch, Transition  # noqa: E402
from go2_paradigms.env.go2_obstacle_env_cfg import Go2ObstacleEnvCfg  # noqa: E402

NUM_STEPS_PER_ENV = 24


def main(arm_id: str, obs_group: str, num_iterations: int, num_envs: int, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    progress_path = out_dir / "progress.jsonl"

    cfg = Go2ObstacleEnvCfg()
    cfg.scene.num_envs = num_envs
    cfg.sim.device = "cuda:0"
    cfg.seed = 42
    print(f"[train] arm={arm_id} obs_group={obs_group} num_envs={num_envs} device={cfg.sim.device}", flush=True)
    t0 = time.time()
    raw_env = ManagerBasedRLEnv(cfg=cfg)
    env = RslRlVecEnvWrapper(raw_env, clip_actions=None)
    print(f"[train] env built in {time.time() - t0:.1f}s", flush=True)

    agent = PPOAgent(
        arm_id=arm_id,
        obs_group=obs_group,
        critic_group="critic",
        env=env,
        num_steps_per_env=NUM_STEPS_PER_ENV,
        device="cuda:0",
    )
    print(f"[train] PPOAgent {arm_id} built, param_count={agent.param_count}", flush=True)

    obs_batch = ObsBatch(dict(env.get_observations()))
    device = env.unwrapped.device
    # Self-tracked, not `raw_env.episode_length_buf` -- that buffer is already reset for
    # any env that finished by the time step() returns (vectorized auto-reset
    # convention), so reading it post-step always reads 0 for exactly the envs we want
    # the *pre-reset* length of (confirmed empirically in the A0 pilot run).
    steps_since_reset = torch.zeros(num_envs, device=device)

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

            losses = agent.update()

            mean_reward = (reward_sum / (num_envs * NUM_STEPS_PER_ENV)).item()
            mean_ep_len_steps = sum(length_at_done) / len(length_at_done) if length_at_done else float("nan")
            mean_terrain_level = raw_env.scene.terrain.terrain_levels.float().mean().item()

            record = {
                "iteration": it,
                "mean_reward_per_step": mean_reward,
                "episodes_finished": len(length_at_done),
                "mean_episode_length_steps": mean_ep_len_steps,
                "mean_terrain_level": mean_terrain_level,
                "value_loss": losses.get("value_loss", losses.get("value", None)),
                "surrogate_loss": losses.get("surrogate_loss", losses.get("surrogate", None)),
                "iter_time_s": time.time() - it_start,
            }
            progress_file.write(json.dumps(record) + "\n")
            progress_file.flush()
            if it % 5 == 0 or it == num_iterations - 1:
                print(
                    f"[train] it={it:4d} mean_reward/step={mean_reward:+.4f} "
                    f"ep_finished={len(length_at_done):4d} mean_ep_len={mean_ep_len_steps:6.1f} "
                    f"mean_terrain_level={mean_terrain_level:.3f} "
                    f"({record['iter_time_s']:.2f}s/it)",
                    flush=True,
                )

    ckpt_path = out_dir / f"{arm_id.lower()}_final.pt"
    agent.save(ckpt_path)
    print(f"[train] saved checkpoint to {ckpt_path}", flush=True)
    env.close()
    print("[train] DONE", flush=True)


if __name__ == "__main__":
    arm = sys.argv[1] if len(sys.argv) > 1 else "A0"
    group = sys.argv[2] if len(sys.argv) > 2 else "policy_scan"
    n_iter = int(sys.argv[3]) if len(sys.argv) > 3 else 500
    n_envs = int(sys.argv[4]) if len(sys.argv) > 4 else 1024
    out = Path(sys.argv[5]) if len(sys.argv) > 5 else Path(f"/tmp/go2_paradigms_train_{arm.lower()}")
    main(arm, group, n_iter, n_envs, out)
    simulation_app.close()
