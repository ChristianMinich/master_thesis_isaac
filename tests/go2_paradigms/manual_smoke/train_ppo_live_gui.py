"""Non-headless, interactive live training: actually train a fresh PPO agent from
scratch and watch it learn in a real Isaac Sim GUI window, not a recorded video and
not a pre-trained checkpoint just replaying.

This is deliberately small-scale (few envs, CPU physics) -- purely for visual
verification that real training is happening ("is this actually learning, can I see
it"), not a substitute for the real GPU-accelerated, statistically-rigorous training
matrix (PLAN.md Phase 4.1, `scripts/run_matrix.py`), which still needs to run headless
on GPU for real speed. See `play_policy_gui.py`'s module docstring for the full
launch-mechanics investigation this reuses (bare `SimulationApp` + explicit
`isaacsim.exp.full.kit` experience for a real window + CPU physics to sidestep a
Warp/Fabric GPU-buffer crash specific to this environment + `simulation_app.update()`
pumped every step, since `env.step()` alone drives physics but never pumps Kit's own
render/compositor loop).

Run with:
    <isaacsim>/python.sh tests/go2_paradigms/manual_smoke/train_ppo_live_gui.py \\
        --arm A0 --obs-group policy_scan --num-envs 16 --num-iterations 200

Close the Isaac Sim window (or Ctrl+C in this terminal) to stop early.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT / "src"))

NUM_STEPS_PER_ENV = 24


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--arm", default="A0")
    parser.add_argument("--obs-group", default="policy_scan")
    parser.add_argument("--num-envs", type=int, default=16, help="Kept small -- CPU physics, this is for watching, not real training.")
    parser.add_argument("--num-iterations", type=int, default=200)
    parser.add_argument("--out-dir", type=Path, default=Path("/tmp/go2_paradigms_train_live_gui"))
    return parser.parse_args(argv)


def main() -> None:
    args = parse_args(sys.argv[1:])

    from isaacsim import SimulationApp

    simulation_app = SimulationApp(
        {"headless": False},
        experience="/home/deepspace/Dokumente/dettler/isaacsim/apps/isaacsim.exp.full.kit",
    )

    import json
    import time

    import torch  # noqa: E402
    from isaaclab.envs import ManagerBasedRLEnv  # noqa: E402
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper  # noqa: E402

    from go2_paradigms.agents.ppo_agent import PPOAgent  # noqa: E402
    from go2_paradigms.core.types import ObsBatch, Transition  # noqa: E402
    from go2_paradigms.env.go2_obstacle_env_cfg import Go2ObstacleEnvCfg  # noqa: E402

    cfg = Go2ObstacleEnvCfg()
    cfg.scene.num_envs = args.num_envs
    cfg.sim.device = "cpu"  # sidesteps the GPU Warp/Fabric crash -- see module docstring
    cfg.seed = 42
    print(f"[train-live] building env: num_envs={args.num_envs} device={cfg.sim.device}", flush=True)
    raw_env = ManagerBasedRLEnv(cfg=cfg)
    env = RslRlVecEnvWrapper(raw_env, clip_actions=None)

    robot_pos = raw_env.scene["robot"].data.root_pos_w.torch[0].tolist()
    print(f"[train-live] aiming camera at robot 0's real spawn position: {robot_pos}", flush=True)
    from isaacsim.core.utils.viewports import set_camera_view

    rx, ry, rz = robot_pos
    set_camera_view(eye=[rx + 3.0, ry - 3.0, rz + 2.0], target=[rx, ry, rz])

    agent = PPOAgent(
        arm_id=args.arm,
        obs_group=args.obs_group,
        critic_group="critic",
        env=env,
        num_steps_per_env=NUM_STEPS_PER_ENV,
        device="cpu",
    )
    print(f"[train-live] PPOAgent {args.arm} built, param_count={agent.param_count}", flush=True)

    import omni.timeline

    omni.timeline.get_timeline_interface().play()
    simulation_app.update()

    obs_batch = ObsBatch(dict(env.get_observations()))
    steps_since_reset = torch.zeros(args.num_envs)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    progress_path = args.out_dir / "progress.jsonl"
    print("[train-live] training live -- close the Isaac Sim window (or Ctrl+C here) to stop.", flush=True)
    with progress_path.open("w") as progress_file:
        for it in range(args.num_iterations):
            if not simulation_app.is_running():
                break
            it_start = time.time()
            reward_sum = torch.zeros(())
            length_at_done: list[float] = []

            for _ in range(NUM_STEPS_PER_ENV):
                if not simulation_app.is_running():
                    break
                action_batch = agent.act(obs_batch, deterministic=False)
                next_obs_td, reward, dones, extras = env.step(action_batch.applied())
                simulation_app.update()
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

            mean_reward = (reward_sum / (args.num_envs * NUM_STEPS_PER_ENV)).item()
            mean_ep_len_steps = sum(length_at_done) / len(length_at_done) if length_at_done else float("nan")
            mean_terrain_level = raw_env.scene.terrain.terrain_levels.float().mean().item()

            record = {
                "iteration": it,
                "mean_reward_per_step": mean_reward,
                "episodes_finished": len(length_at_done),
                "mean_episode_length_steps": mean_ep_len_steps,
                "mean_terrain_level": mean_terrain_level,
                "iter_time_s": time.time() - it_start,
            }
            progress_file.write(json.dumps(record) + "\n")
            progress_file.flush()
            print(
                f"[train-live] it={it:4d} mean_reward/step={mean_reward:+.4f} "
                f"ep_finished={len(length_at_done):4d} mean_ep_len={mean_ep_len_steps:6.1f} "
                f"mean_terrain_level={mean_terrain_level:.3f} ({record['iter_time_s']:.2f}s/it)",
                flush=True,
            )

    ckpt_path = args.out_dir / f"{args.arm.lower()}_live_gui_final.pt"
    agent.save(ckpt_path)
    print(f"[train-live] saved checkpoint to {ckpt_path}", flush=True)
    env.close()
    simulation_app.close()


if __name__ == "__main__":
    main()
