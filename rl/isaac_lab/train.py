"""Train PPO (RSL-RL) on the Go2 door-approach-and-stand task.

Examples (run from the master_thesis_isaac repo root, with an Isaac-Lab-capable
Python -- see the README command block this script's docstring is echoed into):

    train.py --num_envs 1024 --max_iterations 1000 --headless
    train.py --recurrent --num_envs 1024 --max_iterations 1000 --headless
    train.py --vision --num_envs 256 --max_iterations 1000 --headless   # RGB camera + CNN actor
    train.py --headless --video --video_interval 5000   # periodic training videos
    train.py --resume rl/isaac_lab/logs/go2_door_nav/2026-.../model_500.pt
"""

from __future__ import annotations

import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Train PPO on the Go2 door-navigation task")
parser.add_argument("--num_envs", type=int, default=None, help="Override scene.num_envs")
parser.add_argument("--max_iterations", type=int, default=None, help="Override agent.max_iterations")
parser.add_argument("--recurrent", action="store_true", help="Use the LSTM asymmetric actor-critic")
parser.add_argument("--vision", action="store_true", help="Add the RGB camera + CNN actor (implies --enable_cameras)")
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--run_name", type=str, default="", help="Suffix appended to the log directory name")
parser.add_argument("--resume", type=str, default=None, help="Checkpoint (.pt) to resume training from")
parser.add_argument("--video", action="store_true", help="Record periodic training videos")
parser.add_argument("--video_length", type=int, default=200)
parser.add_argument("--video_interval", type=int, default=5000)
parser.add_argument("--console_interval", type=int, default=10, help="Print the metrics summary every N iterations")
AppLauncher.add_app_launcher_args(parser)
args_cli, _ = parser.parse_known_args()

if args_cli.video or args_cli.vision:
    args_cli.enable_cameras = True

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

# -- everything below needs the simulation app already running --
import os  # noqa: E402
from datetime import datetime  # noqa: E402

import gymnasium as gym  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402

from isaaclab.envs import ManagerBasedRLEnv  # noqa: E402
from isaaclab.utils.dict import print_dict  # noqa: E402
from isaaclab.utils.io import dump_yaml  # noqa: E402

from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, handle_deprecated_rsl_rl_cfg  # noqa: E402

from rl.isaac_lab.agents.rsl_rl_ppo_cfg import (  # noqa: E402
    DoorNavPPORunnerCfg,
    DoorNavRecurrentPPORunnerCfg,
    DoorNavVisionPPORunnerCfg,
)
from rl.isaac_lab.door_nav_env_cfg import DoorNavEnvCfg, DoorNavVisionEnvCfg  # noqa: E402


def _mean_episode_extra(ep_extras: list[dict], key: str) -> float:
    """Mean of a scalar extras["log"] key over the episode-completion events RSL-RL's Logger
    collected since its last print (it clears `ep_extras` right after logging each
    iteration -- see rsl_rl.utils.logger.Logger.log) -- same averaging Logger itself does
    for the "Episode_Termination/*"/"Episode_Reward/*" keys it prints."""
    import torch

    values = []
    for info in ep_extras:
        if key not in info:
            continue
        v = info[key]
        if not torch.is_tensor(v):
            v = torch.tensor([v])
        values.append(v.reshape(-1))
    if not values:
        return float("nan")
    return torch.cat(values).float().mean().item()


def _attach_console_metrics(runner: OnPolicyRunner, interval: int) -> None:
    """Print a concise, single-line metrics summary every `interval` iterations, reading
    the same per-iteration data RSL-RL's own (much noisier) console dump uses -- wraps
    Logger.log so it runs with `ep_extras`/rewbuffer/lenbuffer still populated for this
    iteration, right before Logger.log's own printing clears them for the next one."""
    import statistics

    original_log = runner.logger.log

    def hooked_log(*, it: int, total_it: int, **kwargs) -> None:
        if it % interval == 0 or it == total_it - 1:
            logger = runner.logger
            mean_reward = statistics.mean(logger.rewbuffer) if logger.rewbuffer else float("nan")
            mean_length = statistics.mean(logger.lenbuffer) if logger.lenbuffer else float("nan")
            success = _mean_episode_extra(logger.ep_extras, "Episode_Termination/success")
            collision = _mean_episode_extra(logger.ep_extras, "Episode_Termination/collision")
            fall = _mean_episode_extra(logger.ep_extras, "Episode_Termination/fall")
            timeout = _mean_episode_extra(logger.ep_extras, "Episode_Termination/time_out")
            print(
                f"[metrics] iter={it:5d}/{total_it} "
                f"return={mean_reward:8.2f} ep_len={mean_length:6.1f} "
                f"success={success:.3f} collision={collision:.3f} fall={fall:.3f} timeout={timeout:.3f}"
            )
        original_log(it=it, total_it=total_it, **kwargs)

    runner.logger.log = hooked_log


def main() -> None:
    env_cfg = DoorNavVisionEnvCfg() if args_cli.vision else DoorNavEnvCfg()
    if args_cli.num_envs is not None:
        env_cfg.scene.num_envs = args_cli.num_envs
    env_cfg.sim.device = args_cli.device
    env_cfg.seed = args_cli.seed

    if args_cli.vision:
        agent_cfg = DoorNavVisionPPORunnerCfg()
    elif args_cli.recurrent:
        agent_cfg = DoorNavRecurrentPPORunnerCfg()
    else:
        agent_cfg = DoorNavPPORunnerCfg()
    if args_cli.max_iterations is not None:
        agent_cfg.max_iterations = args_cli.max_iterations
    agent_cfg.seed = args_cli.seed
    agent_cfg.device = args_cli.device

    import importlib.metadata as metadata

    agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, metadata.version("rsl-rl-lib"))

    log_root = os.path.abspath(os.path.join("rl", "isaac_lab", "logs", agent_cfg.experiment_name))
    log_dir_name = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    if args_cli.run_name:
        log_dir_name += f"_{args_cli.run_name}"
    log_dir = os.path.join(log_root, log_dir_name)
    print(f"[train] logging to: {log_dir}")

    env = ManagerBasedRLEnv(cfg=env_cfg, render_mode="rgb_array" if args_cli.video else None)

    if args_cli.video:
        video_kwargs = {
            "video_folder": os.path.join(log_dir, "videos", "train"),
            "step_trigger": lambda step: step % args_cli.video_interval == 0,
            "video_length": args_cli.video_length,
            "disable_logger": True,
        }
        print_dict(video_kwargs, nesting=2)
        env = gym.wrappers.RecordVideo(env, **video_kwargs)

    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)

    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=log_dir, device=agent_cfg.device)
    if args_cli.resume:
        print(f"[train] resuming from checkpoint: {args_cli.resume}")
        runner.load(args_cli.resume)

    os.makedirs(os.path.join(log_dir, "params"), exist_ok=True)
    dump_yaml(os.path.join(log_dir, "params", "env.yaml"), env_cfg)
    dump_yaml(os.path.join(log_dir, "params", "agent.yaml"), agent_cfg)

    _attach_console_metrics(runner, args_cli.console_interval)
    runner.learn(num_learning_iterations=agent_cfg.max_iterations, init_at_random_ep_len=True)
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
