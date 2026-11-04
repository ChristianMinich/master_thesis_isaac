"""Train PPO (RSL-RL) on the Go2 door-approach-and-stand task.

Examples (run from the master_thesis_isaac repo root, with an Isaac-Lab-capable
Python -- see the README command block this script's docstring is echoed into):

    train.py --num_envs 1024 --max_iterations 1000 --headless
    train.py --recurrent --num_envs 1024 --max_iterations 1000 --headless
    train.py --vision --num_envs 256 --max_iterations 1000 --headless   # RGB camera + CNN actor
    train.py --headless --video --video_interval 5000   # periodic training videos
    train.py --resume rl/isaac_lab/logs/go2_door_nav/2026-.../model_500.pt

    # obstacle_course: two stages, see obstacle_course_env_cfg.py's docstring for why.
    train.py --task obstacle_course --stage teacher --num_envs 1024 --max_iterations 1500 --headless
    train.py --task obstacle_course --stage distill --num_envs 256 --max_iterations 1500 --headless \\
        --teacher_checkpoint rl/isaac_lab/logs/go2_obstacle_course_teacher/2026-.../model_1500.pt

    # terrain_course: single-stage, direct joint control across the mandatory terrain corridor.
    train.py --task terrain_course --num_envs 1024 --max_iterations 2000 --headless

    # Watch it live (GUI + a window showing the student's actual RGB/depth/LiDAR/action
    # data as it trains): drop --headless, add --viz kit, add --live_viz.
    train.py --task obstacle_course --stage distill --num_envs 4 --max_iterations 500 --viz kit --live_viz \\
        --teacher_checkpoint rl/isaac_lab/logs/go2_obstacle_course_teacher/2026-.../model_1500.pt
"""

from __future__ import annotations

import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Train PPO on the Go2 door-navigation task")
parser.add_argument(
    "--task",
    choices=["door_nav", "obstacle_course", "terrain_course"],
    default="door_nav",
    help="door_nav: steer a pretrained locomotion policy via velocity commands. "
    "obstacle_course: direct joint-actuator control, learning locomotion from scratch over/around real obstacles. "
    "terrain_course: direct joint-actuator control across a mandatory sequential indoor terrain course "
    "(wood/carpet/tile/rubber/threshold/beam/uneven/rough/step/ramp/metal, see terrain_geometry.py).",
)
parser.add_argument(
    "--stage",
    choices=["teacher", "distill"],
    default="teacher",
    help="--task obstacle_course only: 'teacher' pretrains a privileged, no-camera policy (stage 1); "
    "'distill' then trains the deployable depth+LiDAR+proprioception student to imitate it "
    "(stage 2, needs --teacher_checkpoint unless --resume-ing a distillation run).",
)
parser.add_argument(
    "--teacher_checkpoint", type=str, default=None, help="--stage distill: stage-1 teacher model_*.pt to imitate"
)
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
parser.add_argument(
    "--live_viz",
    action="store_true",
    help="Open a live Kit-UI window showing one env's actual RGB/depth/LiDAR/action data as training runs "
    "(--task obstacle_course --stage distill only; needs a non-headless run, e.g. --viz kit, to be visible)",
)
parser.add_argument("--live_viz_interval", type=int, default=4, help="Update the --live_viz window every N env.step() calls")
AppLauncher.add_app_launcher_args(parser)
args_cli, _ = parser.parse_known_args()

if args_cli.vision and args_cli.task != "door_nav":
    raise ValueError("--vision is only implemented for --task door_nav")
if args_cli.recurrent and args_cli.task in ("obstacle_course", "terrain_course"):
    raise ValueError(f"--recurrent is not available for --task {args_cli.task}; see agents/rsl_rl_ppo_cfg.py")
if args_cli.task == "obstacle_course" and args_cli.stage == "distill" and not args_cli.teacher_checkpoint and not args_cli.resume:
    raise ValueError("--stage distill needs --teacher_checkpoint <stage-1 model_*.pt> (or --resume a distillation run)")
if args_cli.live_viz and not (args_cli.task == "obstacle_course" and args_cli.stage == "distill"):
    raise ValueError("--live_viz needs --task obstacle_course --stage distill (that's the only obs layout it reads)")

if args_cli.video or args_cli.vision or (args_cli.task == "obstacle_course" and args_cli.stage == "distill"):
    args_cli.enable_cameras = True  # stage 1 (teacher) has no camera at all; only the distillation student needs it

if args_cli.enable_cameras and args_cli.experience:
    # AppLauncher only auto-picks the camera-capable "*.rendering.kit" experience file when
    # --experience is left unset; this project's launch recipe always passes an explicit
    # --experience (apps/isaacsim_5/ is missing, see isaac_lab_rl_pipeline.md memory), which
    # silently disables camera rendering entirely -- the RTX renderer then raises "A camera
    # was spawned without the --enable_cameras flag" even though --enable_cameras was passed,
    # because the *plain* .kit file never sets the /isaaclab/cameras_enabled carb setting the
    # renderer actually checks. Swap to the matching rendering variant automatically.
    _swap = {"isaaclab.python.headless.kit": "isaaclab.python.headless.rendering.kit", "isaaclab.python.kit": "isaaclab.python.rendering.kit"}
    _dir, _, _base = args_cli.experience.rpartition("/")
    if _base in _swap:
        print(f"[train] cameras enabled: switching --experience {_base} -> {_swap[_base]}")
        args_cli.experience = f"{_dir}/{_swap[_base]}" if _dir else _swap[_base]

if not args_cli.headless and args_cli.enable_cameras:
    # AppLauncher.__init__ unconditionally calls _hide_stop_button() in non-headless mode,
    # which imports omni.kit.widget.toolbar -- present in the plain isaaclab.python.kit
    # experience but missing from isaaclab.python.rendering.kit's extension set (the one
    # camera rendering needs, see the --experience auto-swap above). Purely cosmetic (greys
    # out the GUI's Stop button so it isn't accidentally clicked mid-training), so skip it
    # rather than fail the whole launch over a missing UI widget.
    _original_hide_stop_button = AppLauncher._hide_stop_button

    def _hide_stop_button_safe(self):
        try:
            _original_hide_stop_button(self)
        except ModuleNotFoundError as exc:
            print(f"[train] skipping _hide_stop_button (not available in this experience file): {exc}")

    AppLauncher._hide_stop_button = _hide_stop_button_safe

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

# -- everything below needs the simulation app already running --
import os  # noqa: E402
from datetime import datetime  # noqa: E402

import gymnasium as gym  # noqa: E402
from rsl_rl.runners import DistillationRunner, OnPolicyRunner  # noqa: E402

from isaaclab.envs import ManagerBasedRLEnv  # noqa: E402
from isaaclab.utils.dict import print_dict  # noqa: E402
from isaaclab.utils.io import dump_yaml  # noqa: E402

from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, handle_deprecated_rsl_rl_cfg  # noqa: E402

from rl.isaac_lab.agents.rsl_rl_ppo_cfg import (  # noqa: E402
    DoorNavPPORunnerCfg,
    DoorNavRecurrentPPORunnerCfg,
    DoorNavVisionPPORunnerCfg,
    ObstacleCourseDistillationRunnerCfg,
    ObstacleCourseTeacherPPORunnerCfg,
    TerrainCoursePPORunnerCfg,
)
from rl.isaac_lab.door_nav_env_cfg import DoorNavEnvCfg, DoorNavVisionEnvCfg  # noqa: E402
from rl.isaac_lab.obstacle_course_env_cfg import ObstacleCourseEnvCfg, ObstacleCourseTeacherEnvCfg  # noqa: E402
from rl.isaac_lab.terrain_course_env_cfg import TerrainCourseEnvCfg  # noqa: E402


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


def _build_env_cfg(args_cli: argparse.Namespace):
    if args_cli.task == "obstacle_course":
        env_cfg = ObstacleCourseTeacherEnvCfg() if args_cli.stage == "teacher" else ObstacleCourseEnvCfg()
    elif args_cli.task == "terrain_course":
        env_cfg = TerrainCourseEnvCfg()
    else:
        env_cfg = DoorNavVisionEnvCfg() if args_cli.vision else DoorNavEnvCfg()
    if args_cli.num_envs is not None:
        env_cfg.scene.num_envs = args_cli.num_envs
    env_cfg.sim.device = args_cli.device
    env_cfg.seed = args_cli.seed
    return env_cfg


def _build_agent_cfg(args_cli: argparse.Namespace):
    if args_cli.task == "obstacle_course":
        agent_cfg = ObstacleCourseTeacherPPORunnerCfg() if args_cli.stage == "teacher" else ObstacleCourseDistillationRunnerCfg()
    elif args_cli.task == "terrain_course":
        agent_cfg = TerrainCoursePPORunnerCfg()
    elif args_cli.vision:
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

    return handle_deprecated_rsl_rl_cfg(agent_cfg, metadata.version("rsl-rl-lib"))


def _make_log_dir(agent_cfg, args_cli: argparse.Namespace) -> str:
    log_root = os.path.abspath(os.path.join("rl", "isaac_lab", "logs", agent_cfg.experiment_name))
    log_dir_name = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    if args_cli.run_name:
        log_dir_name += f"_{args_cli.run_name}"
    log_dir = os.path.join(log_root, log_dir_name)
    print(f"[train] logging to: {log_dir}")
    return log_dir


def _wrap_with_live_viz(env, args_cli: argparse.Namespace):
    """Mutates `env.step` in place to also feed a live Kit-UI viewer window; returns the
    same env object (unlike `_wrap_with_video`, this isn't a gym Wrapper)."""
    from rl.isaac_lab.train_live_viewer import TrainingLiveViewer

    viewer = TrainingLiveViewer(env_index=0)
    original_step = env.step
    step_count = 0

    def viz_step(action):
        nonlocal step_count
        obs, reward, terminated, truncated, extras = original_step(action)
        step_count += 1
        if step_count % args_cli.live_viz_interval == 0:
            viewer.update(obs, action, info_text=f"env.step() #{step_count}  reward[0]={reward[0].item():+.2f}")
        return obs, reward, terminated, truncated, extras

    env.step = viz_step
    print("[train] --live_viz: showing env 0's RGB/depth/LiDAR/action in a Kit UI window", flush=True)
    return env


def _wrap_with_video(env, args_cli: argparse.Namespace, log_dir: str):
    video_kwargs = {
        "video_folder": os.path.join(log_dir, "videos", "train"),
        "step_trigger": lambda step: step % args_cli.video_interval == 0,
        "video_length": args_cli.video_length,
        "disable_logger": True,
    }
    print_dict(video_kwargs, nesting=2)
    return gym.wrappers.RecordVideo(env, **video_kwargs)


def main() -> None:
    env_cfg = _build_env_cfg(args_cli)
    agent_cfg = _build_agent_cfg(args_cli)
    log_dir = _make_log_dir(agent_cfg, args_cli)

    env = ManagerBasedRLEnv(cfg=env_cfg, render_mode="rgb_array" if args_cli.video else None)

    if args_cli.live_viz:
        env = _wrap_with_live_viz(env, args_cli)

    if args_cli.video:
        env = _wrap_with_video(env, args_cli, log_dir)

    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)

    is_distill = args_cli.task == "obstacle_course" and args_cli.stage == "distill"
    runner_cls = DistillationRunner if is_distill else OnPolicyRunner
    runner = runner_cls(env, agent_cfg.to_dict(), log_dir=log_dir, device=agent_cfg.device)

    if is_distill and args_cli.teacher_checkpoint:
        # A plain PPO checkpoint (has "actor_state_dict", no "student_state_dict") is
        # auto-detected by Distillation.load() and loads *only* the teacher's weights --
        # exactly stage 1's output, with nothing else to configure here.
        print(f"[train] loading stage-1 teacher: {args_cli.teacher_checkpoint}")
        runner.load(args_cli.teacher_checkpoint)
    if args_cli.resume:
        # Resuming a distillation run's own checkpoint (has "student_state_dict") is
        # likewise auto-detected and loads student+teacher+optimizer+iteration together.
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
