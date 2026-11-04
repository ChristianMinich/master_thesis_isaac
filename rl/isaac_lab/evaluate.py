"""Deterministic evaluation of a trained checkpoint on the Go2 door-navigation task.

Reports: success rate, collision rate, fall rate, timeout rate, mean return, final
position error, final yaw error, time-to-goal, path length, episode length.

Also exports the policy to <checkpoint_dir>/exported/policy.{pt,onnx} (JIT + ONNX) every
run, for deployment outside this training stack.

Example:
    evaluate.py --checkpoint rl/isaac_lab/logs/go2_door_nav/2026-.../model_1000.pt \\
        --num_envs 64 --num_episodes 200 --headless
    evaluate.py --checkpoint ... --video --headless   # save an mp4 of the deterministic rollout
    evaluate.py --task obstacle_course --stage distill \\
        --checkpoint rl/isaac_lab/logs/go2_obstacle_course_distill/.../model_1500.pt --headless
    evaluate.py --task obstacle_course --stage teacher \\
        --checkpoint rl/isaac_lab/logs/go2_obstacle_course_teacher/.../model_1500.pt --headless
    evaluate.py --task terrain_course \\
        --checkpoint rl/isaac_lab/logs/go2_terrain_course/.../model_2000.pt --headless
"""

from __future__ import annotations

import argparse
import json
import os

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Evaluate a trained Go2 door-navigation policy")
parser.add_argument(
    "--task",
    choices=["door_nav", "obstacle_course", "terrain_course"],
    default="door_nav",
    help="Must match how the checkpoint was trained (see train.py --task)",
)
parser.add_argument(
    "--stage",
    choices=["teacher", "distill"],
    default="distill",
    help="--task obstacle_course only: 'distill' evaluates the deployable depth+LiDAR+proprioception "
    "student (the default -- what you'd actually deploy); 'teacher' evaluates the privileged, "
    "no-camera stage-1 policy (diagnostic only, never deployed).",
)
parser.add_argument("--checkpoint", type=str, required=True, help="Path to the RSL-RL model_*.pt checkpoint")
parser.add_argument("--num_envs", type=int, default=64)
parser.add_argument("--num_episodes", type=int, default=200, help="Stop once this many episodes have finished")
parser.add_argument("--recurrent", action="store_true", help="Must match how the checkpoint was trained")
parser.add_argument("--vision", action="store_true", help="Must match how the checkpoint was trained")
parser.add_argument("--seed", type=int, default=123)
parser.add_argument("--video", action="store_true")
parser.add_argument("--video_length", type=int, default=400)
parser.add_argument("--out", type=str, default=None, help="Optional path to dump the metrics summary as JSON")
AppLauncher.add_app_launcher_args(parser)
args_cli, _ = parser.parse_known_args()

if args_cli.vision and args_cli.task != "door_nav":
    raise ValueError("--vision is only implemented for --task door_nav")
if args_cli.recurrent and args_cli.task in ("obstacle_course", "terrain_course"):
    raise ValueError(f"--recurrent is not available for --task {args_cli.task}")

if args_cli.video or args_cli.vision or (args_cli.task == "obstacle_course" and args_cli.stage == "distill"):
    args_cli.enable_cameras = True  # stage 1 (teacher) has no camera at all; only the distilled student needs it

if args_cli.enable_cameras and args_cli.experience:
    # See train.py's identical block: an explicit --experience (this project's launch recipe
    # always passes one) bypasses AppLauncher's own auto-selection of the camera-capable
    # "*.rendering.kit" experience file, so cameras silently don't render even with
    # --enable_cameras. Swap to the matching rendering variant automatically.
    _swap = {"isaaclab.python.headless.kit": "isaaclab.python.headless.rendering.kit", "isaaclab.python.kit": "isaaclab.python.rendering.kit"}
    _dir, _, _base = args_cli.experience.rpartition("/")
    if _base in _swap:
        print(f"[evaluate] cameras enabled: switching --experience {_base} -> {_swap[_base]}")
        args_cli.experience = f"{_dir}/{_swap[_base]}" if _dir else _swap[_base]

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

# -- everything below needs the simulation app already running --
import torch  # noqa: E402
import gymnasium as gym  # noqa: E402
from rsl_rl.runners import DistillationRunner, OnPolicyRunner  # noqa: E402

from isaaclab.envs import ManagerBasedRLEnv  # noqa: E402

from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, handle_deprecated_rsl_rl_cfg  # noqa: E402

from rl.isaac_lab.agents.rsl_rl_ppo_cfg import (  # noqa: E402
    DoorNavPPORunnerCfg,
    DoorNavRecurrentPPORunnerCfg,
    DoorNavVisionPPORunnerCfg,
    ObstacleCourseDistillationRunnerCfg,
    ObstacleCourseTeacherPPORunnerCfg,
    TerrainCoursePPORunnerCfg,
)
from rl.isaac_lab.door_nav_env_cfg import DoorNavEnvCfg_PLAY, DoorNavVisionEnvCfg_PLAY  # noqa: E402
from rl.isaac_lab.obstacle_course_env_cfg import (  # noqa: E402
    ObstacleCourseEnvCfg_PLAY,
    ObstacleCourseTeacherEnvCfg_PLAY,
)
from rl.isaac_lab.terrain_course_env_cfg import TerrainCourseEnvCfg_PLAY  # noqa: E402

if args_cli.task == "obstacle_course":
    from rl.isaac_lab.obstacle_terminations import is_collision, is_fall, is_success  # noqa: E402
    from rl.isaac_lab.obstacle_terminations import pos_error as pos_error_fn  # noqa: E402
    from rl.isaac_lab.obstacle_terminations import yaw_error as yaw_error_fn  # noqa: E402
elif args_cli.task == "terrain_course":
    from rl.isaac_lab.terrain_terminations import is_collision, is_fall, is_success  # noqa: E402
    from rl.isaac_lab.terrain_terminations import pos_error as pos_error_fn  # noqa: E402
    from rl.isaac_lab.terrain_terminations import yaw_error as yaw_error_fn  # noqa: E402
else:
    from rl.isaac_lab.terminations import is_collision, is_fall, is_success  # noqa: E402
    from rl.isaac_lab.terminations import pos_error as pos_error_fn  # noqa: E402
    from rl.isaac_lab.terminations import yaw_error as yaw_error_fn  # noqa: E402


class EpisodeTracker:
    def __init__(self, num_envs: int, device: torch.device) -> None:
        self.ep_return = torch.zeros(num_envs, device=device)
        self.ep_length = torch.zeros(num_envs, dtype=torch.long, device=device)
        self.ep_path_length = torch.zeros(num_envs, device=device)
        self.finished: list[dict] = []

    def step(self, reward, path_delta, terminated, truncated, pos_err, yaw_err, success, collision, fall) -> None:
        self.ep_return += reward
        self.ep_length += 1
        self.ep_path_length += path_delta

        done = terminated | truncated
        for i in torch.nonzero(done, as_tuple=False).squeeze(-1).tolist():
            self.finished.append(
                {
                    "return": self.ep_return[i].item(),
                    "length": self.ep_length[i].item(),
                    "path_length": self.ep_path_length[i].item(),
                    "success": bool(success[i].item()),
                    "collision": bool(collision[i].item()),
                    "fall": bool(fall[i].item()),
                    "timeout": bool(truncated[i].item()),
                    "final_pos_error": pos_err[i].item(),
                    "final_yaw_error": yaw_err[i].item(),
                    "time_to_goal": self.ep_length[i].item() if success[i] else None,
                }
            )
            self.ep_return[i] = 0.0
            self.ep_length[i] = 0
            self.ep_path_length[i] = 0.0

    def summary(self) -> dict:
        n = len(self.finished)
        if n == 0:
            return {"num_episodes": 0}

        def mean(key, predicate=None):
            vals = [e[key] for e in self.finished if predicate is None or predicate(e)]
            return sum(vals) / len(vals) if vals else float("nan")

        goal_times = [e["time_to_goal"] for e in self.finished if e["time_to_goal"] is not None]
        return {
            "num_episodes": n,
            "success_rate": mean("success"),
            "collision_rate": mean("collision"),
            "fall_rate": mean("fall"),
            "timeout_rate": mean("timeout"),
            "mean_return": mean("return"),
            "mean_episode_length": mean("length"),
            "mean_path_length": mean("path_length"),
            "mean_final_pos_error": mean("final_pos_error"),
            "mean_final_yaw_error": mean("final_yaw_error"),
            "mean_time_to_goal": (sum(goal_times) / len(goal_times)) if goal_times else float("nan"),
        }


def _build_env_cfg(args_cli: argparse.Namespace):
    if args_cli.task == "obstacle_course":
        env_cfg = ObstacleCourseTeacherEnvCfg_PLAY() if args_cli.stage == "teacher" else ObstacleCourseEnvCfg_PLAY()
    elif args_cli.task == "terrain_course":
        env_cfg = TerrainCourseEnvCfg_PLAY()
    else:
        env_cfg = DoorNavVisionEnvCfg_PLAY() if args_cli.vision else DoorNavEnvCfg_PLAY()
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
    agent_cfg.device = args_cli.device

    import importlib.metadata as metadata

    return handle_deprecated_rsl_rl_cfg(agent_cfg, metadata.version("rsl-rl-lib"))


def _wrap_with_video(env, args_cli: argparse.Namespace):
    video_dir = os.path.join(os.path.dirname(args_cli.checkpoint), "videos", "eval")
    env = gym.wrappers.RecordVideo(
        env,
        video_folder=video_dir,
        step_trigger=lambda step: step == 0,
        video_length=args_cli.video_length,
        disable_logger=True,
    )
    print(f"[evaluate] recording video to: {video_dir}")
    return env


def main() -> None:
    torch.manual_seed(args_cli.seed)

    env_cfg = _build_env_cfg(args_cli)
    agent_cfg = _build_agent_cfg(args_cli)

    env = ManagerBasedRLEnv(cfg=env_cfg, render_mode="rgb_array" if args_cli.video else None)
    dt = env_cfg.sim.dt * env_cfg.decimation

    if args_cli.video:
        env = _wrap_with_video(env, args_cli)

    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)

    is_distill = args_cli.task == "obstacle_course" and args_cli.stage == "distill"
    runner_cls = DistillationRunner if is_distill else OnPolicyRunner
    runner = runner_cls(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    runner.load(args_cli.checkpoint)

    export_dir = os.path.join(os.path.dirname(args_cli.checkpoint), "exported")
    runner.export_policy_to_jit(path=export_dir, filename="policy.pt")
    runner.export_policy_to_onnx(path=export_dir, filename="policy.onnx")
    print(f"[evaluate] exported policy (jit + onnx) to: {export_dir}")
    policy = runner.get_inference_policy(device=env.unwrapped.device)

    tracker = EpisodeTracker(args_cli.num_envs, env.unwrapped.device)
    obs = env.get_observations()

    while len(tracker.finished) < args_cli.num_episodes:
        with torch.inference_mode():
            actions = policy(obs)
            obs, rewards, dones, extras = env.step(actions)

        base_env = env.unwrapped
        terminated = ~extras.get("time_outs", torch.zeros_like(dones, dtype=torch.bool))
        terminated = terminated & dones.bool()
        truncated = extras.get("time_outs", torch.zeros_like(dones, dtype=torch.bool)).bool()

        robot = base_env.scene["robot"]
        path_delta = torch.linalg.norm(robot.data.root_lin_vel_b.torch[:, :2], dim=-1) * dt

        tracker.step(
            reward=rewards,
            path_delta=path_delta,
            terminated=terminated,
            truncated=truncated,
            pos_err=pos_error_fn(base_env),
            yaw_err=yaw_error_fn(base_env),
            success=is_success(base_env),
            collision=is_collision(base_env),
            fall=is_fall(base_env),
        )

    summary = tracker.summary()
    print(json.dumps(summary, indent=2))
    if args_cli.out:
        os.makedirs(os.path.dirname(args_cli.out) or ".", exist_ok=True)
        with open(args_cli.out, "w") as f:
            json.dump(summary, f, indent=2)
        print(f"[evaluate] wrote metrics to {args_cli.out}")

    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
