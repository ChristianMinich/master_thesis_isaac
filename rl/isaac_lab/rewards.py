"""Reward terms for the door-approach-and-stand task.

Weights (rl/isaac_lab/door_nav_env_cfg.py) are set so the final stand-off/orientation
positioning reward dominates the distance-progress shaping term, per spec.
"""

from __future__ import annotations

import torch

from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.envs import mdp as base_mdp
from isaaclab.managers import ManagerTermBase, RewardTermCfg
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.utils.configclass import configclass

from rl.isaac_lab.terminations import is_collision, is_fall, is_success
from rl.isaac_lab.terminations import pos_error as _pos_error_fn
from rl.isaac_lab.terminations import yaw_error as _yaw_error_fn


def _pose_error(env: ManagerBasedRLEnv) -> tuple[torch.Tensor, torch.Tensor]:
    return _pos_error_fn(env), _yaw_error_fn(env)


class progress_to_target(ManagerTermBase):
    """Positive reward for reducing distance to the target since the previous step.

    A stateful term (subclasses ManagerTermBase, per Isaac Lab's callable-class convention) since it needs
    the previous step's distance -- a plain function has no per-env memory across steps.
    """

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRLEnv) -> None:
        super().__init__(cfg, env)
        pos_error, _ = _pose_error(env)
        self._prev_pos_error = pos_error.clone()

    def reset(self, env_ids: torch.Tensor | None = None) -> None:
        pos_error, _ = _pose_error(self._env)
        if env_ids is None:
            self._prev_pos_error[:] = pos_error
        else:
            self._prev_pos_error[env_ids] = pos_error[env_ids]

    def __call__(self, env: ManagerBasedRLEnv) -> torch.Tensor:
        pos_error, _ = _pose_error(env)
        progress = self._prev_pos_error - pos_error
        self._prev_pos_error = pos_error.clone()
        return progress


def final_positioning(env: ManagerBasedRLEnv, pos_std: float = 0.5, yaw_std: float = 0.6) -> torch.Tensor:
    """Dominant, dense reward for the exact stand-off pose: exp(-pos_err/std) * exp(-yaw_err/std)."""
    pos_error, yaw_error = _pose_error(env)
    return torch.exp(-pos_error / pos_std) * torch.exp(-yaw_error / yaw_std)


def orientation_towards_door(env: ManagerBasedRLEnv) -> torch.Tensor:
    _, yaw_error = _pose_error(env)
    return torch.cos(yaw_error)


def stability_near_target(env: ManagerBasedRLEnv, near_radius: float = 0.6) -> torch.Tensor:
    """Penalize linear/angular speed once close to the target (encourages stopping, not overshooting)."""
    pos_error, _ = _pose_error(env)
    robot = env.scene["robot"]
    lin_speed = torch.linalg.norm(robot.data.root_lin_vel_b.torch[:, :2], dim=-1)
    ang_speed = robot.data.root_ang_vel_b.torch[:, 2].abs()
    near = pos_error < near_radius
    return torch.where(near, -(lin_speed + ang_speed), torch.zeros_like(pos_error))


def success_bonus(env: ManagerBasedRLEnv) -> torch.Tensor:
    return is_success(env).float()


def collision_penalty(env: ManagerBasedRLEnv) -> torch.Tensor:
    return is_collision(env).float()


def fall_penalty(env: ManagerBasedRLEnv) -> torch.Tensor:
    return is_fall(env).float()


def timeout_penalty(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Penalize running out of time without reaching the goal (not a penalty on a successful stop)."""
    timed_out = base_mdp.time_out(env)
    return (timed_out & ~is_success(env)).float()


@configclass
class RewardsCfg:
    # -- dense shaping (small weight; see final_positioning for the dominant term) --
    progress_to_target = RewTerm(func=progress_to_target, weight=1.0)
    orientation_towards_door = RewTerm(func=orientation_towards_door, weight=0.3)

    # -- dominant final-positioning reward --
    final_positioning = RewTerm(func=final_positioning, weight=8.0)
    stability_near_target = RewTerm(func=stability_near_target, weight=0.5)
    success_bonus = RewTerm(func=success_bonus, weight=50.0)

    # -- safety penalties --
    collision_penalty = RewTerm(func=collision_penalty, weight=-30.0)
    fall_penalty = RewTerm(func=fall_penalty, weight=-30.0)
    timeout_penalty = RewTerm(func=timeout_penalty, weight=-5.0)

    # -- smoothness / effort --
    action_rate = RewTerm(func=base_mdp.action_rate_l2, weight=-0.05)
    action_l2 = RewTerm(func=base_mdp.action_l2, weight=-0.01)
    joint_torques = RewTerm(func=base_mdp.joint_torques_l2, weight=-2.0e-5)
