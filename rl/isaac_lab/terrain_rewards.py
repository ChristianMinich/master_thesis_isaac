"""Reward terms for the terrain-course task -- same four pillars as obstacle_rewards.py
(proximity/progress to the goal, handling each mandatory terrain challenge, speed, collision
avoidance), retargeted to terrain_geometry.py's ten-segment corridor. See that module's
docstring for the origin/reasoning behind each pillar and the soft-start collision/fall
curriculum; only what's specific to this task is re-explained below.

**One reward term per checkpoint, not one combined multi-threshold term** (contrast
obstacle_rewards.py's single `obstacle_checkpoint_bonus` class covering all three of its
obstacles): RSL-RL's logger reports every `RewardTermCfg`'s mean contribution per training
iteration separately (`Episode_Reward/<name>`), so eleven separate small terms
(`checkpoint_wood`, `checkpoint_carpet`, ..., `checkpoint_metal`) turn into eleven free
per-terrain learning curves with no custom logging/diagnostic code needed -- directly
answering "is this specific surface/obstacle being learned, or is it where the policy is
stuck" (this project's task instructions ask for exactly that visibility). Each is a
separate instance of the same `checkpoint_bonus` class, parameterized by its own
one-time-crossing y-threshold from `terrain_geometry.CHECKPOINTS`.
"""

from __future__ import annotations

import torch

from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.envs import mdp as base_mdp
from isaaclab.managers import ManagerTermBase, RewardTermCfg
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import ContactSensor
from isaaclab.utils.configclass import configclass

from rl.isaac_lab.robot_state import robot_xy_yaw
from rl.isaac_lab.terrain_geometry import CHECKPOINT_BONUS, CHECKPOINTS, target_pose_w
from rl.isaac_lab.terrain_terminations import is_collision, is_fall, is_success
from rl.isaac_lab.terrain_terminations import pos_error as _pos_error_fn
from rl.isaac_lab.terrain_terminations import yaw_error as _yaw_error_fn


def _pose_error(env: ManagerBasedRLEnv) -> tuple[torch.Tensor, torch.Tensor]:
    return _pos_error_fn(env), _yaw_error_fn(env)


# -- 1. proximity to the goal --


def goal_proximity(env: ManagerBasedRLEnv, std: float = 5.0) -> torch.Tensor:
    """Dense exp(-distance/std); std scaled up from obstacle_rewards.door_proximity's 3.0
    to comfortably span this task's longer (~18m) corridor."""
    pos_error, _ = _pose_error(env)
    return torch.exp(-pos_error / std)


class progress_to_target(ManagerTermBase):
    """Positive reward for reducing distance to the goal since the previous step (stateful
    -- see obstacle_rewards.py's identical term)."""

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


def orientation_towards_goal(env: ManagerBasedRLEnv) -> torch.Tensor:
    _, yaw_error = _pose_error(env)
    return torch.cos(yaw_error)


DESIRED_WALK_SPEED = 1.0  # m/s -- a plausible Go2 trot speed
LIN_VEL_TRACKING_STD = 0.5


def velocity_towards_target(env: ManagerBasedRLEnv) -> torch.Tensor:
    """exp(-||v_actual - v_desired||^2/std^2) -- same shape/reasoning as
    obstacle_rewards.velocity_towards_target (see its docstring): a from-scratch
    direct-joint-control policy needs a term that rewards *currently moving* toward the
    goal, not just having ended up closer, or PPO's exploration noise alone won't reliably
    discover a walking gait."""
    pos_w, _, yaw = robot_xy_yaw(env)
    target_xy, _ = target_pose_w(env.scene.env_origins)

    to_target_w = target_xy - pos_w
    dist = torch.linalg.norm(to_target_w, dim=-1)
    direction_w = to_target_w / dist.clamp(min=1e-6).unsqueeze(-1)
    speed = torch.clamp(dist, max=DESIRED_WALK_SPEED)

    cos_yaw, sin_yaw = torch.cos(yaw), torch.sin(yaw)
    dir_b_x = cos_yaw * direction_w[:, 0] + sin_yaw * direction_w[:, 1]
    dir_b_y = -sin_yaw * direction_w[:, 0] + cos_yaw * direction_w[:, 1]
    v_desired_b = torch.stack([dir_b_x, dir_b_y], dim=-1) * speed.unsqueeze(-1)

    robot = env.scene["robot"]
    v_actual_b = robot.data.root_lin_vel_b.torch[:, :2]
    lin_vel_error = torch.sum(torch.square(v_desired_b - v_actual_b), dim=-1)
    return torch.exp(-lin_vel_error / LIN_VEL_TRACKING_STD**2)


def stability_near_target(env: ManagerBasedRLEnv, near_radius: float = 0.6) -> torch.Tensor:
    pos_error, _ = _pose_error(env)
    robot = env.scene["robot"]
    lin_speed = torch.linalg.norm(robot.data.root_lin_vel_b.torch[:, :2], dim=-1)
    ang_speed = robot.data.root_ang_vel_b.torch[:, 2].abs()
    near = pos_error < near_radius
    return torch.where(near, -(lin_speed + ang_speed), torch.zeros_like(pos_error))


# -- 2. how it handles each mandatory terrain challenge --


class checkpoint_bonus(ManagerTermBase):
    """One-time bonus the first time the robot's local y-position clears this checkpoint's
    threshold. `params={"threshold": <float>}` selects which of terrain_geometry.CHECKPOINTS
    this particular RewTerm instance tracks -- see module docstring for why each checkpoint
    gets its own RewTerm/instance rather than one combined multi-threshold term."""

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRLEnv) -> None:
        super().__init__(cfg, env)
        self._awarded = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)

    def reset(self, env_ids: torch.Tensor | None = None) -> None:
        if env_ids is None:
            self._awarded[:] = False
        else:
            self._awarded[env_ids] = False

    def __call__(self, env: ManagerBasedRLEnv, threshold: float) -> torch.Tensor:
        _, pos_local, _ = robot_xy_yaw(env)
        newly_cleared = (pos_local[:, 1] > threshold) & ~self._awarded
        self._awarded |= newly_cleared
        return newly_cleared.float() * CHECKPOINT_BONUS


# -- 3. speed --


def time_penalty(env: ManagerBasedRLEnv) -> torch.Tensor:
    return torch.ones(env.num_envs, device=env.device)


def speed_bonus(env: ManagerBasedRLEnv) -> torch.Tensor:
    remaining_fraction = 1.0 - env.episode_length_buf.float() / float(env.max_episode_length)
    return is_success(env).float() * remaining_fraction


# -- 4. collision avoidance + terminal outcomes --


def success_bonus(env: ManagerBasedRLEnv) -> torch.Tensor:
    return is_success(env).float()


def collision_penalty(env: ManagerBasedRLEnv) -> torch.Tensor:
    return is_collision(env).float()


def fall_penalty(env: ManagerBasedRLEnv) -> torch.Tensor:
    return is_fall(env).float()


def timeout_penalty(env: ManagerBasedRLEnv) -> torch.Tensor:
    timed_out = base_mdp.time_out(env)
    return (timed_out & ~is_success(env)).float()


def feet_air_time(env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg, threshold: float) -> torch.Tensor:
    """See obstacle_rewards.feet_air_time's docstring -- identical mechanism/reasoning:
    a normal-terrain gait's default foot clearance isn't enough to reliably clear the
    course's discrete solid obstacles (threshold/beam/step), so this is weighted well above
    Isaac Lab's own gentle-terrain default."""
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    first_contact = contact_sensor.compute_first_contact(env.step_dt).torch[:, sensor_cfg.body_ids]
    last_air_time = contact_sensor.data.last_air_time.torch[:, sensor_cfg.body_ids]
    return torch.sum((last_air_time - threshold) * first_contact, dim=1)


def _checkpoint_terms() -> dict[str, RewTerm]:
    return {
        f"checkpoint_{name}": RewTerm(func=checkpoint_bonus, weight=1.0, params={"threshold": threshold})
        for name, threshold in CHECKPOINTS
    }


@configclass
class TerrainRewardsCfg:
    # -- 1. proximity to the goal --
    goal_proximity = RewTerm(func=goal_proximity, weight=3.0)
    progress_to_target = RewTerm(func=progress_to_target, weight=2.0)
    orientation_towards_goal = RewTerm(func=orientation_towards_goal, weight=0.3)
    velocity_towards_target = RewTerm(func=velocity_towards_target, weight=1.5)
    stability_near_target = RewTerm(func=stability_near_target, weight=1.0)

    # -- 3. speed --
    time_penalty = RewTerm(func=time_penalty, weight=-0.02)
    speed_bonus = RewTerm(func=speed_bonus, weight=100.0)

    # -- terminal outcomes --
    success_bonus = RewTerm(func=success_bonus, weight=200.0)
    timeout_penalty = RewTerm(func=timeout_penalty, weight=-5.0)

    # -- 4. collision avoidance: soft start, ramped up by TerrainCourseEnvCfg.CurriculumCfg
    # (see obstacle_rewards.py's pillar-4 docstring for why a from-scratch policy needs a
    # softer penalty early on) --
    collision_penalty = RewTerm(func=collision_penalty, weight=-50.0)
    fall_penalty = RewTerm(func=fall_penalty, weight=-20.0)

    # -- locomotion regularization (unchanged from obstacle_rewards.py) --
    lin_vel_z_l2 = RewTerm(func=base_mdp.lin_vel_z_l2, weight=-2.0)
    ang_vel_xy_l2 = RewTerm(func=base_mdp.ang_vel_xy_l2, weight=-0.05)
    dof_torques_l2 = RewTerm(func=base_mdp.joint_torques_l2, weight=-1.0e-5)
    dof_acc_l2 = RewTerm(func=base_mdp.joint_acc_l2, weight=-2.5e-7)
    action_rate_l2 = RewTerm(func=base_mdp.action_rate_l2, weight=-0.01)
    feet_air_time = RewTerm(
        func=feet_air_time,
        weight=1.0,
        params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_foot"), "threshold": 0.5},
    )
    flat_orientation_l2 = RewTerm(func=base_mdp.flat_orientation_l2, weight=0.0)
    dof_pos_limits = RewTerm(func=base_mdp.joint_pos_limits, weight=0.0)

    def __post_init__(self) -> None:
        # -- 2. how it handles each mandatory terrain challenge: one RewTerm per checkpoint
        # (see module docstring) -- added here rather than as class-body fields since
        # RewardManager discovers terms from `self.cfg.__dict__` (instance attributes, see
        # isaaclab.managers.manager_base.ManagerBase._prepare_terms), the same pattern
        # terrain_scene_cfg.py's __post_init__ already relies on for its procedural grids.
        for name, term in _checkpoint_terms().items():
            setattr(self, name, term)
