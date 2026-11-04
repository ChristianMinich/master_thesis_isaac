"""Actor/critic observation groups for the terrain-course task.

Unlike obstacle_observations.py's task (where the goal is a *door whose position must be
perceived*, forcing vision + a teacher-student split), this task's goal is a fixed stand-off
pose at the end of a single known corridor -- functionally the same "walk toward a
known-in-advance target" problem door_nav_env_cfg's observations.py already solves for a
pretrained low-level policy, just now for a policy that also has to learn locomotion (joint
control) from scratch, matching obstacle_course_env_cfg's action space. Relative target
position/heading is therefore included directly in the actor group here (as observations.py's
ObservationsCfg already does for door_nav) rather than withheld the way
obstacle_observations.py withholds the door's position -- there's no hidden-target
perception problem to train around in a straight, always-known corridor.

`base_lin_vel` is likewise included directly (unlike obstacle_observations.py's actor,
which drops it as unrealistic for a real onboard Go2 without a state estimator) --
matching Isaac Lab's own validated Go2 rough-terrain config, which this task's *action
space and locomotion reward shape* are otherwise modeled on (see obstacle_rewards.py's
velocity_towards_target docstring): that config assumes base_lin_vel is available (from a
state estimator in deployment), and training a from-scratch direct-joint-control policy is
already hard enough without also solving the harder "no velocity feedback at all" problem
obstacle_course's separate teacher/student split exists to handle for its *vision*, not
its base velocity.
"""

from __future__ import annotations

import torch

from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.envs import mdp as base_mdp
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.utils.configclass import configclass
from isaaclab.utils.noise import UniformNoiseCfg as Unoise

from rl.isaac_lab.observations import lidar_ranges, robot_pose_w
from rl.isaac_lab.robot_state import robot_xy_yaw as _robot_xy_yaw
from rl.isaac_lab.sensors import LIDAR_MAX_RANGE
from rl.isaac_lab.terrain_geometry import target_pose_w


def target_relative_xy_b(env: ManagerBasedRLEnv) -> torch.Tensor:
    pos_w, _, yaw = _robot_xy_yaw(env)
    target_xy, _ = target_pose_w(env.scene.env_origins)
    rel_w = target_xy - pos_w
    cos_y, sin_y = torch.cos(yaw), torch.sin(yaw)
    rel_b_x = rel_w[:, 0] * cos_y + rel_w[:, 1] * sin_y
    rel_b_y = -rel_w[:, 0] * sin_y + rel_w[:, 1] * cos_y
    return torch.stack([rel_b_x, rel_b_y], dim=-1)


def target_distance(env: ManagerBasedRLEnv) -> torch.Tensor:
    pos_w, _, _ = _robot_xy_yaw(env)
    target_xy, _ = target_pose_w(env.scene.env_origins)
    return torch.linalg.norm(target_xy - pos_w, dim=-1, keepdim=True)


def target_heading_error_sincos(env: ManagerBasedRLEnv) -> torch.Tensor:
    _, _, yaw = _robot_xy_yaw(env)
    _, target_yaw = target_pose_w(env.scene.env_origins)
    err = torch.atan2(torch.sin(yaw - target_yaw), torch.cos(yaw - target_yaw))
    return torch.stack([torch.sin(err), torch.cos(err)], dim=-1)


@configclass
class TerrainObservationsCfg:
    @configclass
    class ActorCfg(ObsGroup):
        target_relative_xy_b = ObsTerm(func=target_relative_xy_b, noise=Unoise(n_min=-0.02, n_max=0.02))
        target_distance = ObsTerm(func=target_distance, noise=Unoise(n_min=-0.02, n_max=0.02))
        target_heading_error = ObsTerm(func=target_heading_error_sincos)
        base_lin_vel = ObsTerm(func=base_mdp.base_lin_vel, noise=Unoise(n_min=-0.05, n_max=0.05))
        base_ang_vel = ObsTerm(func=base_mdp.base_ang_vel, noise=Unoise(n_min=-0.2, n_max=0.2))
        projected_gravity = ObsTerm(func=base_mdp.projected_gravity, noise=Unoise(n_min=-0.05, n_max=0.05))
        joint_pos = ObsTerm(func=base_mdp.joint_pos_rel, noise=Unoise(n_min=-0.01, n_max=0.01))
        joint_vel = ObsTerm(func=base_mdp.joint_vel_rel, noise=Unoise(n_min=-1.5, n_max=1.5))
        last_action = ObsTerm(func=base_mdp.last_action)
        lidar_ranges = ObsTerm(
            func=lidar_ranges, noise=Unoise(n_min=-0.02, n_max=0.02), clip=(0.0, LIDAR_MAX_RANGE)
        )

        def __post_init__(self):
            self.enable_corruption = True
            self.concatenate_terms = True

    @configclass
    class CriticCfg(ObsGroup):
        target_relative_xy_b = ObsTerm(func=target_relative_xy_b)
        target_distance = ObsTerm(func=target_distance)
        target_heading_error = ObsTerm(func=target_heading_error_sincos)
        base_lin_vel = ObsTerm(func=base_mdp.base_lin_vel)
        base_ang_vel = ObsTerm(func=base_mdp.base_ang_vel)
        projected_gravity = ObsTerm(func=base_mdp.projected_gravity)
        joint_pos = ObsTerm(func=base_mdp.joint_pos_rel)
        joint_vel = ObsTerm(func=base_mdp.joint_vel_rel)
        last_action = ObsTerm(func=base_mdp.last_action)
        lidar_ranges = ObsTerm(func=lidar_ranges, clip=(0.0, LIDAR_MAX_RANGE))
        robot_pose_w = ObsTerm(func=robot_pose_w)

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    actor: ActorCfg = ActorCfg()
    critic: CriticCfg = CriticCfg()
