"""Actor (onboard-realistic) and critic (privileged) observation groups.

Actor: relative target pose (from the robot's own odometry), base velocities, previous
high-level action, and a real LiDAR range scan (MultiMeshRayCaster against this env's own
walls/door/props -- see sensors.py) -- everything an onboard Go2 could plausibly know.

Critic: actor obs + exact robot/door/target poses in world frame -- privileged
information a real onboard policy wouldn't have, only usable because training is
in simulation (asymmetric actor-critic).

An RGB camera + CNN-actor variant is opt-in (VisionObsCfg below, wired in by
DoorNavVisionEnvCfg in door_nav_env_cfg.py) rather than part of the default groups: it
needs `--enable_cameras` and materially raises per-step cost, so it shouldn't tax the
default MLP/recurrent training runs.
"""

from __future__ import annotations

import torch

from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.envs import mdp as base_mdp
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils.configclass import configclass
from isaaclab.utils.noise import UniformNoiseCfg as Unoise

from rl.isaac_lab.door_geometry import target_pose_w
from rl.isaac_lab.robot_state import robot_xy_yaw as _robot_xy_yaw
from rl.isaac_lab.sensors import DEPTH_DATA_TYPE, LIDAR_MAX_RANGE


def lidar_ranges(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Real LiDAR range scan: distance from the sensor to each ray's hit point."""
    sensor = env.scene.sensors["lidar"]
    hits = sensor.data.ray_hits_w.torch
    origin = sensor.data.pos_w.torch.unsqueeze(1)
    dist = torch.linalg.norm(hits - origin, dim=-1)
    return torch.nan_to_num(dist, nan=LIDAR_MAX_RANGE, posinf=LIDAR_MAX_RANGE).clamp(max=LIDAR_MAX_RANGE)


def target_relative_xy_b(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Target position in the robot's body frame (dx, dy)."""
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


def robot_pose_w(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Privileged: exact (x, y, yaw) of the robot in world frame."""
    pos_w, _, yaw = _robot_xy_yaw(env)
    return torch.cat([pos_w, yaw.unsqueeze(-1)], dim=-1)


def door_pose_and_target_w(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Privileged: (door_x, door_y, target_x, target_y, target_yaw) in world frame."""
    from rl.isaac_lab.door_geometry import door_pose_w

    door_xy, _ = door_pose_w(env.scene.env_origins)
    target_xy, target_yaw = target_pose_w(env.scene.env_origins)
    return torch.cat([door_xy, target_xy, target_yaw.unsqueeze(-1)], dim=-1)


@configclass
class ObservationsCfg:
    @configclass
    class ActorCfg(ObsGroup):
        target_relative_xy_b = ObsTerm(func=target_relative_xy_b, noise=Unoise(n_min=-0.02, n_max=0.02))
        target_distance = ObsTerm(func=target_distance, noise=Unoise(n_min=-0.02, n_max=0.02))
        target_heading_error = ObsTerm(func=target_heading_error_sincos)
        base_lin_vel = ObsTerm(func=base_mdp.base_lin_vel, noise=Unoise(n_min=-0.05, n_max=0.05))
        base_ang_vel = ObsTerm(func=base_mdp.base_ang_vel, noise=Unoise(n_min=-0.05, n_max=0.05))
        last_action = ObsTerm(func=base_mdp.last_action)
        lidar_ranges = ObsTerm(
            func=lidar_ranges, noise=Unoise(n_min=-0.02, n_max=0.02), clip=(0.0, LIDAR_MAX_RANGE)
        )

        def __post_init__(self):
            self.enable_corruption = True
            self.concatenate_terms = True

    @configclass
    class CriticCfg(ObsGroup):
        # privileged critic sees everything the actor sees, noise-free, plus exact poses
        target_relative_xy_b = ObsTerm(func=target_relative_xy_b)
        target_distance = ObsTerm(func=target_distance)
        target_heading_error = ObsTerm(func=target_heading_error_sincos)
        base_lin_vel = ObsTerm(func=base_mdp.base_lin_vel)
        base_ang_vel = ObsTerm(func=base_mdp.base_ang_vel)
        last_action = ObsTerm(func=base_mdp.last_action)
        lidar_ranges = ObsTerm(func=lidar_ranges, clip=(0.0, LIDAR_MAX_RANGE))
        robot_pose_w = ObsTerm(func=robot_pose_w)
        door_and_target_w = ObsTerm(func=door_pose_and_target_w)

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    actor: ActorCfg = ActorCfg()
    critic: CriticCfg = CriticCfg()


def rgbd_image_chw(env: ManagerBasedRLEnv) -> torch.Tensor:
    """RGB+depth camera image as one (N, 4, H, W) tensor -- base_mdp.image returns Isaac
    Sim's native channel-last (N, H, W, C); RSL-RL's CNNModel expects PyTorch's
    channel-first conv convention, so this permutes rather than relying on the model to
    auto-detect layout. RGB and depth are combined into a single 4-channel tensor here
    (not two separate obs terms) so the CNN sees one RGBD input, matching the project's
    own onboard camera (sensor_manager.py) capturing both from the same sensor."""
    rgb = base_mdp.image(env, sensor_cfg=SceneEntityCfg("camera"), data_type="rgb")
    depth = base_mdp.image(env, sensor_cfg=SceneEntityCfg("camera"), data_type=DEPTH_DATA_TYPE)
    if depth.dim() == 3:
        depth = depth.unsqueeze(-1)
    rgbd = torch.cat([rgb, depth], dim=-1)
    return rgbd.permute(0, 3, 1, 2)


@configclass
class VisionObsCfg(ObsGroup):
    """Opt-in RGB+depth camera group -- kept unconcatenated (image shape preserved) since it
    feeds RSL-RL's CNNModel directly, not the flat MLP trunk. Spliced onto ObservationsCfg by
    DoorNavVisionEnvCfg.__post_init__ (see door_nav_env_cfg.py), not part of the default groups."""

    rgbd = ObsTerm(func=rgbd_image_chw)

    def __post_init__(self):
        self.enable_corruption = False
        # True, not False: with a single term, concatenate_terms just torch.cat()s a
        # one-element list along the last dim -- a no-op that keeps the (N,H,W,C) image
        # shape intact. concatenate_terms=False instead wraps it in a nested TensorDict
        # keyed by term name, which RSL-RL's CNNModel doesn't unwrap (it expects
        # obs["vision"] to already be the raw image tensor).
        self.concatenate_terms = True


def depth_image_chw(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Depth-only camera image as one (N, 1, H, W) tensor, channel-first (see
    rgbd_image_chw for why). Depth-only rather than RGB+depth: RGB carries a much larger
    sim-to-real domain gap (lighting/texture) than depth, and the vision-based
    legged-locomotion literature consistently perceives terrain/obstacles via depth (or a
    depth-derived elevation/height-scan representation), not raw RGB, feeding the
    low-level joint-control policy -- see obstacle_observations.py's docstring for the
    sources this was checked against."""
    depth = base_mdp.image(env, sensor_cfg=SceneEntityCfg("camera"), data_type=DEPTH_DATA_TYPE)
    if depth.dim() == 3:
        depth = depth.unsqueeze(-1)
    return depth.permute(0, 3, 1, 2)


@configclass
class DepthObsCfg(ObsGroup):
    """Opt-in depth-only camera group -- see depth_image_chw for why depth rather than
    RGB+depth. Same unconcatenated/concatenate_terms=True reasoning as VisionObsCfg."""

    depth = ObsTerm(func=depth_image_chw)

    def __post_init__(self):
        self.enable_corruption = False
        self.concatenate_terms = True
