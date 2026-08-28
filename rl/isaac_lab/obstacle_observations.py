"""Actor/critic observation groups for the obstacle-course task.

The **actor** ("student", in the teacher-student sense -- see below) is restricted to
what a *real, physically deployed* Go2 could actually know from its own onboard sensors --
nothing privileged, nothing that requires an external localization system or ground-truth
simulator state:

    joint_pos, joint_vel, last_action  -- joint encoders + the robot's own last command
    base_ang_vel                      -- IMU gyroscope
    projected_gravity                 -- IMU + an attitude/orientation estimator
    lidar_ranges                      -- the real onboard LiDAR (see sensors.py)
    vision (RGB+depth)                 -- the real onboard RGBD camera (see sensors.py)

Two things a previous version of this file had in the actor group are gone because they
are *not* real onboard signals, however convenient they are in simulation:

  - `base_lin_vel`: a real robot has no direct linear-velocity sensor -- a real
    deployment would need a state estimator (IMU + leg-odometry fusion) producing a noisy
    estimate, which this project doesn't implement, so it's honest to leave it out
    entirely rather than pretend the sim's perfect ground-truth version is available.
  - `target_relative_xy_b` / `target_distance` / `target_heading_error`: no sensor hands a
    real Go2 the door's world position. `vision` + `lidar_ranges` are the raw material for
    the *student* to learn to localize it itself -- but see below for why that learning
    should happen via distillation, not by training the student directly with PPO.

Vision is **RGB+depth**, not depth-only -- reconsidered after an initial depth-only cut
(matching the *blind-obstacle-traversal* literature: RMA, "Learning robust perceptive
locomotion", Extreme Parkour-style depth-image students) turned out to be the wrong
precedent for this task. That literature is about *terrain geometry* -- footholds, ramps,
gaps -- where color is genuinely irrelevant and RGB's lighting/texture sim-to-real domain
gap is pure downside. This task also has a *goal-finding* half (reach a specific door),
which is a different sub-problem -- closer to the ImageNav/ObjectNav line of work, where
the target is usually identified by appearance and RGB is standard. Concretely, this
scene's door is deliberately colored differently from the walls (`DOOR_COLOR` vs
`WALL_COLOR` in obstacle_geometry.py/visuals.py) -- a free, directly relevant visual cue
that depth-only would discard for no real benefit. Keeping RGB+depth is also consistent
with door_nav's own `--vision` variant, which already uses RGB+depth. The domain-gap risk
is real but mitigable (texture/lighting domain randomization during training), not a
reason to drop a channel the same physical sensor already provides for free.

**Teacher-student distillation, not direct PPO, is the intended way to train this actor.**
Direct PPO from raw pixels/LiDAR (what an earlier version of this file did) doesn't match
how the literature above actually solves this class of problem -- it's consistently:
(1) train a privileged "teacher" policy first (full ground-truth state, cheap and fast,
no rendering), then (2) distill a "student" that only sees the realistic sensors above
into imitating the teacher, acting in the same environment (RSL-RL's own
`DistillationRunner`/`Distillation` algorithm implements exactly this, and is already used
elsewhere in Isaac Lab -- see IsaacLab/.../locomotion/velocity/config/anymal_d/agents/
rsl_rl_distillation_cfg.py). This project's existing `critic` group (below) is *already*
exactly the right privileged input for that teacher -- no separate definition needed, see
agents/rsl_rl_ppo_cfg.py's `ObstacleCourseTeacherPPORunnerCfg`/
`ObstacleCourseDistillationRunnerCfg` and obstacle_course_env_cfg.py's
`ObstacleCourseTeacherEnvCfg` for the two-stage pipeline this now trains through.

None of this touches rewards.py/terminations.py -- reward computation (and the teacher's
observations) are always allowed to read privileged simulator state; only what the
*deployed student* observes has to be real. That's the same actor/critic asymmetry this
project already uses everywhere, just carried one step further into a second, explicit
training stage.

`lidar_ranges`/`robot_pose_w`/`VisionObsCfg` are generic (no room-geometry dependency), so
they're reused directly from observations.py; the two privileged target/door terms the
critic still needs read `obstacle_geometry`'s door instead of `door_geometry`'s, so those
are re-derived here (same shape as observations.py's -- see that module's docstring for why
this project prefers small documented duplication over a cross-task geometry parameter).
"""

from __future__ import annotations

import torch

from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.envs import mdp as base_mdp
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.utils.configclass import configclass
from isaaclab.utils.noise import UniformNoiseCfg as Unoise

from rl.isaac_lab.obstacle_geometry import target_pose_w
from rl.isaac_lab.observations import VisionObsCfg, lidar_ranges, robot_pose_w
from rl.isaac_lab.robot_state import robot_xy_yaw as _robot_xy_yaw
from rl.isaac_lab.sensors import LIDAR_MAX_RANGE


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


def door_pose_and_target_w(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Privileged: (door_x, door_y, target_x, target_y, target_yaw) in world frame."""
    from rl.isaac_lab.obstacle_geometry import door_pose_w

    door_xy, _ = door_pose_w(env.scene.env_origins)
    target_xy, target_yaw = target_pose_w(env.scene.env_origins)
    return torch.cat([door_xy, target_xy, target_yaw.unsqueeze(-1)], dim=-1)


@configclass
class ObstacleObservationsCfg:
    @configclass
    class ActorCfg(ObsGroup):
        """Everything a real, physically deployed Go2 could know from its own onboard
        sensors -- no privileged target/door position, no ground-truth linear velocity
        (see module docstring)."""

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
        base_lin_vel = ObsTerm(func=base_mdp.base_lin_vel)
        base_ang_vel = ObsTerm(func=base_mdp.base_ang_vel)
        projected_gravity = ObsTerm(func=base_mdp.projected_gravity)
        joint_pos = ObsTerm(func=base_mdp.joint_pos_rel)
        joint_vel = ObsTerm(func=base_mdp.joint_vel_rel)
        last_action = ObsTerm(func=base_mdp.last_action)
        target_relative_xy_b = ObsTerm(func=target_relative_xy_b)
        target_distance = ObsTerm(func=target_distance)
        target_heading_error = ObsTerm(func=target_heading_error_sincos)
        lidar_ranges = ObsTerm(func=lidar_ranges, clip=(0.0, LIDAR_MAX_RANGE))
        robot_pose_w = ObsTerm(func=robot_pose_w)
        door_and_target_w = ObsTerm(func=door_pose_and_target_w)

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    actor: ActorCfg = ActorCfg()
    critic: CriticCfg = CriticCfg()
    vision: VisionObsCfg = VisionObsCfg()
    """RGB+depth camera -- the real sensor the student has to use to actually find/approach
    the door, now that the actor no longer gets its position for free (see module
    docstring for why RGB+depth, not depth-only). Present on `ObstacleCourseEnvCfg` (used
    for the distillation stage and final deployment/eval) but not on
    `ObstacleCourseTeacherEnvCfg` (stage 1 doesn't render at all -- the teacher only ever
    sees `critic`). Requires
    AppLauncher's --enable_cameras (train.py/evaluate.py set it automatically for
    --task obstacle_course --stage distill)."""
