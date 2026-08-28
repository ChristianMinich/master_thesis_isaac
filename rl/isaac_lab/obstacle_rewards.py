"""Reward terms for the obstacle-course task, organized around four explicit pillars:

1. **Proximity to the door** -- `door_proximity` (dense exp(-distance/std), the whole
   corridor's length wide so it has a real gradient from spawn all the way to the door,
   not just near it) + `progress_to_target` (reward for reducing distance since the last
   step, so standing at a so-so distance forever isn't as good as one that's still
   closing) + a small `orientation_towards_door` term (facing the door matters too, since
   `is_success` requires final yaw alignment, not just position) + `velocity_towards_target`,
   added after the first two from-scratch teacher runs both converged to a robot that never
   walks at all (see its own docstring below for the diagnosis -- door_proximity/
   progress_to_target reward *having ended up* closer, which turns out to be too weak a
   signal to induce a gait via PPO's per-step exploration; this term, copied from Isaac
   Lab's own validated Go2 rough-terrain config's `track_lin_vel_xy_exp`, rewards *currently
   moving toward the target at a plausible walking speed*, which is the actual missing
   ingredient).
2. **How he handles the obstacles** -- `obstacle_checkpoint_bonus`: a one-time bonus the
   first time the robot's local y-position clears each obstacle in turn (past the slalom,
   past the step-over barrier, past the ramp climb -- see obstacle_geometry.py's
   CHECKPOINT_* constants). This is a direct, unambiguous "did it get past this obstacle"
   signal, independent of how close to the door that leaves it. `feet_air_time` (see its own
   docstring below) also belongs here in practice even though it lives in the locomotion-
   regularization group: once `velocity_towards_target` got the teacher walking, it still
   walked straight into the 15cm step-over barrier and stopped there -- identically, across
   1500 further training iterations -- because its normal-terrain gait doesn't lift its feet
   high/long enough to clear it. Weighted 100x higher than Isaac Lab's own Go2 rough-terrain
   value (which is tuned for gentle uneven terrain, not a discrete solid obstacle) to make
   foot clearance itself a first-class incentive.
3. **Speed** -- `time_penalty` (a small constant cost every step, so idling is never free)
   + `speed_bonus` (paid only alongside `success_bonus`, scaled by how much episode time
   was left when it arrived -- arriving immediately is worth close to the full bonus,
   arriving in the last step is worth close to nothing).
4. **Collision avoidance** -- `collision_penalty` is the single largest-magnitude term of
   any kind in this reward once fully ramped in (-400, vs. success_bonus's +200) -- a
   collision step's total reward is always strongly negative no matter how well the
   episode otherwise went. `fall_penalty` stays separate and smaller: falling over isn't
   the same failure as crashing into an obstacle/wall.

   Both start *soft* here (-50 / -20) and are ramped to their full -400 / -100 magnitude by
   `obstacle_course_env_cfg.CurriculumCfg` after 5M steps. Unlike door_nav_env_cfg's task
   (a pretrained flat-terrain policy already knows how to walk; the RL policy only issues
   velocity commands to it), this task's policy outputs raw joint targets and has to learn
   locomotion from scratch -- an early, still-learning policy falls/stumbles as a normal
   part of that, and a door_nav-strength penalty applied from step 0 made "never move" the
   locally-optimal way to dodge that unavoidable early cost (observed directly: a first
   1500-iteration run converged to mean_path_length ~0.3m over a ~19s episode, 0/512 eval
   successes -- the policy learned to stand near spawn and passively collect
   `door_proximity` rather than traverse the course). Softening the early penalty lets it
   actually attempt the walk; the curriculum still tightens to the same final magnitude
   once it has something to lose.

Locomotion regularization (lin_vel_z_l2/ang_vel_xy_l2/dof_torques_l2/dof_acc_l2/
action_rate_l2) is unchanged from the previous version -- see that version's docstring /
isaac_lab_rl_pipeline.md memory for why those specific values. `feet_air_time` lives in
this group too but is *not* unchanged -- see pillar 2 and its own docstring below.
`stability_near_target` is kept at a modest weight purely to support the velocity part of
`is_success`'s criteria (arriving fast and then not stopping would never actually
register as a success); it isn't one of the four pillars above, just plumbing for one.
`final_positioning` (the old multiplicative pos*yaw term) is removed -- `door_proximity` +
`orientation_towards_door` now cover that ground as two separate, individually-tunable
terms instead of one coupled one.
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

from rl.isaac_lab.obstacle_geometry import (
    CHECKPOINT_BARRIER_Y,
    CHECKPOINT_BONUS,
    CHECKPOINT_RAMP_Y,
    CHECKPOINT_SLALOM_Y,
    target_pose_w,
)
from rl.isaac_lab.obstacle_terminations import is_collision, is_fall, is_success
from rl.isaac_lab.obstacle_terminations import pos_error as _pos_error_fn
from rl.isaac_lab.obstacle_terminations import yaw_error as _yaw_error_fn
from rl.isaac_lab.robot_state import robot_xy_yaw


def _pose_error(env: ManagerBasedRLEnv) -> tuple[torch.Tensor, torch.Tensor]:
    return _pos_error_fn(env), _yaw_error_fn(env)


# -- 1. proximity to the door --


def door_proximity(env: ManagerBasedRLEnv, std: float = 3.0) -> torch.Tensor:
    """Dense exp(-distance/std) reward -- std is generous (comparable to the corridor's
    12m length) so this has a real, non-vanishing gradient from spawn all the way to the
    door, not just a bump right at the goal (contrast the old final_positioning's std=0.5,
    which only mattered in the last half-meter)."""
    pos_error, _ = _pose_error(env)
    return torch.exp(-pos_error / std)


class progress_to_target(ManagerTermBase):
    """Positive reward for reducing distance to the target since the previous step
    (stateful: needs the previous step's distance, see door_nav rewards.py's identical
    term for why this is a ManagerTermBase rather than a plain function)."""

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


def orientation_towards_door(env: ManagerBasedRLEnv) -> torch.Tensor:
    _, yaw_error = _pose_error(env)
    return torch.cos(yaw_error)


DESIRED_WALK_SPEED = 1.0  # m/s -- a plausible Go2 trot speed, not "as fast as possible"
LIN_VEL_TRACKING_STD = 0.5  # same std (sqrt(0.25)) Isaac Lab's own Go2 config uses


def velocity_towards_target(env: ManagerBasedRLEnv) -> torch.Tensor:
    """exp(-||v_actual - v_desired||^2/std^2), same shape as Isaac Lab's own Go2
    rough-terrain config's `track_lin_vel_xy_exp` (weight 1.5 there; see
    IsaacLab/source/isaaclab_tasks/.../locomotion/velocity/config/go2/rough_env_cfg.py) --
    that task gets its desired velocity from a randomly sampled command; this task has no
    command manager, so `v_desired` is built each step as "walk at DESIRED_WALK_SPEED
    straight at the target," tapered down to the remaining distance once inside
    DESIRED_WALK_SPEED meters so it doesn't fight `stability_near_target`'s "now stop" job.

    Added after diagnosing why two from-scratch teacher runs (one with -400/-100
    collision/fall penalties, one with -50/-20) both converged to a robot that stands
    rigidly in one pose for the entire episode (confirmed via a direct rollout: confident,
    non-degenerate actions -- |action| ~1.49, std ~1.93 -- yet |joint_vel| and |lin_vel_xy|
    both decay to ~0 by step 30 and stay there). `door_proximity`/`progress_to_target` only
    pay off once the robot has *already* ended up closer; they don't reward the act of
    moving itself, so nothing in the original reward differentiated "walking slowly" from
    "standing still" on any single step -- exactly the ingredient `track_lin_vel_xy_exp`
    supplies in Isaac Lab's own from-scratch Go2 locomotion config, which this task's
    reward was otherwise modeled on (same lin_vel_z_l2/ang_vel_xy_l2/dof_torques_l2/
    dof_acc_l2/action_rate_l2/feet_air_time weights) but had omitted.
    """
    pos_w, _, yaw = robot_xy_yaw(env)
    target_xy, _ = target_pose_w(env.scene.env_origins)

    to_target_w = target_xy - pos_w
    dist = torch.linalg.norm(to_target_w, dim=-1)
    direction_w = to_target_w / dist.clamp(min=1e-6).unsqueeze(-1)
    speed = torch.clamp(dist, max=DESIRED_WALK_SPEED)

    cos_yaw, sin_yaw = torch.cos(yaw), torch.sin(yaw)
    # world -> body frame (yaw-only rotation; root_lin_vel_b is likewise yaw-frame xy)
    dir_b_x = cos_yaw * direction_w[:, 0] + sin_yaw * direction_w[:, 1]
    dir_b_y = -sin_yaw * direction_w[:, 0] + cos_yaw * direction_w[:, 1]
    v_desired_b = torch.stack([dir_b_x, dir_b_y], dim=-1) * speed.unsqueeze(-1)

    robot = env.scene["robot"]
    v_actual_b = robot.data.root_lin_vel_b.torch[:, :2]
    lin_vel_error = torch.sum(torch.square(v_desired_b - v_actual_b), dim=-1)
    return torch.exp(-lin_vel_error / LIN_VEL_TRACKING_STD**2)


def stability_near_target(env: ManagerBasedRLEnv, near_radius: float = 0.6) -> torch.Tensor:
    """Supports is_success's velocity criterion -- not one of the four requested reward
    pillars itself, just what makes "arrived quickly" actually able to register as
    "arrived" rather than blowing past the stand-off pose."""
    pos_error, _ = _pose_error(env)
    robot = env.scene["robot"]
    lin_speed = torch.linalg.norm(robot.data.root_lin_vel_b.torch[:, :2], dim=-1)
    ang_speed = robot.data.root_ang_vel_b.torch[:, 2].abs()
    near = pos_error < near_radius
    return torch.where(near, -(lin_speed + ang_speed), torch.zeros_like(pos_error))


# -- 2. how he handles the obstacles --


class obstacle_checkpoint_bonus(ManagerTermBase):
    """One-time bonus the first time the robot's local y-position clears each obstacle in
    turn (slalom, then step-over barrier, then ramp climb) -- a direct "did it get past
    this obstacle" signal, independent of `door_proximity`'s pure distance-to-goal.
    Per-env awarded-flags reset every episode."""

    _THRESHOLDS = (CHECKPOINT_SLALOM_Y, CHECKPOINT_BARRIER_Y, CHECKPOINT_RAMP_Y)

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRLEnv) -> None:
        super().__init__(cfg, env)
        self._awarded = torch.zeros(env.num_envs, len(self._THRESHOLDS), dtype=torch.bool, device=env.device)

    def reset(self, env_ids: torch.Tensor | None = None) -> None:
        if env_ids is None:
            self._awarded[:] = False
        else:
            self._awarded[env_ids] = False

    def __call__(self, env: ManagerBasedRLEnv) -> torch.Tensor:
        _, pos_local, _ = robot_xy_yaw(env)
        pos_local_y = pos_local[:, 1]
        reward = torch.zeros(env.num_envs, device=env.device)
        for i, threshold in enumerate(self._THRESHOLDS):
            newly_cleared = (pos_local_y > threshold) & ~self._awarded[:, i]
            reward += newly_cleared.float() * CHECKPOINT_BONUS
            self._awarded[:, i] |= newly_cleared
        return reward


# -- 3. speed --


def time_penalty(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Constant per-step cost, so idling anywhere (including safely standing still) is
    never free -- the direct counter to the "stand still forever" local optimum found in
    the first training run of this task."""
    return torch.ones(env.num_envs, device=env.device)


def speed_bonus(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Paid only on the step success first fires, scaled by the fraction of episode time
    still remaining -- arriving immediately is worth close to the full weight, arriving in
    the episode's last step is worth close to nothing."""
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
    """Reward long steps (see the previous version's docstring for how this differs from
    Isaac Lab's own velocity-command-gated version -- unchanged here).

    Weighted much higher than Isaac Lab's own Go2 rough-terrain config (0.01 there, see
    rough_env_cfg.py) -- that value is tuned for a natural gait rhythm on gently uneven
    terrain, not for clearing a discrete solid obstacle. Diagnosed directly: a teacher that
    had otherwise learned to walk (confirmed via velocity_towards_target, path_length ~4m)
    still walked straight into the step-over barrier (15cm) and stopped there, identically,
    for 1500 further training iterations -- i.e. its normal-terrain gait's foot clearance
    just isn't high enough, and more training time alone doesn't change that. A stronger
    per-step-air-time incentive is the direct lever for "lift the foot higher/longer," not
    a hyperparameter this task happens to share with a different-terrain reference config.
    """
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    first_contact = contact_sensor.compute_first_contact(env.step_dt).torch[:, sensor_cfg.body_ids]
    last_air_time = contact_sensor.data.last_air_time.torch[:, sensor_cfg.body_ids]
    return torch.sum((last_air_time - threshold) * first_contact, dim=1)


@configclass
class ObstacleRewardsCfg:
    # -- 1. proximity to the door --
    door_proximity = RewTerm(func=door_proximity, weight=3.0)
    progress_to_target = RewTerm(func=progress_to_target, weight=2.0)
    orientation_towards_door = RewTerm(func=orientation_towards_door, weight=0.3)
    velocity_towards_target = RewTerm(func=velocity_towards_target, weight=1.5)
    stability_near_target = RewTerm(func=stability_near_target, weight=1.0)

    # -- 2. how he handles the obstacles --
    obstacle_checkpoint_bonus = RewTerm(func=obstacle_checkpoint_bonus, weight=1.0)

    # -- 3. speed --
    time_penalty = RewTerm(func=time_penalty, weight=-0.02)
    speed_bonus = RewTerm(func=speed_bonus, weight=100.0)

    # -- terminal outcomes --
    success_bonus = RewTerm(func=success_bonus, weight=200.0)
    timeout_penalty = RewTerm(func=timeout_penalty, weight=-5.0)

    # -- 4. collision avoidance: soft start, ramped to -400/-100 by CurriculumCfg (see
    # module docstring pillar 4 for why -- a from-scratch locomotion policy needs room to
    # fall while learning to walk, not a door_nav-strength penalty from step 0) --
    collision_penalty = RewTerm(func=collision_penalty, weight=-50.0)
    fall_penalty = RewTerm(func=fall_penalty, weight=-20.0)

    # -- locomotion regularization (unchanged from the previous version) --
    lin_vel_z_l2 = RewTerm(func=base_mdp.lin_vel_z_l2, weight=-2.0)
    ang_vel_xy_l2 = RewTerm(func=base_mdp.ang_vel_xy_l2, weight=-0.05)
    dof_torques_l2 = RewTerm(func=base_mdp.joint_torques_l2, weight=-1.0e-5)
    dof_acc_l2 = RewTerm(func=base_mdp.joint_acc_l2, weight=-2.5e-7)
    action_rate_l2 = RewTerm(func=base_mdp.action_rate_l2, weight=-0.01)
    feet_air_time = RewTerm(
        func=feet_air_time,
        weight=1.0,  # 100x Isaac Lab's rough-terrain value -- see feet_air_time()'s docstring
        params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_foot"), "threshold": 0.5},
    )
    flat_orientation_l2 = RewTerm(func=base_mdp.flat_orientation_l2, weight=0.0)
    dof_pos_limits = RewTerm(func=base_mdp.joint_pos_limits, weight=0.0)
