"""ObstacleCourseEnvCfg: Go2 direct joint-actuator control task.

The RL policy outputs 12 joint position targets itself (isaaclab.envs.mdp.
JointPositionActionCfg, offset from the articulation's default pose, scale=0.25 -- the same
value Isaac Lab's own validated Go2 rough-terrain config uses, see IsaacLab/source/
isaaclab_tasks_experimental/.../locomotion/velocity/config/go2/rough_env_cfg.py) instead of
issuing [vx, vy, wz] commands to the pretrained flat-terrain policy door_nav_env_cfg.py's
task uses (actions.py's Go2VelocityCommandAction). That task's "movement" is entirely the
pretrained policy's; this task actually trains locomotion -- standing, walking, and
climbing over/around real obstacles (obstacle_scene_cfg.py's slalom, step-over barrier, and
ramp climb) -- from scratch, with reaching the door as the navigational objective layered
on top (same stand-off-pose reward shape door_nav_env_cfg.py uses, just retargeted to
obstacle_geometry.py's longer corridor).

decimation=4 at sim.dt=1/200 (50 Hz control) matches Isaac Lab's own Go2 locomotion configs
exactly -- there's no separate low-level/high-level split here (contrast door_nav_env_cfg's
LOW_LEVEL_DECIMATION * HIGH_LEVEL_STEPS_PER_LOW_LEVEL), since the PPO policy's actions *are*
the joint targets, applied directly every control step.

The RGB+depth camera is on for this task (unlike door_nav's opt-in --vision): once the
actor/student's observations stopped including the door's privileged position (see
obstacle_observations.py), the camera + LiDAR are the only way it can perceive the door/
obstacles at all. Rendering N cameras is materially more expensive than pure physics, so
num_envs defaults much lower than door_nav's 1024 -- matches DoorNavVisionEnvCfg's own cap
for the same reason.

Trained in **two stages** (see agents/rsl_rl_ppo_cfg.py's `ObstacleCourseTeacherPPORunnerCfg`/
`ObstacleCourseDistillationRunnerCfg`, and train.py's --stage flag) -- matching how the
vision-based legged-locomotion literature actually solves this (privileged teacher, then
distill a realistic-sensors-only student), rather than training the realistic student
directly with PPO from scratch:

  1. **Teacher** (`ObstacleCourseTeacherEnvCfg`, below): a privileged MLP policy trained
     with plain PPO on the `critic` observation group (full ground-truth state) -- no
     camera, no rendering, fast. This is the *only* place ground-truth state is allowed to
     directly drive actions; nothing here is deployed.
  2. **Distillation** (`ObstacleCourseEnvCfg`): a CNN+MLP student, seeing only the
     deployment-real observations (RGB+depth camera + LiDAR + proprioception, see
     obstacle_observations.py's `ActorCfg`), trained to imitate the frozen teacher's
     actions via RSL-RL's `Distillation` algorithm while acting in the same environment.
     This is the policy that actually gets deployed/evaluated.
"""

from __future__ import annotations

from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.envs import mdp as base_mdp
from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.sim import SimulationCfg
from isaaclab.utils.configclass import configclass

from rl.isaac_lab.obstacle_events import ObstacleEventsCfg
from rl.isaac_lab.obstacle_observations import ObstacleObservationsCfg
from rl.isaac_lab.obstacle_rewards import ObstacleRewardsCfg
from rl.isaac_lab.obstacle_scene_cfg import ObstacleCourseSceneCfg
from rl.isaac_lab.obstacle_terminations import ObstacleTerminationsCfg
from rl.isaac_lab.sensors import build_camera_cfg

DECIMATION = 4  # 200 Hz physics / 4 == 50 Hz control, matching Isaac Lab's own Go2 configs


@configclass
class ActionsCfg:
    joint_pos: base_mdp.JointPositionActionCfg = base_mdp.JointPositionActionCfg(
        asset_name="robot", joint_names=[".*"], scale=0.25, use_default_offset=True
    )


@configclass
class CurriculumCfg:
    """Once the robot has learned to traverse the course at all, tighten the safety penalty
    from its soft starting value (ObstacleRewardsCfg.collision_penalty/fall_penalty
    -50/-20) up to its full, door_nav-matching magnitude -400/-100 -- same horizon
    door_nav_env_cfg.py's curriculum uses, but ramping *up to* rather than *past*
    door_nav's magnitude, since this task's policy is learning from-scratch joint control
    and needs room to fall while it does (see obstacle_rewards.py's module docstring,
    pillar 4, for the run that showed why starting at door_nav's full penalty backfires)."""

    stronger_collision_penalty = CurrTerm(
        func=base_mdp.modify_reward_weight,
        params={"term_name": "collision_penalty", "weight": -400.0, "num_steps": 5_000_000},
    )
    stronger_fall_penalty = CurrTerm(
        func=base_mdp.modify_reward_weight,
        params={"term_name": "fall_penalty", "weight": -100.0, "num_steps": 5_000_000},
    )


@configclass
class ObstacleCourseEnvCfg(ManagerBasedRLEnvCfg):
    scene: ObstacleCourseSceneCfg = ObstacleCourseSceneCfg(num_envs=256, env_spacing=16.0, replicate_physics=True)
    actions: ActionsCfg = ActionsCfg()
    observations: ObstacleObservationsCfg = ObstacleObservationsCfg()
    events: ObstacleEventsCfg = ObstacleEventsCfg()
    rewards: ObstacleRewardsCfg = ObstacleRewardsCfg()
    terminations: ObstacleTerminationsCfg = ObstacleTerminationsCfg()
    curriculum: CurriculumCfg = CurriculumCfg()

    sim: SimulationCfg = SimulationCfg(dt=1.0 / 200.0, render_interval=DECIMATION)

    def __post_init__(self) -> None:
        self.decimation = DECIMATION
        # Longer than door_nav_env_cfg's 15s: ~12m of corridor plus three obstacles to
        # actually locomote over/around, learned from scratch, needs more time per episode.
        self.episode_length_s = 20.0
        self.scene.camera = build_camera_cfg()


class ObstacleCourseEnvCfg_PLAY(ObstacleCourseEnvCfg):
    """Smaller/deterministic variant for evaluate.py."""

    def __post_init__(self) -> None:
        super().__post_init__()
        self.scene.num_envs = 9
        self.scene.env_spacing = 16.0
        self.observations.actor.enable_corruption = False
        self.events.push_robot = None


class ObstacleCourseTeacherEnvCfg(ObstacleCourseEnvCfg):
    """Stage 1: no camera at all (not just unused -- removed, so nothing renders and stage
    1 stays as cheap as door_nav's plain-physics training). Pair with
    `ObstacleCourseTeacherPPORunnerCfg`, whose obs_groups point the actor at `critic`
    (privileged) rather than `actor`/`vision`."""

    def __post_init__(self) -> None:
        super().__post_init__()
        self.scene.camera = None
        self.observations.vision = None
        self.scene.num_envs = 1024  # no rendering cost -- can afford door_nav's larger default again


class ObstacleCourseTeacherEnvCfg_PLAY(ObstacleCourseTeacherEnvCfg):
    """Smaller/deterministic variant for evaluate.py --stage teacher."""

    def __post_init__(self) -> None:
        super().__post_init__()
        self.scene.num_envs = 25
        self.scene.env_spacing = 16.0
        self.observations.actor.enable_corruption = False
        self.events.push_robot = None
