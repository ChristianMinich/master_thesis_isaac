"""TerrainCourseEnvCfg: Go2 direct joint-actuator control across a single mandatory
sequential indoor terrain course (see terrain_geometry.py's module docstring for the full
ten-segment layout: wood -> carpet -> tile -> rubber -> threshold -> beam -> uneven ->
rough -> step+platform -> ramp climb -> metal -> goal).

Same action space as obstacle_course_env_cfg.py (raw 12 joint-position targets, scale=0.25,
matching Isaac Lab's own validated Go2 rough-terrain config) and the same decimation/control
rate -- this task is the same "learn locomotion from scratch over/around real ground
challenges" problem, just built around *terrain/surface* variety (the thesis's actual ask)
rather than that task's slalom-and-barrier obstacle set. No camera/vision and no
teacher-student distillation split here: unlike obstacle_course's task, this course's goal
is a fixed, always-known stand-off pose at the end of a straight corridor (see
terrain_observations.py's docstring), so there's no hidden-target perception problem
forcing a two-stage pipeline -- a single-stage asymmetric-actor-critic PPO run
(TerrainCoursePPORunnerCfg in agents/rsl_rl_ppo_cfg.py) is the right complexity level.
"""

from __future__ import annotations

from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.envs import mdp as base_mdp
from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.sim import SimulationCfg
from isaaclab.utils.configclass import configclass

from rl.isaac_lab.terrain_events import TerrainCourseEventsCfg
from rl.isaac_lab.terrain_observations import TerrainObservationsCfg
from rl.isaac_lab.terrain_rewards import TerrainRewardsCfg
from rl.isaac_lab.terrain_scene_cfg import TerrainCourseSceneCfg
from rl.isaac_lab.terrain_terminations import TerrainTerminationsCfg

DECIMATION = 4  # 200 Hz physics / 4 == 50 Hz control, matching Isaac Lab's own Go2 configs


@configclass
class ActionsCfg:
    joint_pos: base_mdp.JointPositionActionCfg = base_mdp.JointPositionActionCfg(
        asset_name="robot", joint_names=[".*"], scale=0.25, use_default_offset=True
    )


@configclass
class CurriculumCfg:
    """Same soft-start-then-ramp collision/fall curriculum as obstacle_course_env_cfg.py
    (see its docstring, pillar 4) -- a from-scratch joint-control policy needs room to fall
    while it's still learning to cross the course at all."""

    stronger_collision_penalty = CurrTerm(
        func=base_mdp.modify_reward_weight,
        params={"term_name": "collision_penalty", "weight": -400.0, "num_steps": 5_000_000},
    )
    stronger_fall_penalty = CurrTerm(
        func=base_mdp.modify_reward_weight,
        params={"term_name": "fall_penalty", "weight": -100.0, "num_steps": 5_000_000},
    )


@configclass
class TerrainCourseEnvCfg(ManagerBasedRLEnvCfg):
    # num_envs kept well below door_nav's 1024: this course's ~60 static colliders/env
    # (walls/pads/threshold/beam/42 uneven+rough grid cells/ramps/platforms/goal wall) is
    # far more per-env geometry than obstacle_course's ~13 (its own reason for capping at
    # 256), so this task caps at the same value for the same reason -- broadphase/build
    # cost scales with total prim count (num_envs x per-env prims), not physics alone.
    scene: TerrainCourseSceneCfg = TerrainCourseSceneCfg(num_envs=256, env_spacing=22.0, replicate_physics=True)
    actions: ActionsCfg = ActionsCfg()
    observations: TerrainObservationsCfg = TerrainObservationsCfg()
    events: TerrainCourseEventsCfg = TerrainCourseEventsCfg()
    rewards: TerrainRewardsCfg = TerrainRewardsCfg()
    terminations: TerrainTerminationsCfg = TerrainTerminationsCfg()
    curriculum: CurriculumCfg = CurriculumCfg()

    sim: SimulationCfg = SimulationCfg(dt=1.0 / 200.0, render_interval=DECIMATION)

    def __post_init__(self) -> None:
        self.decimation = DECIMATION
        # ~18m corridor, ten mandatory challenges, learned from scratch -- needs more time
        # per episode than door_nav's 15s or even obstacle_course's 20s.
        self.episode_length_s = 30.0


class TerrainCourseEnvCfg_PLAY(TerrainCourseEnvCfg):
    """Smaller/deterministic variant for evaluate.py."""

    def __post_init__(self) -> None:
        super().__post_init__()
        self.scene.num_envs = 16
        self.scene.env_spacing = 22.0
        self.observations.actor.enable_corruption = False
        self.events.push_robot = None
