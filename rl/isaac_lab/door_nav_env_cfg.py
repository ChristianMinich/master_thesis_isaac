"""Top-level ManagerBasedRLEnvCfg: Go2 door-approach-and-stand task.

sim.dt and the low-level decimation match the project's existing PHYSICS_DT (200 Hz,
see isaac_unitree_starter/app_config.py) and the pretrained locomotion checkpoint's own
50 Hz control rate; the outer (PPO) decimation runs the high-level policy at 10 Hz.
"""

from __future__ import annotations

from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.envs import mdp as base_mdp
from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.sim import SimulationCfg
from isaaclab.utils.configclass import configclass

from rl.isaac_lab.actions import Go2VelocityCommandActionCfg, default_go2_policy_path
from rl.isaac_lab.events import EventsCfg
from rl.isaac_lab.observations import ObservationsCfg, VisionObsCfg
from rl.isaac_lab.rewards import RewardsCfg
from rl.isaac_lab.scene_cfg import DoorNavSceneCfg
from rl.isaac_lab.sensors import build_camera_cfg
from rl.isaac_lab.terminations import TerminationsCfg

LOW_LEVEL_DECIMATION = 4  # physics steps per low-level policy inference (200 Hz / 4 = 50 Hz)
HIGH_LEVEL_STEPS_PER_LOW_LEVEL = 5  # PPO command rate = 50 Hz / 5 = 10 Hz


@configclass
class ActionsCfg:
    go2_velocity_command: Go2VelocityCommandActionCfg = Go2VelocityCommandActionCfg(
        policy_path="",  # resolved in DoorNavEnvCfg.__post_init__, once get_assets_root_path() is safe to call
        low_level_decimation=LOW_LEVEL_DECIMATION,
    )


@configclass
class CurriculumCfg:
    """Optional: once the robot has learned to approach the door at all, tighten the safety penalty."""

    stronger_collision_penalty = CurrTerm(
        func=base_mdp.modify_reward_weight,
        params={"term_name": "collision_penalty", "weight": -250.0, "num_steps": 5_000_000},
    )
    stronger_fall_penalty = CurrTerm(
        func=base_mdp.modify_reward_weight,
        params={"term_name": "fall_penalty", "weight": -180.0, "num_steps": 5_000_000},
    )


@configclass
class DoorNavEnvCfg(ManagerBasedRLEnvCfg):
    scene: DoorNavSceneCfg = DoorNavSceneCfg(num_envs=1024, env_spacing=12.0, replicate_physics=True)
    actions: ActionsCfg = ActionsCfg()
    observations: ObservationsCfg = ObservationsCfg()
    events: EventsCfg = EventsCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    curriculum: CurriculumCfg = CurriculumCfg()

    sim: SimulationCfg = SimulationCfg(dt=1.0 / 200.0, render_interval=LOW_LEVEL_DECIMATION)

    def __post_init__(self) -> None:
        self.decimation = LOW_LEVEL_DECIMATION * HIGH_LEVEL_STEPS_PER_LOW_LEVEL
        self.episode_length_s = 15.0
        self.actions.go2_velocity_command.policy_path = default_go2_policy_path()


class DoorNavEnvCfg_PLAY(DoorNavEnvCfg):
    """Smaller/deterministic variant for evaluate.py."""

    def __post_init__(self) -> None:
        super().__post_init__()
        self.scene.num_envs = 25
        self.scene.env_spacing = 12.0
        self.observations.actor.enable_corruption = False
        self.events.push_robot = None


class DoorNavVisionEnvCfg(DoorNavEnvCfg):
    """Adds the RGB camera + a "vision" observation group on top of DoorNavEnvCfg. Needs
    AppLauncher's --enable_cameras; pair with DoorNavVisionPPORunnerCfg (CNN actor) in
    agents/rsl_rl_ppo_cfg.py. Rendering N cameras is materially more expensive than pure
    physics, so use fewer envs than the MLP/recurrent default."""

    def __post_init__(self) -> None:
        super().__post_init__()
        self.scene.camera = build_camera_cfg()
        self.observations.vision = VisionObsCfg()
        self.scene.num_envs = min(self.scene.num_envs, 256)


class DoorNavVisionEnvCfg_PLAY(DoorNavVisionEnvCfg):
    def __post_init__(self) -> None:
        super().__post_init__()
        self.scene.num_envs = 9
        self.scene.env_spacing = 12.0
        self.observations.actor.enable_corruption = False
        self.events.push_robot = None
