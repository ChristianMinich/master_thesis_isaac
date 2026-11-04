"""THE env config (SPEC.md §5): `go2_obstacle_v1`.

Subclasses `LocomotionVelocityRoughEnvCfg` (§5.1 -- do not fork it) and swaps in this
project's terrain (§5.2), observation groups (§5.3), actions (§5.4), rewards (§5.5),
events (§5.6), and curriculum (§5.7). The robot asset and its actuator params come
straight from `isaaclab_assets.robots.unitree.UNITREE_GO2_CFG` at the pinned Isaac Lab
commit (§2, §5.4) -- not the project's own `rl/isaac_lab/robot_cfg.py` asset, which was
built around a Mujoco-Menagerie substitute for the door_nav/obstacle_course/
terrain_course tasks (see that module's docstring) and predates this env's requirement
to read stiffness/damping/effort_limit straight from the shipped Go2 config.
"""

from __future__ import annotations

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.envs import mdp as base_mdp
from isaaclab.managers import CommandTermCfg as CommandTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg, RayCasterCfg, TiledCameraCfg, patterns
from isaaclab.utils.configclass import configclass

try:
    from isaaclab_tasks.manager_based.locomotion.velocity.velocity_env_cfg import (
        LocomotionVelocityRoughEnvCfg,
    )
except ImportError:  # pragma: no cover - only importable under Isaac Sim's runtime
    from isaaclab.envs import ManagerBasedRLEnvCfg as LocomotionVelocityRoughEnvCfg

from isaaclab_assets.robots.unitree import UNITREE_GO2_CFG

from go2_paradigms.env.curriculum import Go2ObstacleCurriculumCfg
from go2_paradigms.env.events import DelayedJointPositionActionCfg, Go2ObstacleEventsCfg
from go2_paradigms.env.observations import Go2ObstacleDepthObservationsCfg, Go2ObstacleObservationsCfg
from go2_paradigms.env.rewards import Go2ObstacleRewardsCfg, reward_config_hash
from go2_paradigms.env.terrain import TRAIN_TERRAINS, build_terrain_importer_cfg

DECIMATION = 4  # 200 Hz physics / 4 = 50 Hz control (§5.1)
EPISODE_LENGTH_S = 20.0
DEPTH_IMAGE_WIDTH = 87
DEPTH_IMAGE_HEIGHT = 58


def actuator_metadata() -> dict[str, float]:
    """stiffness/damping/effort_limit/saturation_effort read straight off the pinned
    UNITREE_GO2_CFG -- MUST be logged into every run's metadata.json (§5.4): these
    dominate sim-to-real more than any RL hyperparameter."""
    actuator = UNITREE_GO2_CFG.actuators["base_legs"]
    return {
        "stiffness": actuator.stiffness,
        "damping": actuator.damping,
        "effort_limit": actuator.effort_limit,
        "saturation_effort": getattr(actuator, "saturation_effort", actuator.effort_limit),
    }


@configclass
class ActionsCfg:
    joint_pos: DelayedJointPositionActionCfg = DelayedJointPositionActionCfg(
        asset_name="robot",
        joint_names=[".*"],
        scale=0.25,
        use_default_offset=True,
        clip={".*": (-100.0, 100.0)},
    )


@configclass
class CommandsCfg:
    base_velocity: CommandTerm = base_mdp.UniformVelocityCommandCfg(
        asset_name="robot",
        resampling_time_range=(10.0, 10.0),
        rel_standing_envs=0.02,
        rel_heading_envs=1.0,
        heading_command=True,
        heading_control_stiffness=0.5,
        debug_vis=False,
        ranges=base_mdp.UniformVelocityCommandCfg.Ranges(
            lin_vel_x=(-1.0, 1.0), lin_vel_y=(-0.5, 0.5), ang_vel_z=(-1.0, 1.0), heading=(-3.14, 3.14)
        ),
    )


@configclass
class TerminationsCfg:
    time_out = DoneTerm(func=base_mdp.time_out, time_out=True)
    base_contact = DoneTerm(
        func=base_mdp.illegal_contact,
        params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names="base"), "threshold": 1.0},
    )


def _height_scanner_cfg() -> RayCasterCfg:
    return RayCasterCfg(
        prim_path="{ENV_REGEX_NS}/Robot/base",
        offset=RayCasterCfg.OffsetCfg(pos=(0.0, 0.0, 20.0)),
        # attach_yaw_only=True is the pre-rename spelling; this pinned isaaclab uses
        # ray_alignment (confirmed by introspecting RayCasterCfg's real fields) --
        # "yaw" is the equivalent (matches rl/isaac_lab/sensors.py's own LiDAR usage).
        ray_alignment="yaw",
        pattern_cfg=patterns.GridPatternCfg(resolution=0.1, size=(1.6, 1.0)),
        mesh_prim_paths=["/World/ground"],
        debug_vis=False,
    )


def _depth_camera_cfg() -> TiledCameraCfg:
    return TiledCameraCfg(
        prim_path="{ENV_REGEX_NS}/Robot/base/front_cam",
        offset=TiledCameraCfg.OffsetCfg(pos=(0.28, 0.0, 0.10), rot=(0.5, -0.5, 0.5, -0.5), convention="opengl"),
        data_types=["distance_to_image_plane"],
        spawn=sim_utils.PinholeCameraCfg(
            focal_length=12.0, horizontal_aperture=20.955, clipping_range=(0.05, 20.0)
        ),
        width=DEPTH_IMAGE_WIDTH,
        height=DEPTH_IMAGE_HEIGHT,
    )


@configclass
class Go2ObstacleSceneCfg(InteractiveSceneCfg):
    """No depth camera by default -- A2 (depth arm) is the only run-matrix entry that
    needs it, and it's capped at 512 envs specifically because rendering throughput
    collapses at higher counts (§15), so it shouldn't tax every other arm. Use
    `Go2ObstacleDepthSceneCfg` for A2 instead of a boolean flag field here: Isaac Lab's
    `InteractiveScene._add_entities_from_cfg` iterates every cfg attribute and raises
    "Unknown asset config type" on anything that isn't a recognized asset/sensor cfg --
    confirmed by actually building a live env against a `bool` field during this pass --
    so a plain flag can't live on this class at all, only a subclass that adds a real
    sensor cfg."""

    terrain = build_terrain_importer_cfg(TRAIN_TERRAINS)
    robot: ArticulationCfg = UNITREE_GO2_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
    height_scanner = _height_scanner_cfg()
    contact_forces = ContactSensorCfg(prim_path="{ENV_REGEX_NS}/Robot/.*", history_length=3, track_air_time=True)
    sky_light = AssetBaseCfg(
        prim_path="/World/skyLight", spawn=sim_utils.DomeLightCfg(intensity=1000.0, color=(0.9, 0.9, 0.95))
    )


@configclass
class Go2ObstacleDepthSceneCfg(Go2ObstacleSceneCfg):
    """A2 only: adds the depth camera (§10: 512 envs, not 4096)."""

    depth_camera = _depth_camera_cfg()


@configclass
class Go2ObstacleEnvCfg(LocomotionVelocityRoughEnvCfg):
    """`go2_obstacle_v1` -- SPEC.md §5's canonical env, run-matrix entries A0-A4/B0/C0/C1
    all subscribe to this same manager, differing only in which observation group they
    read (§0 rule 1)."""

    scene: Go2ObstacleSceneCfg = Go2ObstacleSceneCfg(num_envs=4096, env_spacing=2.5, replicate_physics=True)
    observations: Go2ObstacleObservationsCfg = Go2ObstacleObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    commands: CommandsCfg = CommandsCfg()
    rewards: Go2ObstacleRewardsCfg = Go2ObstacleRewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    events: Go2ObstacleEventsCfg = Go2ObstacleEventsCfg()
    curriculum: Go2ObstacleCurriculumCfg = Go2ObstacleCurriculumCfg()

    sim: sim_utils.SimulationCfg = sim_utils.SimulationCfg(dt=1.0 / 200.0, render_interval=DECIMATION)

    def __post_init__(self) -> None:
        super().__post_init__()
        self.decimation = DECIMATION
        self.episode_length_s = EPISODE_LENGTH_S
        self.reward_config_hash = reward_config_hash(self.rewards)


@configclass
class Go2ObstacleDepthEnvCfg(Go2ObstacleEnvCfg):
    """A2 (§10: PPO, depth actor input, 512 envs -- rendering throughput collapses at
    the default 4096, §15)."""

    scene: Go2ObstacleDepthSceneCfg = Go2ObstacleDepthSceneCfg(num_envs=512, env_spacing=2.5, replicate_physics=True)
    observations: Go2ObstacleDepthObservationsCfg = Go2ObstacleDepthObservationsCfg()


class Go2ObstacleEnvCfg_PLAY(Go2ObstacleEnvCfg):
    """Deterministic, uncorrupted variant for eval/play -- enable_corruption=False on
    every policy_* group and no push events (§8.2's "deterministic (mean) actions,
    enable_corruption=False" convention)."""

    def __post_init__(self) -> None:
        super().__post_init__()
        self.scene.num_envs = 64
        # policy_depth only exists on Go2ObstacleDepthObservationsCfg (A2) -- guard
        # with getattr rather than assuming every policy_* group is always present.
        for group_name in ("policy_blind", "policy_scan", "policy_depth"):
            group = getattr(self.observations, group_name, None)
            if group is not None:
                group.enable_corruption = False
        self.events.push_robot = None
