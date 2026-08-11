"""Reset randomization + light domain randomization.

Robot spawn position/orientation is randomized uniformly inside the garage bay
(with wall clearance); the door itself is static (see door_geometry.py). Mass and
push randomization reuse isaaclab.envs.mdp's existing event terms rather than
reimplementing domain randomization.
"""

from __future__ import annotations

from isaaclab.envs import mdp as base_mdp
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils.configclass import configclass

from rl.isaac_lab.door_geometry import GARAGE_HALF_X, GARAGE_HALF_Y
from rl.isaac_lab.props import apply_prop_collision
from rl.isaac_lab.visuals import color_static_geometry

SPAWN_WALL_CLEARANCE = 0.6


@configclass
class EventsCfg:
    # -- one-time scene fixups (visual_material/collision can't be set declaratively for these
    # prims in this Kit build -- see props.py and visuals.py for why) --
    color_static_geometry = EventTerm(func=color_static_geometry, mode="startup")
    apply_prop_collision = EventTerm(func=apply_prop_collision, mode="startup")

    reset_robot_pose = EventTerm(
        func=base_mdp.reset_root_state_uniform,
        mode="reset",
        params={
            "pose_range": {
                "x": (-(GARAGE_HALF_X - SPAWN_WALL_CLEARANCE), GARAGE_HALF_X - SPAWN_WALL_CLEARANCE),
                "y": (-(GARAGE_HALF_Y - SPAWN_WALL_CLEARANCE), GARAGE_HALF_Y - SPAWN_WALL_CLEARANCE),
                "yaw": (-3.14159, 3.14159),
            },
            "velocity_range": {
                "x": (0.0, 0.0),
                "y": (0.0, 0.0),
                "z": (0.0, 0.0),
                "roll": (0.0, 0.0),
                "pitch": (0.0, 0.0),
                "yaw": (0.0, 0.0),
            },
        },
    )

    # -- domain randomization (disable by dropping/None-ing these in a curriculum stage if desired) --
    randomize_base_mass = EventTerm(
        func=base_mdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="base"),
            "mass_distribution_params": (0.85, 1.15),
            "operation": "scale",
        },
    )
    push_robot = EventTerm(
        func=base_mdp.push_by_setting_velocity,
        mode="interval",
        interval_range_s=(4.0, 8.0),
        params={"velocity_range": {"x": (-0.3, 0.3), "y": (-0.3, 0.3)}},
    )
