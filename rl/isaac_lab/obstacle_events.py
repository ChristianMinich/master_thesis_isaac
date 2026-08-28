"""Reset randomization for the obstacle-course task.

Robot spawns in the clear zone behind the slalom (obstacle_geometry.SPAWN_Y_MIN/MAX), not
anywhere in the corridor -- every episode must actually traverse the obstacles to reach the
door. Initial heading is randomized only narrowly around facing the door: this task trains
locomotion entirely from scratch (no pretrained low-level policy keeping it upright/steering,
unlike door_nav_env_cfg's task), so starting roughly pointed the right way keeps the initial
"learn to stand and walk at all" problem tractable; door_nav's full +-pi spawn-yaw
randomization is appropriate there only because a pretrained policy already handles heading
control.

Joint reset uses a narrow scale range around the nominal default pose (matching Isaac Lab's
own Go2 rough-terrain config, which also avoids combining large joint randomization with an
already-hard from-scratch standing problem) rather than door_nav's fixed (no leg
randomization at all, since door_nav's legs are the pretrained policy's business, not the
PPO agent's).
"""

from __future__ import annotations

import math

from isaaclab.envs import mdp as base_mdp
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils.configclass import configclass

from rl.isaac_lab.obstacle_geometry import CORRIDOR_HALF_X, SPAWN_Y_MAX, SPAWN_Y_MIN
from rl.isaac_lab.visuals import color_obstacle_course_geometry

SPAWN_WALL_CLEARANCE = 0.5
INITIAL_YAW_RANGE = 0.4  # +/- radians around facing the door (+y, yaw = +pi/2)


@configclass
class ObstacleEventsCfg:
    # -- one-time scene fixup: color the door/walls/obstacles distinctly (see visuals.py) --
    # -- so the RGB camera actually has something to key on, not just uniform gray boxes --
    color_static_geometry = EventTerm(func=color_obstacle_course_geometry, mode="startup")

    reset_robot_pose = EventTerm(
        func=base_mdp.reset_root_state_uniform,
        mode="reset",
        params={
            "pose_range": {
                "x": (-(CORRIDOR_HALF_X - SPAWN_WALL_CLEARANCE), CORRIDOR_HALF_X - SPAWN_WALL_CLEARANCE),
                "y": (SPAWN_Y_MIN, SPAWN_Y_MAX),
                "yaw": (math.pi / 2 - INITIAL_YAW_RANGE, math.pi / 2 + INITIAL_YAW_RANGE),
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

    reset_robot_joints = EventTerm(
        func=base_mdp.reset_joints_by_scale,
        mode="reset",
        params={"position_range": (0.95, 1.05), "velocity_range": (0.0, 0.0)},
    )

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
        interval_range_s=(6.0, 10.0),
        params={"velocity_range": {"x": (-0.2, 0.2), "y": (-0.2, 0.2)}},
    )
