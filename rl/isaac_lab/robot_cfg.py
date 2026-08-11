"""Go2 articulation config for the door-navigation task.

Uses isaaclab_assets.UNITREE_GO2_CFG's own Isaac-Lab-authored Go2 USD, NOT the Mujoco
Menagerie asset isaac_unitree_starter/robots/go2/go2_controller.py spawns. Switched from
the Mujoco Menagerie asset after confirming empirically that it has nested RigidBodyAPIs
without proper USD xform-reset boundaries: PhysX logs "missing xformstack reset when
child of another enabled rigid body" and Isaac Lab's Articulation class resolves zero
joints from it ("Available strings: []"). The standalone PolicyController path
(isaacsim.robot.policy.examples) tolerates this; Isaac Lab's stricter Articulation
parsing does not.

UNITREE_GO2_CFG uses the identical DCMotor gains/defaults/action_scale as the project's
trained checkpoint's own physx_env.yaml (effort_limit=23.5, velocity_limit=30.0,
stiffness=25.0, damping=0.5, same joint_pos defaults, action_scale=0.25 -- see
actions.py), which is why this swap is expected to be joint-order compatible; verified
empirically in the headless smoke test before trusting it for training (see PROJECT
notes / conversation for how this was checked).
"""

from __future__ import annotations

import isaaclab.sim as sim_utils
from isaaclab.actuators import DCMotorCfg
from isaaclab.assets import ArticulationCfg
from isaaclab.utils.assets import ISAACLAB_NUCLEUS_DIR

GO2_USD_PATH = f"{ISAACLAB_NUCLEUS_DIR}/Robots/Unitree/Go2/go2.usd"


def build_go2_articulation_cfg(prim_path: str = "{ENV_REGEX_NS}/Robot") -> ArticulationCfg:
    return ArticulationCfg(
        prim_path=prim_path,
        spawn=sim_utils.UsdFileCfg(
            usd_path=GO2_USD_PATH,
            activate_contact_sensors=True,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                disable_gravity=False,
                retain_accelerations=False,
                linear_damping=0.0,
                angular_damping=0.0,
                max_linear_velocity=1000.0,
                max_angular_velocity=1000.0,
                max_depenetration_velocity=1.0,
            ),
            articulation_props=sim_utils.ArticulationRootPropertiesCfg(
                enabled_self_collisions=False, solver_position_iteration_count=4, solver_velocity_iteration_count=0
            ),
        ),
        init_state=ArticulationCfg.InitialStateCfg(
            pos=(0.0, 0.0, 0.4),
            joint_pos={
                ".*L_hip_joint": 0.1,
                ".*R_hip_joint": -0.1,
                "F[L,R]_thigh_joint": 0.8,
                "R[L,R]_thigh_joint": 1.0,
                ".*_calf_joint": -1.5,
            },
            joint_vel={".*": 0.0},
        ),
        soft_joint_pos_limit_factor=0.9,
        actuators={
            "base_legs": DCMotorCfg(
                joint_names_expr=[".*_hip_joint", ".*_thigh_joint", ".*_calf_joint"],
                effort_limit=23.5,
                saturation_effort=23.5,
                velocity_limit=30.0,
                stiffness=25.0,
                damping=0.5,
                friction=0.0,
            ),
        },
    )
