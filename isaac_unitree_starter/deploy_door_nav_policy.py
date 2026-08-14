"""Deploy a trained rl/isaac_lab door-navigation policy in a new environment, driven by
the project's own Go2Robot (Go2Controller + SensorManager -- the exact same low-level
locomotion policy and onboard sensors main.py uses). Plain Isaac Sim, not Isaac Lab: the
exported policy (see rl/isaac_lab/evaluate.py's --checkpoint export) is a self-contained
torch.jit module needing nothing but torch to run.

The policy takes the same 30-dim observation it was trained on:
    [target_xy_b(2), target_distance(1), target_heading_error_sincos(2),
     base_lin_vel(3), base_ang_vel(3), last_action(3), lidar_ranges(16)]
Base velocities are read straight from the articulation's own physics state (same
computation Go2FlatTerrainPolicy._compute_observation already does for the low-level
policy), not the IMU -- that's what the high-level policy was trained on (ground-truth
body-frame velocity, not an IMU reading). The LiDAR ranges are binned from
SensorManager's real onboard LiDAR's point cloud (16 horizontal sectors, closest hit per
sector, horizontal range only) -- an approximation of the training-time ray pattern; not
an exact match, since the real sensor has no per-ray addressing like the raycast one used
in Isaac Lab training.

There's no procedural "door" in the new environment, so the target is a plain world-frame
pose you provide via --target_x/--target_y/--target_yaw -- point it at wherever in the
scene you want the robot to stand facing.
"""

from __future__ import annotations

from isaacsim import SimulationApp

import argparse
import math

parser = argparse.ArgumentParser(description="Deploy a trained door-nav policy with the real Go2 stack")
parser.add_argument("--policy", required=True, help="Path to an exported policy.pt (torch.jit) from evaluate.py")
parser.add_argument(
    "--environment",
    default="../assets/environment/kf121_final.usdc",
    help="USD/USDC environment to load (path relative to this file's directory, or absolute)",
)
## kf121_final.usdc is a large multi-story scan (its Y-up bounding box spans ~105m); the
## origin (0,0,0) is not on any floor. Defaults below are the centroid of the single
## densest (most likely floor) horizontal point-density band, found via a histogram of
## point Y-coordinates (see dev notes / conversation) -- not guessed. Multiple similar
## bands exist at other heights (other stories); override --spawn_z to reach them.
parser.add_argument("--spawn_x", type=float, default=13.45)
parser.add_argument("--spawn_y", type=float, default=-6.74)
parser.add_argument("--spawn_z", type=float, default=-14.15)
parser.add_argument("--target_x", type=float, default=15.45, help="World-frame target X (meters)")
parser.add_argument("--target_y", type=float, default=-6.74, help="World-frame target Y (meters)")
parser.add_argument(
    "--target_yaw", type=float, default=math.pi, help="World-frame target heading (radians); default faces spawn"
)
parser.add_argument("--headless", action="store_true")
parser.add_argument("--max_steps", type=int, default=None)
args, _unknown = parser.parse_known_args()

simulation_app = SimulationApp({"headless": args.headless})

import os  # noqa: E402

import numpy as np  # noqa: E402
import omni.timeline  # noqa: E402
import omni.usd  # noqa: E402
import warp as wp  # noqa: E402
from isaacsim.core.deprecation_manager import import_module  # noqa: E402
import isaacsim.core.experimental.utils.transform as transform_utils  # noqa: E402
from isaacsim.core.experimental.utils.stage import define_prim  # noqa: E402
from isaacsim.core.rendering_manager import RenderingManager  # noqa: E402
from isaacsim.core.simulation_manager import SimulationManager  # noqa: E402
from isaacsim.core.simulation_manager.impl.isaac_events import IsaacEvents  # noqa: E402
from pxr import Gf, UsdGeom, UsdLux, UsdPhysics  # noqa: E402

import app_config as config  # noqa: E402
from robots.go2.go2_robot import Go2Robot  # noqa: E402

torch = import_module("torch")

LIDAR_NUM_RAYS = 16
LIDAR_MAX_RANGE = 10.0
COMMAND_LB = torch.tensor([-1.0, -0.5, -1.5])
COMMAND_UB = torch.tensor([1.0, 0.5, 1.5])
# 200 Hz physics / 20 = 10 Hz high-level command rate, matching training
# (LOW_LEVEL_DECIMATION=4 * HIGH_LEVEL_STEPS_PER_LOW_LEVEL=5 in door_nav_env_cfg.py).
HIGH_LEVEL_DECIMATION = 20


def load_environment(usd_path: str) -> None:
    """Reference the scanned environment mesh with the corrective transform it needs:
    authored Y-up / centimeters, this project's stage is Z-up / meters.

    Referencing `@usd_path@</surface>` composes /surface's own properties/type (Mesh)
    directly onto the referencing prim -- it does NOT nest it as a child named "surface".
    So the prim we transform and apply collision to is /World/Environment itself, not
    /World/Environment/surface (that path never exists).
    """
    prim = define_prim("/World/Environment", "Mesh")
    prim.GetReferences().AddReference(usd_path, "/surface")
    xform = UsdGeom.Xformable(prim)
    xform.ClearXformOpOrder()
    xform.AddRotateXOp().Set(90.0)
    xform.AddScaleOp().Set(Gf.Vec3f(0.01, 0.01, 0.01))

    if not prim.HasAPI(UsdPhysics.CollisionAPI):
        UsdPhysics.CollisionAPI.Apply(prim)
    mesh_collision = UsdPhysics.MeshCollisionAPI.Apply(prim)
    # "sdf" (signed-distance-field): this scan is ~50M vertices, far too heavy to cook as
    # an exact triangle mesh ("none") in any reasonable time. SDF is PhysX's purpose-built
    # approximation for large, complex, static environment meshes like a photogrammetry
    # scan -- but even SDF cooking for a mesh this size did not complete within a normal
    # test run, so it's best-effort collision here (walls/furniture, once/if it finishes
    # cooking), not depended on -- see build_floor_cfg() for the real, immediate floor.
    mesh_collision.CreateApproximationAttr().Set("sdf")


def build_floor_collider(center_xyz: tuple[float, float, float], half_extent: float = 100.0) -> None:
    """A large flat invisible floor collider at the given height, sized generously around
    the deployment area -- a fast, reliable safety net so the robot has something to stand
    on immediately, independent of whether the scan mesh's own SDF collision has finished
    cooking (see load_environment). Same static-Cube-collider technique the project's own
    GarageScene/RoomScene use for their walls."""
    prim = define_prim("/World/Floor", "Cube")
    cube = UsdGeom.Cube(prim)
    cube.CreateSizeAttr(1.0)
    xform = UsdGeom.Xformable(cube)
    xform.ClearXformOpOrder()
    xform.AddTranslateOp().Set(Gf.Vec3d(center_xyz[0], center_xyz[1], center_xyz[2] - 0.1))
    xform.AddScaleOp().Set(Gf.Vec3f(2 * half_extent, 2 * half_extent, 0.2))
    UsdPhysics.CollisionAPI.Apply(cube.GetPrim())


def quat_wxyz_to_yaw(quat_wxyz: np.ndarray) -> float:
    w, x, y, z = (float(v) for v in quat_wxyz)
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def base_velocities_b(go2: Go2Robot) -> tuple[torch.Tensor, torch.Tensor]:
    """Body-frame (lin_vel, ang_vel), computed the same way
    Go2FlatTerrainPolicy._compute_observation does for the low-level policy."""
    robot = go2.controller.policy.robot
    lin_vel_i, ang_vel_i = robot.get_velocities()
    _, q_ib = robot.get_world_poses()
    r_ib = wp.to_torch(transform_utils.quaternion_to_rotation_matrix(q_ib))
    r_bi = r_ib.squeeze().t()
    lin_vel_b = (r_bi @ wp.to_torch(lin_vel_i).t()).squeeze()
    ang_vel_b = (r_bi @ wp.to_torch(ang_vel_i).t()).squeeze()
    return lin_vel_b, ang_vel_b


def lidar_ranges_16(go2: Go2Robot) -> torch.Tensor:
    """Bin the real onboard LiDAR's point cloud (local frame) into 16 horizontal sectors,
    closest hit per sector -- an approximation of the fixed-ray pattern used at training
    time (see module docstring)."""
    data = go2.sensors.read_lidar()
    points = data["points"]
    ranges = np.full(LIDAR_NUM_RAYS, LIDAR_MAX_RANGE, dtype=np.float32)
    if points.shape[0] > 0:
        azimuth = np.arctan2(points[:, 1], points[:, 0])
        horiz_range = np.linalg.norm(points[:, :2], axis=-1)
        bin_idx = np.floor((azimuth + math.pi) / (2.0 * math.pi) * LIDAR_NUM_RAYS).astype(int)
        bin_idx = np.clip(bin_idx, 0, LIDAR_NUM_RAYS - 1)
        for i in range(LIDAR_NUM_RAYS):
            sel = horiz_range[bin_idx == i]
            if sel.size > 0:
                ranges[i] = min(float(sel.min()), LIDAR_MAX_RANGE)
    return torch.from_numpy(ranges)


def build_observation(go2: Go2Robot, prev_action: torch.Tensor, target_xy: torch.Tensor, target_yaw: float) -> torch.Tensor:
    pos_w, quat_w = go2.controller.policy.robot.get_world_poses()
    pos_xy = torch.from_numpy(pos_w.numpy()[0, :2].astype(np.float32))
    yaw = quat_wxyz_to_yaw(quat_w.numpy()[0])

    rel_w = target_xy - pos_xy
    cos_y, sin_y = math.cos(yaw), math.sin(yaw)
    rel_b = torch.tensor([rel_w[0] * cos_y + rel_w[1] * sin_y, -rel_w[0] * sin_y + rel_w[1] * cos_y])
    distance = torch.linalg.norm(rel_w).unsqueeze(0)
    heading_err = math.atan2(math.sin(yaw - target_yaw), math.cos(yaw - target_yaw))
    heading_sincos = torch.tensor([math.sin(heading_err), math.cos(heading_err)])

    lin_vel_b, ang_vel_b = base_velocities_b(go2)
    lidar = lidar_ranges_16(go2)

    return torch.cat([rel_b, distance, heading_sincos, lin_vel_b.cpu(), ang_vel_b.cpu(), prev_action, lidar]).float()


def main() -> None:
    print(">>> [deploy] configuring SimulationManager", flush=True)
    SimulationManager.set_backend(config.PHYSICS_BACKEND)
    SimulationManager.set_physics_sim_device(config.PHYSICS_DEVICE)
    SimulationManager.set_physics_dt(config.PHYSICS_DT)
    RenderingManager.set_dt(config.RENDERING_DT)

    define_prim("/World/PhysicsScene", "PhysicsScene")

    # The scan has no light source of its own (unlike GarageScene/RoomScene, which each
    # add one) -- without this the viewport is just black.
    UsdLux.DomeLight.Define(omni.usd.get_context().get_stage(), "/World/skyLight").CreateIntensityAttr(1000.0)

    env_path = args.environment
    if not os.path.isabs(env_path):
        env_path = os.path.normpath(os.path.join(os.path.dirname(__file__), env_path))
    print(f">>> [deploy] loading environment: {env_path}", flush=True)
    load_environment(env_path)
    build_floor_collider((args.spawn_x, args.spawn_y, args.spawn_z - 0.5))

    print(">>> [deploy] spawning Go2Robot (same controller + sensors as main.py)", flush=True)
    go2 = Go2Robot(position=[args.spawn_x, args.spawn_y, args.spawn_z])

    print(f">>> [deploy] loading policy: {args.policy}", flush=True)
    policy = torch.jit.load(args.policy)
    policy.eval()

    target_xy = torch.tensor([args.target_x, args.target_y])
    target_yaw = args.target_yaw

    omni.usd.get_context().get_selection().clear_selected_prim_paths()

    command = torch.zeros(3)
    physics_step_count = 0

    def on_physics_step(dt: float, _context) -> None:
        nonlocal physics_step_count, command
        if go2.ready and physics_step_count % HIGH_LEVEL_DECIMATION == 0:
            obs = build_observation(go2, command, target_xy, target_yaw)
            with torch.no_grad():
                raw_action = policy(obs.unsqueeze(0)).squeeze(0)
            command = torch.clamp(raw_action, COMMAND_LB, COMMAND_UB)
        go2.on_physics_step(dt, command)
        physics_step_count += 1

    SimulationManager.register_callback(on_physics_step, IsaacEvents.POST_PHYSICS_STEP)

    omni.timeline.get_timeline_interface().play()
    simulation_app.update()
    print(">>> [deploy] entering main loop (Esc or Ctrl+C to exit)", flush=True)

    step = 0
    while simulation_app.is_running():
        simulation_app.update()
        if SimulationManager.is_simulating() and step % 50 == 0:
            pos_w, _ = go2.controller.policy.robot.get_world_poses()
            print(f">>> [deploy] step={step} pos={pos_w.numpy()[0]} command={command.tolist()}", flush=True)
        step += 1
        if args.max_steps is not None and step >= args.max_steps:
            break

    print(">>> [deploy] shutting down.", flush=True)
    simulation_app.close()


if __name__ == "__main__":
    try:
        main()
    except Exception:
        import traceback

        traceback.print_exc()
        simulation_app.close()
        raise
