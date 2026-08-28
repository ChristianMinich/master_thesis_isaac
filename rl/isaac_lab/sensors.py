"""Real LiDAR (MultiMeshRayCaster) and camera (TiledCamera) sensor configs.

Ray-casts against the cloned wall/furniture/obstacle meshes for a real range scan, and
mounts the RGB+depth camera and LiDAR at the *exact*
same mount point/optics/annotators as the project's real onboard sensors
(robots/go2/sensor_manager.py) -- so this task's "onboard" perception matches
isaac_unitree_starter's and perception_dataset's everywhere the robot is actually used,
not a separately-guessed camera. The constants below are copied rather than imported
because sensor_manager.py isn't meant to be imported outside isaac_unitree_starter (it does
`enable_extension(...)` and other side effects at module import time, and its own imports
assume that package's directory is on sys.path); values are kept intentionally identical
and commented as such so they can't silently drift.

Vision is opt-in (see door_nav_env_cfg.DoorNavVisionEnvCfg) since it needs
`--enable_cameras` and materially raises per-step cost, so it shouldn't tax the default
MLP/recurrent training runs.
"""

from __future__ import annotations

import isaaclab.sim as sim_utils
from isaaclab.sensors import TiledCameraCfg
from isaaclab.sensors.ray_caster import MultiMeshRayCasterCfg, patterns

from rl.isaac_lab.props import OBSTACLE_BOX_NAME, PROP_LAYOUT

LIDAR_NUM_HORIZONTAL_RAYS = 16
LIDAR_MAX_RANGE = 10.0
# Same local mount as sensor_manager.py's LIDAR_LOCAL_POSITION.
LIDAR_LOCAL_POSITION = (0.0, 0.0, 0.15)

_PROP_NAME_ALTERNATION = "|".join([name for name, _, _ in PROP_LAYOUT] + [OBSTACLE_BOX_NAME])

# Default ray-cast targets: door_nav_env_cfg's room (walls/door/furniture/obstacle box).
# obstacle_course_env_cfg.py's longer corridor has different prop names (pillars/barrier/
# ramps, no referenced furniture), so it passes its own target_prim_exprs instead.
_DEFAULT_TARGET_PRIM_EXPRS: tuple[str, ...] = (
    "{ENV_REGEX_NS}/Wall.*",
    "{ENV_REGEX_NS}/Door",
    "{ENV_REGEX_NS}/(" + _PROP_NAME_ALTERNATION + ")",
)


def build_lidar_cfg(
    prim_path: str = "{ENV_REGEX_NS}/Robot/base",
    target_prim_exprs: tuple[str, ...] = _DEFAULT_TARGET_PRIM_EXPRS,
) -> MultiMeshRayCasterCfg:
    """Horizontal 360-degree scan against this env's own static geometry.

    All ray-cast targets use env-local regex patterns (via {ENV_REGEX_NS}) and
    track_mesh_transforms=False since the room geometry never moves after spawn --
    MultiMeshRayCaster (unlike the classic single-mesh RayCaster) resolves these
    per-environment rather than against one shared global mesh.
    """
    target = MultiMeshRayCasterCfg.RaycastTargetCfg
    return MultiMeshRayCasterCfg(
        prim_path=prim_path,
        offset=MultiMeshRayCasterCfg.OffsetCfg(pos=LIDAR_LOCAL_POSITION),
        ray_alignment="yaw",
        mesh_prim_paths=[target(prim_expr=expr, track_mesh_transforms=False) for expr in target_prim_exprs],
        pattern_cfg=patterns.LidarPatternCfg(
            channels=1,
            vertical_fov_range=(0.0, 0.0),
            horizontal_fov_range=(-180.0, 180.0),
            horizontal_res=360.0 / LIDAR_NUM_HORIZONTAL_RAYS,
        ),
        max_distance=LIDAR_MAX_RANGE,
        debug_vis=False,
    )


CAMERA_WIDTH = 64
CAMERA_HEIGHT = 64

# Identical to sensor_manager.py's CAMERA_LOCAL_POSITION/CAMERA_LOCAL_ORIENTATION_WXYZ,
# CAMERA_FOCAL_LENGTH, CAMERA_HORIZONTAL/VERTICAL_APERTURE, CAMERA_CLIPPING_RANGE.
CAMERA_LOCAL_POSITION = (0.32, 0.0, 0.06)
# sensor_manager.py expresses this wxyz in USD/Omniverse's own camera-native axes
# (forward = -Z_cam, up = +Y_cam) -- Isaac Lab's OffsetCfg convention="opengl" uses that
# same axis definition, so the quaternion carries over as-is, just reordered wxyz -> xyzw
# (a unit quaternion and its negation represent the same rotation, so the sign is immaterial).
_CAMERA_LOCAL_ORIENTATION_WXYZ = (-0.5, -0.5, 0.5, 0.5)
CAMERA_LOCAL_ORIENTATION_XYZW = (
    _CAMERA_LOCAL_ORIENTATION_WXYZ[1],
    _CAMERA_LOCAL_ORIENTATION_WXYZ[2],
    _CAMERA_LOCAL_ORIENTATION_WXYZ[3],
    _CAMERA_LOCAL_ORIENTATION_WXYZ[0],
)
CAMERA_FOCAL_LENGTH = 12.0
CAMERA_HORIZONTAL_APERTURE = 20.955
CAMERA_VERTICAL_APERTURE = 15.2908
CAMERA_CLIPPING_RANGE = (0.05, 50.0)

# sensor_manager.py's depth annotator name -- kept identical so "depth" means the same
# thing (same RTX distance convention) in isaac_unitree_starter and here.
DEPTH_DATA_TYPE = "distance_to_image_plane"


def build_camera_cfg(prim_path: str = "{ENV_REGEX_NS}/Robot/base/front_cam") -> TiledCameraCfg:
    """RGB+depth camera at the Go2's real onboard mount point (see module docstring)."""
    return TiledCameraCfg(
        prim_path=prim_path,
        offset=TiledCameraCfg.OffsetCfg(
            pos=CAMERA_LOCAL_POSITION, rot=CAMERA_LOCAL_ORIENTATION_XYZW, convention="opengl"
        ),
        data_types=["rgb", DEPTH_DATA_TYPE],
        spawn=sim_utils.PinholeCameraCfg(
            focal_length=CAMERA_FOCAL_LENGTH,
            horizontal_aperture=CAMERA_HORIZONTAL_APERTURE,
            vertical_aperture=CAMERA_VERTICAL_APERTURE,
            clipping_range=CAMERA_CLIPPING_RANGE,
        ),
        width=CAMERA_WIDTH,
        height=CAMERA_HEIGHT,
    )
