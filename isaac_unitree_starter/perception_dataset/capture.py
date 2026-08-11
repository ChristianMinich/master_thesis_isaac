"""Dataset-generation camera + Replicator render product.

Uses its own camera prim (not robots.go2.sensor_manager.SensorManager.camera)
mounted at the exact same nose position/orientation as the Go2's live onboard
RGB/depth sensor -- so dataset capture resolution/aperture can never perturb
the robot's own sensing pipeline used by live_viewer.py/data_logger.py, and
this module has no dependency on SensorManager beyond reusing its mount-point
constants.
"""

from __future__ import annotations

import numpy as np
import omni.replicator.core as rep
from isaacsim.sensors.experimental.rtx import RtxCamera

from robots.go2.sensor_manager import (
    CAMERA_CLIPPING_RANGE,
    CAMERA_FOCAL_LENGTH,
    CAMERA_LOCAL_ORIENTATION_WXYZ,
    CAMERA_LOCAL_POSITION,
)

DATASET_CAMERA_SUBPATH = "dataset_capture_camera"

# 640x640: Ultralytics YOLO's standard square training resolution.
DEFAULT_RESOLUTION = (640, 640)

# Square aperture (rather than the onboard sensor's 4:3 20.955x15.2908mm aperture)
# so a square render product doesn't vertically squash the same focal length's FOV.
DATASET_CAMERA_APERTURE = 20.955  # mm


def create_dataset_camera(base_link_path: str) -> RtxCamera:
    """Create a Replicator-only camera child prim at the Go2's onboard camera mount point."""
    camera = RtxCamera(
        f"{base_link_path}/{DATASET_CAMERA_SUBPATH}",
        tick_rate=30.0,
        translations=np.array(CAMERA_LOCAL_POSITION),
        orientations=np.array(CAMERA_LOCAL_ORIENTATION_WXYZ),
    )
    camera.camera.set_apertures(
        horizontal_apertures=[DATASET_CAMERA_APERTURE],
        vertical_apertures=[DATASET_CAMERA_APERTURE],
    )
    camera.camera.set_focal_lengths(CAMERA_FOCAL_LENGTH)
    camera.camera.set_clipping_ranges(*CAMERA_CLIPPING_RANGE)
    return camera


def build_render_product(camera_prim_path: str, resolution: tuple[int, int] = DEFAULT_RESOLUTION):
    """Create the Replicator render product SDG writers attach to."""
    return rep.create.render_product(str(camera_prim_path), resolution, name="go2_dataset_capture", force_new=True)
