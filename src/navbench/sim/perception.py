"""Camera/LiDAR-grounded perception, replacing ground-truth target lookup.

Reuses `isaac_unitree_starter`'s already-built `SensorManager` (RGB+depth
camera, LiDAR, IMU, mounted rigidly on the Go2's base link) instead of
reimplementing sensor code -- see that module's own docstring. Requires
`isaac_unitree_starter` on `sys.path` (every `tests/navbench/manual_smoke/
run_*_smoke.py` script already adds it).

What this changes, and what it deliberately doesn't: the agent's own pose
(`FrozenGo2Locomotion.base_pose()`) is still read from the simulator's ground
truth, treated as proprioception/state estimation -- a real Go2's onboard
estimator is reasonably accurate over one short episode, so this is a
disclosed simplification, not full odometry-drift modeling (that's listed as
future work in PLAN_BENCHMARK.md). What's new is the *target*: an agent no
longer receives the target's pose directly. It only learns about the target
when the camera's actual rendered frame contains it -- via Replicator's
`bounding_box_2d_tight` annotator, keyed by the semantic labels
`scenes/objects.py` now applies to every target prim -- which respects the
camera's real field of view and occlusion. Ground-truth lookup never did.

Schema verified live against the installed Isaac Sim build (not guessed from
docs): `CameraSensor.get_data("bounding_box_2d_tight")` returns a structured
array with fields `(semanticId: u4, x_min/y_min/x_max/y_max: i4,
occlusionRatio: f4)` plus an `info["idToLabels"]` dict keyed by **integer**
`semanticId` -> `{"class": ..., "instance": ...}`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from navbench.domain.types import Pose

# NOTE: no `robots.go2.sensor_manager` import at module level, deliberately --
# that module calls `enable_extension(...)` at its own import time, which
# needs a running SimulationApp with isaac_unitree_starter on sys.path. Doing
# that import eagerly here would make every pure-Python consumer of this
# module's `SensorPerception` dataclass (e.g. agents/scripted_expert.py,
# imported by the no-Isaac-needed unit tests) require a live Isaac Sim
# session just to import. Deferred into `CameraTargetDetector.__init__`
# instead -- the same "import omni.* only where it's actually needed" pattern
# `sim/inspection_env.py` already uses.

MAX_OCCLUSION_RATIO = 0.8
"""A detection this occluded is treated as not visible -- matches the
intent of a real detector failing on a mostly-hidden object, not a literal
measurement of any specific real detector's occlusion tolerance."""


@dataclass(frozen=True)
class SensorPerception:
    """What the Go2 could actually know this tick, from its own sensors.

    ``target_bearing_rad``/``target_distance_m`` are only meaningful when
    ``target_visible`` is True (both are 0.0 otherwise, not fabricated).
    """

    self_pose: Pose
    target_visible: bool
    target_bearing_rad: float
    target_distance_m: float
    nearest_obstacle_m: float


class CameraTargetDetector:
    """Camera-grounded target detection for one Go2, built once per episode
    (mirrors `FrozenGo2Locomotion`'s per-episode construction -- a fresh
    detector on a fresh robot prim, not a singleton reused across episodes).
    """

    def __init__(self, base_link_path: str) -> None:
        from robots.go2.sensor_manager import (
            CAMERA_FOCAL_LENGTH,
            CAMERA_HORIZONTAL_APERTURE,
            CAMERA_WIDTH,
            SensorManager,
        )

        self._camera_width = CAMERA_WIDTH
        self._focal_px = CAMERA_FOCAL_LENGTH * CAMERA_WIDTH / CAMERA_HORIZONTAL_APERTURE
        """Horizontal focal length in pixels (pinhole model: f_px = f_mm *
        width_px / sensor_width_mm), used to convert a detection's pixel
        offset into a bearing."""
        # Build only the camera + LiDAR (SensorManager's own @staticmethod
        # builders, reused as-is) -- not the full SensorManager, which also
        # builds an IMU + 4 per-foot contact sensors this detector never
        # reads. Found live: constructing a full SensorManager (with those
        # unused sensors) fresh every episode destabilized the physics
        # tensor view by the 3rd episode ("Pattern '.../Geometry/base' did
        # not match any articulations" inside the next episode's physics
        # callback) -- the extra sensors' own carb-level registration
        # apparently doesn't get cleaned up when this Python object is
        # dropped at episode end. Camera + LiDAR alone did not reproduce it.
        # Keep the prim-wrapper (`RtxCamera`/`Lidar`) alive as an attribute,
        # not just the sensor reader -- `SensorManager.__init__` keeps both
        # (`self.camera, self.camera_sensor = ...`) for exactly this reason:
        # discarding the prim wrapper right after construction (tried first,
        # found live) let it get garbage-collected while the sensor reader
        # still depended on it, corrupting Isaac Sim's internal state in a
        # way that didn't surface until the *next* episode's Go2 spawn.
        self._camera, self._camera_sensor = SensorManager._build_camera(base_link_path)
        self._camera_sensor.attach_annotators("bounding_box_2d_tight")
        self._lidar, self._lidar_sensor = SensorManager._build_lidar(base_link_path)

    def detect(self, semantic_class: str) -> tuple[bool, float, float]:
        """Return ``(visible, bearing_rad, distance_m)`` for the nearest
        unoccluded detection of ``semantic_class`` in the current camera
        frame, or ``(False, 0.0, 0.0)`` if none is visible right now."""
        data, info = self._camera_sensor.get_data("bounding_box_2d_tight")
        if data is None or len(data) == 0:
            return False, 0.0, 0.0
        id_to_labels = info.get("idToLabels", {})
        depth_data, _ = self._camera_sensor.get_data("distance_to_image_plane")
        depth = depth_data.numpy() if depth_data is not None else None

        best_distance = math.inf
        best_px_center: float | None = None
        for row in data:
            labels = id_to_labels.get(int(row["semanticId"]), {})
            if labels.get("class") != semantic_class:
                continue
            if float(row["occlusionRatio"]) > MAX_OCCLUSION_RATIO:
                continue
            px_center = 0.5 * (float(row["x_min"]) + float(row["x_max"]))
            py_center = 0.5 * (float(row["y_min"]) + float(row["y_max"]))
            distance = self._depth_at(depth, px_center, py_center)
            if not math.isfinite(distance):
                continue
            if distance < best_distance:
                best_distance = distance
                best_px_center = px_center

        if best_px_center is None:
            return False, 0.0, 0.0
        bearing = math.atan2((self._camera_width / 2.0) - best_px_center, self._focal_px)
        return True, bearing, best_distance

    @staticmethod
    def _depth_at(depth, px: float, py: float) -> float:
        if depth is None:
            return math.inf
        height, width = depth.shape[0], depth.shape[1]
        row = min(max(int(py), 0), height - 1)
        col = min(max(int(px), 0), width - 1)
        return float(depth[row, col, 0])

    def nearest_obstacle_m(self) -> float:
        """Nearest LiDAR return range, or ``inf`` if nothing is in range.

        Same parsing `SensorManager.read_lidar()` uses, reused directly since
        this detector only builds the LiDAR sensor, not a full SensorManager
        (see ``__init__``)."""
        import numpy as np
        from isaacsim.sensors.experimental.rtx import parse_generic_model_output_data

        raw, _ = self._lidar_sensor.get_data("generic-model-output")
        gmo = parse_generic_model_output_data(raw)
        n = int(gmo.numElements)
        if n == 0:
            return math.inf
        x = np.asarray(gmo.x[:n], dtype=np.float32)
        y = np.asarray(gmo.y[:n], dtype=np.float32)
        z = np.asarray(gmo.z[:n], dtype=np.float32)
        ranges = np.sqrt(x**2 + y**2 + z**2)
        if ranges.size == 0:
            return math.inf
        return float(ranges.min())
