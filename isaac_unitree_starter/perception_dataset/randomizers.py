"""Direct-USD-attribute domain randomization helpers for dataset generation.

Plain per-call USD attribute writes (position/color/light/pose), not
Replicator's declarative `rep.randomizer` trigger graph -- replicator_demo.py
already proved this direct-write approach works reliably interleaved with a
physics-stepped Go2 (see its OBSTACLE_PRIM_PATH randomization), so dataset
generation reuses the same pattern rather than introducing a second,
unvalidated-in-this-repo randomization mechanism.

Every randomizer here is independent and best-effort: a missing prim/attribute
logs a warning and is skipped rather than raising, so one bad prim path can't
abort an otherwise-good capture run.
"""

from __future__ import annotations

import math
import random

import carb
import omni.usd
from pxr import Gf, UsdLux

DEFAULT_OBJECT_XY_JITTER = 0.4  # meters, around each object's authored base position
DEFAULT_LIGHT_INTENSITY_RANGE = (500.0, 3500.0)
DEFAULT_LIGHT_COLOR_TEMP_RANGE = (3500.0, 8500.0)  # Kelvin
DEFAULT_CAMERA_MAX_YAW_DEG = 8.0
DEFAULT_CAMERA_MAX_PITCH_DEG = 5.0
GO2_RESPAWN_MARGIN = 0.5  # meters, keep clear of walls when teleporting inside bounds


def _stage():
    return omni.usd.get_context().get_stage()


def capture_base_translations(prim_paths) -> dict[str, Gf.Vec3d]:
    """Snapshot each prim's current xformOp:translate, to jitter around later."""
    stage = _stage()
    bases: dict[str, Gf.Vec3d] = {}
    for prim_path in prim_paths:
        prim = stage.GetPrimAtPath(prim_path)
        if not prim.IsValid():
            carb.log_warn(f"capture_base_translations: no prim at {prim_path!r}")
            continue
        attr = prim.GetAttribute("xformOp:translate")
        if attr.IsValid():
            bases[prim_path] = attr.Get()
    return bases


def randomize_object_pose(prim_path: str, base_translate, xy_jitter: float = DEFAULT_OBJECT_XY_JITTER) -> None:
    """Jitter a prim's xformOp:translate x/y around its authored base position (z fixed)."""
    prim = _stage().GetPrimAtPath(prim_path)
    if not prim.IsValid():
        return
    dx = random.uniform(-xy_jitter, xy_jitter)
    dy = random.uniform(-xy_jitter, xy_jitter)
    prim.GetAttribute("xformOp:translate").Set(
        Gf.Vec3d(base_translate[0] + dx, base_translate[1] + dy, base_translate[2])
    )


def randomize_object_color(prim_path: str) -> None:
    """Randomize a prim's primvars:displayColor -- a lightweight stand-in for texture
    randomization until a target scene brings its own material/texture library."""
    prim = _stage().GetPrimAtPath(prim_path)
    if not prim.IsValid():
        return
    attr = prim.GetAttribute("primvars:displayColor")
    if not attr.IsValid():
        return
    attr.Set([Gf.Vec3f(random.random(), random.random(), random.random())])


def randomize_registered_objects(
    prim_paths, base_translations: dict[str, Gf.Vec3d], xy_jitter: float = DEFAULT_OBJECT_XY_JITTER
) -> None:
    """Jitter position + color for every prim in prim_paths (typically registry.prim_labels)."""
    for prim_path in prim_paths:
        base = base_translations.get(prim_path)
        if base is not None:
            randomize_object_pose(prim_path, base, xy_jitter)
        randomize_object_color(prim_path)


def ensure_dome_light(prim_path: str = "/World/DatasetDomeLight") -> UsdLux.DomeLight:
    """Create (once) a DomeLight for lighting randomization, or return the existing one."""
    stage = _stage()
    prim = stage.GetPrimAtPath(prim_path)
    if prim.IsValid():
        return UsdLux.DomeLight(prim)
    light = UsdLux.DomeLight.Define(stage, prim_path)
    light.CreateIntensityAttr(1000.0)
    return light


def randomize_dome_light(
    light: UsdLux.DomeLight,
    intensity_range=DEFAULT_LIGHT_INTENSITY_RANGE,
    color_temp_range=DEFAULT_LIGHT_COLOR_TEMP_RANGE,
) -> None:
    """Randomize a DomeLight's intensity and color temperature between captures."""
    light.CreateIntensityAttr().Set(random.uniform(*intensity_range))
    light.CreateEnableColorTemperatureAttr().Set(True)
    light.CreateColorTemperatureAttr().Set(random.uniform(*color_temp_range))


def randomize_camera_local_orientation(
    camera_prim_path: str,
    base_orientation_wxyz,
    max_yaw_deg: float = DEFAULT_CAMERA_MAX_YAW_DEG,
    max_pitch_deg: float = DEFAULT_CAMERA_MAX_PITCH_DEG,
) -> None:
    """Jitter the dataset camera's local orientation around its fixed mount pose.

    Best-effort: USD quaternion attribute precision (Quatf vs Quatd) can vary
    by Isaac Sim version, so any mismatch is caught and logged rather than
    allowed to abort a capture run over a cosmetic viewpoint perturbation.
    """
    try:
        prim = _stage().GetPrimAtPath(camera_prim_path)
        attr = prim.GetAttribute("xformOp:orient") if prim.IsValid() else None
        if attr is None or not attr.IsValid():
            return
        w, x, y, z = base_orientation_wxyz
        base_quat = Gf.Quatd(float(w), Gf.Vec3d(float(x), float(y), float(z)))
        yaw = random.uniform(-max_yaw_deg, max_yaw_deg)
        pitch = random.uniform(-max_pitch_deg, max_pitch_deg)
        jitter = Gf.Rotation(Gf.Vec3d(0, 0, 1), yaw) * Gf.Rotation(Gf.Vec3d(0, 1, 0), pitch)
        jittered = jitter.GetQuat() * base_quat
        current = attr.Get()
        if isinstance(current, Gf.Quatf):
            imag = jittered.GetImaginary()
            attr.Set(Gf.Quatf(float(jittered.GetReal()), Gf.Vec3f(float(imag[0]), float(imag[1]), float(imag[2]))))
        else:
            attr.Set(jittered)
    except Exception as exc:  # noqa: BLE001 -- best-effort cosmetic randomizer, never abort a run
        carb.log_warn(f"randomize_camera_local_orientation: skipped ({exc})")


def randomize_go2_pose(go2_controller, half_extent, torch_module, device: str) -> None:
    """Teleport the Go2 articulation to a random position/yaw within the scene bounds.

    Domain-randomizes robot pose/viewpoint beyond what the random-walk driver
    naturally covers. Calls policy.post_reset() afterwards so the locomotion
    policy's internal state (previous action, gait phase) doesn't fight a
    pose it didn't walk into.

    Args:
        go2_controller: robots.go2.go2_controller.Go2Controller.
        half_extent: (half_x, half_y) scene bounds to sample within, or None
            to skip (e.g. an unbounded/empty scene).
        torch_module: the `torch` module, as returned by Isaac Sim's own
            `isaacsim.core.deprecation_manager.import_module("torch")` --
            passed in rather than imported here so this module stays import-
            safe outside a running SimulationApp.
        device: physics device string (see app_config.PHYSICS_DEVICE).
    """
    if half_extent is None or go2_controller.policy is None:
        return
    half_x, half_y = half_extent
    x = random.uniform(-half_x + GO2_RESPAWN_MARGIN, half_x - GO2_RESPAWN_MARGIN)
    y = random.uniform(-half_y + GO2_RESPAWN_MARGIN, half_y - GO2_RESPAWN_MARGIN)
    half_yaw = random.uniform(-math.pi, math.pi) / 2.0
    position = torch_module.tensor([[x, y, 0.5]], device=device)
    orientation = torch_module.tensor([[math.cos(half_yaw), 0.0, 0.0, math.sin(half_yaw)]], device=device)
    go2_controller.policy.robot.set_world_poses(positions=position, orientations=orientation)
    go2_controller.policy.post_reset()
