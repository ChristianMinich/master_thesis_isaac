"""Parametric target-object builders for the F1 plant-room scene family.

Primitive USD geometry with collision, following the "procedural over
downloaded for collision-critical geometry" convention already established in
this repo (`rl/isaac_lab/terrain_scene_cfg.py`, `isaac_unitree_starter/scenes/
terrain_course_scene.py`'s `_add_box`, see `assets/ASSET_MANIFEST.md`'s
reasoning) -- exact, gap-free collision from the moment it spawns, no
post-spawn `CollisionAPI` fixup needed. Each builder also spawns a small
"tag plate" marker prim so ``evidence=(EvidenceKind.LABEL_PLATE,)`` reflects a
physically-present plate, not just a registry claim (no OCR/text rendering --
the plate's existence is what the evidence kind means, see
``domain.semantics``'s module docstring on evidence).

Requires a live USD stage (``omni.usd.get_context().get_stage()``) -- import
and call only from inside a running ``SimulationApp``, via
``<isaacsim>/python.sh``, never at plain import time elsewhere.
"""

from __future__ import annotations

import omni.usd
from isaacsim.core.experimental.utils import semantics as semantics_utils
from isaacsim.core.experimental.utils.stage import define_prim
from pxr import Gf, UsdGeom, UsdPhysics

from navbench.domain.semantics import EvidenceKind, SemanticInstance
from navbench.domain.types import AABB, Pose

TAG_PLATE_COLOR = (0.92, 0.92, 0.88)
TAG_PLATE_SIZE = (0.10, 0.002, 0.06)


def _add_semantic_labels(prim_path: str, semantic_class: str, instance_name: str) -> None:
    """Label a prim with its class and exact instance, so Replicator's camera
    annotators (``bounding_box_2d_tight`` etc., used by ``sim/perception.py``
    for camera-grounded target detection) can actually recognize it -- without
    this, a spawned prim is geometrically present but invisible to every
    segmentation/bounding-box annotator, which only reports labeled prims."""
    semantics_utils.add_labels(prim_path, labels=[semantic_class], taxonomy="class")
    semantics_utils.add_labels(prim_path, labels=[instance_name], taxonomy="instance")


def add_box_collider(prim_path: str, center: tuple, dimensions: tuple, color: tuple) -> None:
    """Static collidable Cube prim. Same idiom as ``terrain_course_scene.py``'s
    ``_add_box`` (verified working in this repo already)."""
    prim = define_prim(prim_path, "Cube")
    cube = UsdGeom.Cube(prim)
    cube.CreateSizeAttr(1.0)
    cube.CreateDisplayColorAttr([Gf.Vec3f(*color)])
    xform = UsdGeom.Xformable(cube)
    xform.ClearXformOpOrder()
    xform.AddTranslateOp().Set(Gf.Vec3d(*center))
    xform.AddScaleOp().Set(Gf.Vec3f(*dimensions))
    UsdPhysics.CollisionAPI.Apply(cube.GetPrim())


def _add_cylinder_collider(
    prim_path: str, center: tuple, radius: float, height: float, color: tuple
) -> None:
    """Static collidable Cylinder prim (axis defaults to Z, matching the world
    up-axis convention this project already uses)."""
    prim = define_prim(prim_path, "Cylinder")
    cylinder = UsdGeom.Cylinder(prim)
    cylinder.CreateRadiusAttr(radius)
    cylinder.CreateHeightAttr(height)
    cylinder.CreateDisplayColorAttr([Gf.Vec3f(*color)])
    xform = UsdGeom.Xformable(cylinder)
    xform.ClearXformOpOrder()
    xform.AddTranslateOp().Set(Gf.Vec3d(*center))
    UsdPhysics.CollisionAPI.Apply(cylinder.GetPrim())


def _add_tag_plate(prim_path: str, center: tuple, facing_yaw_deg: float) -> None:
    """A small flat marker plate on the object's front face -- visual-only, no
    collision (it must never be an obstacle in its own right)."""
    prim = define_prim(prim_path, "Cube")
    plate = UsdGeom.Cube(prim)
    plate.CreateSizeAttr(1.0)
    plate.CreateDisplayColorAttr([Gf.Vec3f(*TAG_PLATE_COLOR)])
    xform = UsdGeom.Xformable(plate)
    xform.ClearXformOpOrder()
    xform.AddTranslateOp().Set(Gf.Vec3d(*center))
    xform.AddRotateZOp().Set(facing_yaw_deg)
    xform.AddScaleOp().Set(Gf.Vec3f(*TAG_PLATE_SIZE))


def spawn_fire_extinguisher(
    root_path: str, instance_uid: int, instance_id: str, position: tuple[float, float, float]
) -> SemanticInstance:
    """Spawn one fire-extinguisher instance: a red cylinder on the floor."""
    x, y, z = position
    radius, height = 0.075, 0.5
    center_z = z + height / 2.0
    name = f"fire_extinguisher_{instance_id}"
    prim_path = f"{root_path}/{name}"
    _add_cylinder_collider(prim_path, (x, y, center_z), radius, height, color=(0.75, 0.05, 0.05))
    _add_semantic_labels(prim_path, "fire_extinguisher", name)
    _add_tag_plate(f"{prim_path}_tag", (x, y - radius - 0.01, center_z), facing_yaw_deg=-90.0)
    pose = Pose.from_xy_yaw(x, y, 0.0, z=center_z)
    bbox = AABB((x - radius, y - radius, z), (x + radius, y + radius, z + height))
    return SemanticInstance(
        instance_uid=instance_uid,
        instance_id=instance_id,
        semantic_class="fire_extinguisher",
        instance_name=name,
        prim_path=prim_path,
        pose=pose,
        bbox=bbox,
        inspectable=True,
        evidence=(EvidenceKind.LABEL_PLATE, EvidenceKind.UNIQUE_GEOMETRY),
        required_components=("body",),
        material="steel",
        radius_m=radius,
        height_m=height,
    )


def spawn_electrical_cabinet(
    root_path: str, instance_uid: int, instance_id: str, position: tuple[float, float, float]
) -> SemanticInstance:
    """Spawn one electrical-cabinet instance: a grey-blue box against a wall."""
    x, y, z = position
    width, depth, height = 0.6, 0.4, 1.2
    center_z = z + height / 2.0
    name = f"electrical_cabinet_{instance_id}"
    prim_path = f"{root_path}/{name}"
    add_box_collider(
        prim_path, (x, y, center_z), (width, depth, height), color=(0.35, 0.40, 0.48)
    )
    _add_semantic_labels(prim_path, "electrical_cabinet", name)
    _add_tag_plate(f"{prim_path}_tag", (x, y - depth / 2.0 - 0.01, center_z), facing_yaw_deg=-90.0)
    pose = Pose.from_xy_yaw(x, y, 0.0, z=center_z)
    bbox = AABB(
        (x - width / 2.0, y - depth / 2.0, z), (x + width / 2.0, y + depth / 2.0, z + height)
    )
    return SemanticInstance(
        instance_uid=instance_uid,
        instance_id=instance_id,
        semantic_class="electrical_cabinet",
        instance_name=name,
        prim_path=prim_path,
        pose=pose,
        bbox=bbox,
        inspectable=True,
        evidence=(EvidenceKind.LABEL_PLATE, EvidenceKind.UNIQUE_GEOMETRY),
        required_components=("front_panel",),
        material="steel",
        radius_m=max(width, depth) / 2.0,
        height_m=height,
    )


def spawn_pressure_gauge(
    root_path: str, instance_uid: int, instance_id: str, position: tuple[float, float, float]
) -> SemanticInstance:
    """Spawn one pressure-gauge instance: a small white dial on a floor-mounted post."""
    x, y, z = position
    post_height = 1.1
    dial_radius, dial_depth = 0.09, 0.05
    dial_z = z + post_height
    name = f"pressure_gauge_{instance_id}"
    prim_path = f"{root_path}/{name}"
    _add_cylinder_collider(
        f"{prim_path}_post",
        (x, y, z + post_height / 2.0),
        radius=0.03,
        height=post_height,
        color=(0.3, 0.3, 0.3),
    )
    _add_cylinder_collider(
        prim_path, (x, y, dial_z), radius=dial_radius, height=dial_depth, color=(0.9, 0.9, 0.85)
    )
    _add_semantic_labels(prim_path, "pressure_gauge", name)
    _add_tag_plate(f"{prim_path}_tag", (x, y - dial_radius - 0.01, dial_z - 0.15), facing_yaw_deg=-90.0)
    pose = Pose.from_xy_yaw(x, y, 0.0, z=dial_z)
    bbox = AABB(
        (x - dial_radius, y - dial_radius, z), (x + dial_radius, y + dial_radius, dial_z + dial_depth)
    )
    return SemanticInstance(
        instance_uid=instance_uid,
        instance_id=instance_id,
        semantic_class="pressure_gauge",
        instance_name=name,
        prim_path=prim_path,
        pose=pose,
        bbox=bbox,
        inspectable=True,
        evidence=(EvidenceKind.LABEL_PLATE, EvidenceKind.UNIQUE_GEOMETRY),
        required_components=("dial_face",),
        material="brass",
        radius_m=dial_radius,
        height_m=dial_depth,
    )


TARGET_BUILDERS = {
    "fire_extinguisher": spawn_fire_extinguisher,
    "electrical_cabinet": spawn_electrical_cabinet,
    "pressure_gauge": spawn_pressure_gauge,
}
"""Semantic class -> builder, used by ``scenes.plant_room``'s layout generator."""


def current_stage():
    """Return the live USD stage. Thin wrapper kept here so ``plant_room.py``
    doesn't need its own ``omni.usd`` import just for this one call."""
    return omni.usd.get_context().get_stage()
