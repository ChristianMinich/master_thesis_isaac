"""Applies USD/Replicator semantic labels to scene prims from a ClassRegistry.

Separated from scene-building and capture code: a scene only authors
geometry, a ClassRegistry only declares prim->class mappings, and this module
is the single place that turns one into the other on the live stage.
"""

from __future__ import annotations

import carb
import omni.usd
from isaacsim.core.utils.semantics import add_update_semantics

from perception_dataset.class_registry import ClassRegistry


def label_scene_objects(registry: ClassRegistry) -> int:
    """Apply a "class" semantic label to every prim in registry.prim_labels.

    Must be called after the target scene has been built (see scenes/registry.py)
    so the prims already exist on the stage.

    Returns:
        Number of prims successfully labeled -- compare against
        len(registry.prim_labels) to catch a typo'd/renamed prim path early
        rather than silently shipping an unlabeled object.
    """
    stage = omni.usd.get_context().get_stage()
    labeled = 0
    for prim_path, class_name in registry.prim_labels.items():
        prim = stage.GetPrimAtPath(prim_path)
        if not prim.IsValid():
            carb.log_warn(f"label_scene_objects: no prim at {prim_path!r} (expected class {class_name!r})")
            continue
        add_update_semantics(prim, semantic_label=class_name, type_label="class")
        labeled += 1
    return labeled
