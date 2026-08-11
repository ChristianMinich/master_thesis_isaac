"""Target registry: name -> DatasetTarget, so a target can be picked by a plain
string (e.g. a --target CLI arg), mirroring scenes/registry.py's pattern.

To add a new inspection target (e.g. pipe corrosion/crack/leak classes on an
industrial scene): add a new Scene under scenes/, register it in
scenes/registry.py, then add a new module here defining a ClassRegistry whose
prim_labels point at that scene's object prims, and list it in TARGET_REGISTRY
below. No changes needed in semantics.py, capture.py, randomizers.py, or
yolo_export.py.
"""

from __future__ import annotations

from perception_dataset.targets.base import DatasetTarget
from perception_dataset.targets.go2_garage import GO2_GARAGE_TARGET
from perception_dataset.targets.go2_room import GO2_ROOM_TARGET

TARGET_REGISTRY: dict[str, DatasetTarget] = {
    GO2_ROOM_TARGET.registry.name: GO2_ROOM_TARGET,
    GO2_GARAGE_TARGET.registry.name: GO2_GARAGE_TARGET,
}


def get_target(name: str) -> DatasetTarget:
    """Look up a registered DatasetTarget by name (see TARGET_REGISTRY).

    Raises:
        ValueError: If no target is registered under that name.
    """
    target = TARGET_REGISTRY.get(name)
    if target is None:
        available = ", ".join(sorted(TARGET_REGISTRY))
        raise ValueError(f"Unknown dataset target {name!r}. Available targets: {available}")
    return target
