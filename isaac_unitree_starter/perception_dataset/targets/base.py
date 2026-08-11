"""DatasetTarget: pairs a ClassRegistry with the registered Scene it describes.

A ClassRegistry's prim_labels only make sense against the specific Scene that
authored those prims, so the two are bundled here rather than passed around
separately.
"""

from __future__ import annotations

from dataclasses import dataclass

from perception_dataset.class_registry import ClassRegistry


@dataclass(frozen=True)
class DatasetTarget:
    """A generatable dataset target: which Scene to build + which objects/classes to label.

    Attributes:
        scene_name: Key into scenes.registry.SCENE_REGISTRY (e.g. "room").
        registry: The ClassRegistry describing that scene's labeled objects.
    """

    scene_name: str
    registry: ClassRegistry
