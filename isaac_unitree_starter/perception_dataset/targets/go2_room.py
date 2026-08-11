"""go2_room target: detection classes for RoomScene's furniture.

Prim paths must match exactly what scenes/room_scene.py authors (TableA/B,
ChairA1/A2/B1/B2, ObstacleBox) -- see RoomScene._build_furniture.
"""

from __future__ import annotations

from perception_dataset.class_registry import ClassRegistry
from perception_dataset.targets.base import DatasetTarget

GO2_ROOM_REGISTRY = ClassRegistry(
    name="go2_room",
    classes=["chair", "table", "obstacle_box"],
    prim_labels={
        "/World/Room/TableA": "table",
        "/World/Room/TableB": "table",
        "/World/Room/ChairA1": "chair",
        "/World/Room/ChairA2": "chair",
        "/World/Room/ChairB1": "chair",
        "/World/Room/ChairB2": "chair",
        "/World/Room/ObstacleBox": "obstacle_box",
    },
)

GO2_ROOM_TARGET = DatasetTarget(scene_name="room", registry=GO2_ROOM_REGISTRY)
