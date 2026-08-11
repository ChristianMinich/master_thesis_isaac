"""go2_garage target: detection classes for GarageScene's storage props.

Prim paths must match exactly what scenes/garage_scene.py authors (CabinetA,
PalletA/B, KLTBinA/B, DollyA, TrafficConeA/B, WetFloorSignA) -- see
GarageScene._build_props.
"""

from __future__ import annotations

from perception_dataset.class_registry import ClassRegistry
from perception_dataset.targets.base import DatasetTarget

GO2_GARAGE_REGISTRY = ClassRegistry(
    name="go2_garage",
    classes=["cabinet", "pallet", "klt_bin", "dolly", "traffic_cone", "wet_floor_sign"],
    prim_labels={
        "/World/Garage/CabinetA": "cabinet",
        "/World/Garage/PalletA": "pallet",
        "/World/Garage/PalletB": "pallet",
        "/World/Garage/KLTBinA": "klt_bin",
        "/World/Garage/KLTBinB": "klt_bin",
        "/World/Garage/DollyA": "dolly",
        "/World/Garage/TrafficConeA": "traffic_cone",
        "/World/Garage/TrafficConeB": "traffic_cone",
        "/World/Garage/WetFloorSignA": "wet_floor_sign",
    },
)

GO2_GARAGE_TARGET = DatasetTarget(scene_name="garage", registry=GO2_GARAGE_REGISTRY)
