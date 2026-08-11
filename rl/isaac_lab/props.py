"""Warehouse clutter props, ported from GarageScene._build_props (same assets, same local
placement -- "clear of the doorway corridor and spawn point").

Referenced prop USDs ship as visual-only geometry (no baked-in collision), matching
GarageScene's own comment on this. Isaac Lab's declarative `UsdFileCfg.collision_props`
only *modifies* prims that already have CollisionAPI applied -- it doesn't apply the API
fresh -- so it silently does nothing for these assets. Reused GarageScene's fix: walk the
referenced subtree after spawn and apply CollisionAPI + convex-hull MeshCollisionAPI to
every Mesh prim, via a "startup" event (see events.py) since InteractiveSceneCfg has no
spawn-time imperative hook.
"""

from __future__ import annotations

import torch
from pxr import Usd, UsdGeom, UsdPhysics

import isaaclab.sim as sim_utils
import omni.usd
from isaaclab.assets import AssetBaseCfg
from isaaclab.envs import ManagerBasedEnv
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR

PALLET_USD = f"{ISAAC_NUCLEUS_DIR}/Props/Pallet/pallet.usd"
KLT_BIN_USD = f"{ISAAC_NUCLEUS_DIR}/Props/KLT_Bin/small_KLT.usd"
DOLLY_USD = f"{ISAAC_NUCLEUS_DIR}/Props/Dolly/dolly.usd"
CABINET_USD = f"{ISAAC_NUCLEUS_DIR}/Props/Sektion_Cabinet/sektion_cabinet_instanceable.usd"
TRAFFIC_CONE_USD = f"{ISAAC_NUCLEUS_DIR}/Environments/Simple_Warehouse/Props/S_TrafficCone.usd"
WET_FLOOR_SIGN_USD = f"{ISAAC_NUCLEUS_DIR}/Environments/Simple_Warehouse/Props/S_WetFloorSign.usd"

# (name, usd_path, local (x, y, z)) -- same local positions as GarageScene._build_props.
PROP_LAYOUT: list[tuple[str, str, tuple[float, float, float]]] = [
    ("CabinetA", CABINET_USD, (-3.2, 2.2, 0.0)),
    ("PalletA", PALLET_USD, (3.0, 2.2, 0.0)),
    ("KLTBinA", KLT_BIN_USD, (2.3, 2.2, 0.0)),
    ("PalletB", PALLET_USD, (3.0, -1.8, 0.0)),
    ("KLTBinB", KLT_BIN_USD, (2.3, -1.8, 0.0)),
    ("DollyA", DOLLY_USD, (-3.0, -1.8, 0.0)),
    ("TrafficConeA", TRAFFIC_CONE_USD, (-1.8, 0.5, 0.0)),
    ("TrafficConeB", TRAFFIC_CONE_USD, (1.8, -0.5, 0.0)),
    ("WetFloorSignA", WET_FLOOR_SIGN_USD, (2.2, 1.0, 0.0)),
]


def prop_cfg(name: str, usd_path: str, pos: tuple[float, float, float]) -> AssetBaseCfg:
    """One AssetBaseCfg for a prop -- called individually per named class attribute in
    DoorNavSceneCfg (configclass reflects on class-body assignments directly; a dict of
    cfgs spliced in after the fact wouldn't register as dataclass fields)."""
    return AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/" + name,
        spawn=sim_utils.UsdFileCfg(usd_path=usd_path),
        init_state=AssetBaseCfg.InitialStateCfg(pos=pos),
    )


def _apply_collision_to_meshes(stage: Usd.Stage, prim_path: str) -> None:
    root_prim = stage.GetPrimAtPath(prim_path)
    if not root_prim.IsValid():
        return
    for prim in Usd.PrimRange(root_prim):
        if prim.IsA(UsdGeom.Mesh):
            if not prim.HasAPI(UsdPhysics.CollisionAPI):
                UsdPhysics.CollisionAPI.Apply(prim)
            mesh_collision = UsdPhysics.MeshCollisionAPI.Apply(prim)
            mesh_collision.CreateApproximationAttr().Set("convexHull")


def apply_prop_collision(env: ManagerBasedEnv, env_ids: torch.Tensor) -> None:
    """Startup event: give every cloned prop instance real collision geometry."""
    stage = omni.usd.get_context().get_stage()
    for env_prim_path in env.scene.env_prim_paths:
        for name, _, _ in PROP_LAYOUT:
            _apply_collision_to_meshes(stage, f"{env_prim_path}/{name}")
