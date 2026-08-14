"""Room furniture, ported from RoomScene._build_furniture (same assets, same local
placement) plus its primitive ObstacleBox.

Referenced furniture USDs ship as visual-only geometry (no baked-in collision), matching
RoomScene's own comment on this. Isaac Lab's declarative `UsdFileCfg.collision_props`
only *modifies* prims that already have CollisionAPI applied -- it doesn't apply the API
fresh -- so it silently does nothing for these assets. Reused RoomScene's fix: walk the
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

OFFICE_PROPS_DIR = f"{ISAAC_NUCLEUS_DIR}/Environments/Office/Props"
TABLE_A_USD = f"{OFFICE_PROPS_DIR}/SM_TableA.usd"
TABLE_B_USD = f"{OFFICE_PROPS_DIR}/SM_TableB.usd"
CHAIR_USD = f"{OFFICE_PROPS_DIR}/SM_ChairOffice.usd"

# (name, usd_path, local (x, y, z)) -- same local positions as RoomScene._build_furniture.
# Referenced (non-primitive) furniture; the primitive ObstacleBox is handled separately below.
PROP_LAYOUT: list[tuple[str, str, tuple[float, float, float]]] = [
    ("TableA", TABLE_A_USD, (2.0, 1.5, 0.0)),
    ("TableB", TABLE_B_USD, (-2.0, 1.5, 0.0)),
    ("ChairA1", CHAIR_USD, (2.0, 0.7, 0.0)),
    ("ChairA2", CHAIR_USD, (2.0, 2.3, 0.0)),
    ("ChairB1", CHAIR_USD, (-2.0, 0.7, 0.0)),
    ("ChairB2", CHAIR_USD, (-2.0, 2.3, 0.0)),
]

# Primitive box obstacle -- built with CuboidCfg (real collision from spawn, like the
# walls) rather than a referenced USD, so it's not part of PROP_LAYOUT's post-spawn
# collision-fixup loop.
OBSTACLE_BOX_NAME = "ObstacleBox"
OBSTACLE_BOX_LOCAL_POS = (1.0, -1.2, 0.25)
OBSTACLE_BOX_SIZE = (0.5, 0.5, 0.5)
OBSTACLE_BOX_COLOR = (0.8, 0.3, 0.2)


def prop_cfg(name: str, usd_path: str, pos: tuple[float, float, float]) -> AssetBaseCfg:
    """One AssetBaseCfg for a referenced furniture prop -- called individually per named
    class attribute in DoorNavSceneCfg (configclass reflects on class-body assignments
    directly; a dict of cfgs spliced in after the fact wouldn't register as dataclass fields)."""
    return AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/" + name,
        spawn=sim_utils.UsdFileCfg(usd_path=usd_path),
        init_state=AssetBaseCfg.InitialStateCfg(pos=pos),
    )


def obstacle_box_cfg() -> AssetBaseCfg:
    return AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/" + OBSTACLE_BOX_NAME,
        spawn=sim_utils.CuboidCfg(
            size=OBSTACLE_BOX_SIZE, collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=True)
        ),
        init_state=AssetBaseCfg.InitialStateCfg(pos=OBSTACLE_BOX_LOCAL_POS),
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
    """Startup event: give every cloned furniture instance real collision geometry
    (ObstacleBox already has collision from its CuboidCfg spawn, so it's skipped here)."""
    stage = omni.usd.get_context().get_stage()
    for env_prim_path in env.scene.env_prim_paths:
        for name, _, _ in PROP_LAYOUT:
            _apply_collision_to_meshes(stage, f"{env_prim_path}/{name}")
