"""GarageScene: a walled garage/storage bay with a real, closed door filling
the doorway, and warehouse-style storage props.

Self-contained -- all garage-specific tunables (dimensions, prop asset names)
live here rather than in the shared app_config, so this scene is portable on
its own. Walls and the door leaf are primitive Cube colliders (no remote asset
dependency); storage props reference real Isaac Sim asset files confirmed to
exist against get_assets_root_path() (not guessed paths) -- pulled from
/Isaac/Props and /Isaac/Environments/Simple_Warehouse/Props rather than the
office-furniture set RoomScene uses.

This project's Scene architecture has no hinge/joint support, so the door is
authored as a static leaf sitting flush in the door frame, fully closing the
opening -- a real door object standing in the scene, not just an empty gap
in the wall. The bay is therefore fully enclosed (no passable exit).
"""

from __future__ import annotations

import carb
import omni.usd
from isaacsim.core.experimental.utils.stage import define_prim
import isaacsim.core.experimental.utils.stage as stage_utils
from isaacsim.storage.native import get_assets_root_path
from pxr import Gf, Usd, UsdGeom, UsdPhysics

from core.scene import Scene, SceneInfo

GROUND_PRIM_PATH = "/World/ground"
GROUND_ENV_USD_RELATIVE_PATH = "/Isaac/Environments/Grid/default_environment.usd"
DEFAULT_SPAWN_POSITION = [0.0, 0.0, 0.5]

# Rectangular garage bay centered on the origin (robot spawns at its center).
GARAGE_HALF_X = 4.0  # meters, +/- extent along X
GARAGE_HALF_Y = 3.0  # meters, +/- extent along Y
WALL_HEIGHT = 2.2
WALL_THICKNESS = 0.2
DOORWAY_WIDTH = 1.4  # door-frame gap in the south wall, centered on x=0, filled by the closed door leaf

# Door leaf sized to sit flush in the door frame and fully close it.
DOOR_THICKNESS = WALL_THICKNESS
DOOR_HEIGHT = WALL_HEIGHT
DOOR_COLOR = (0.45, 0.28, 0.15)

# Real Isaac Sim asset paths (relative to assets_root_path, confirmed to exist
# via omni.client.list() against get_assets_root_path(), not guessed).
PALLET_RELATIVE_PATH = "/Isaac/Props/Pallet/pallet.usd"
KLT_BIN_RELATIVE_PATH = "/Isaac/Props/KLT_Bin/small_KLT.usd"
DOLLY_RELATIVE_PATH = "/Isaac/Props/Dolly/dolly.usd"
CABINET_RELATIVE_PATH = "/Isaac/Props/Sektion_Cabinet/sektion_cabinet_instanceable.usd"
TRAFFIC_CONE_RELATIVE_PATH = "/Isaac/Environments/Simple_Warehouse/Props/S_TrafficCone.usd"
WET_FLOOR_SIGN_RELATIVE_PATH = "/Isaac/Environments/Simple_Warehouse/Props/S_WetFloorSign.usd"


def _add_box_collider(prim_path: str, center, dimensions, color=(0.6, 0.6, 0.6)) -> None:
    """Create a static, collidable Cube prim.

    Args:
        prim_path: Stage path for the new prim.
        center: (x, y, z) world-space center of the box.
        dimensions: (x, y, z) full extents of the box in meters.
        color: Display color RGB (0-1 each), for basic visual distinction in the viewport.
    """
    prim = define_prim(prim_path, "Cube")
    cube = UsdGeom.Cube(prim)
    cube.CreateSizeAttr(1.0)
    cube.CreateDisplayColorAttr([Gf.Vec3f(*color)])

    xform = UsdGeom.Xformable(cube)
    xform.ClearXformOpOrder()
    xform.AddTranslateOp().Set(Gf.Vec3d(*center))
    xform.AddScaleOp().Set(Gf.Vec3f(dimensions[0], dimensions[1], dimensions[2]))

    UsdPhysics.CollisionAPI.Apply(cube.GetPrim())


def _apply_collision_to_meshes(prim_path: str) -> None:
    """Walk a referenced asset's subtree and add convex-hull collision to every mesh.

    Referenced prop assets ship as visual-only geometry; PhysX collision must be
    applied explicitly to each Mesh prim in the hierarchy.
    """
    stage = omni.usd.get_context().get_stage()
    root_prim = stage.GetPrimAtPath(prim_path)
    if not root_prim.IsValid():
        carb.log_warn(f"_apply_collision_to_meshes: prim not found at {prim_path}")
        return
    for prim in Usd.PrimRange(root_prim):
        if prim.IsA(UsdGeom.Mesh):
            if not prim.HasAPI(UsdPhysics.CollisionAPI):
                UsdPhysics.CollisionAPI.Apply(prim)
            mesh_collision = UsdPhysics.MeshCollisionAPI.Apply(prim)
            mesh_collision.CreateApproximationAttr().Set("convexHull")


def _reference_prop(prim_path: str, usd_relative_path: str, position, assets_root_path: str) -> None:
    """Reference a real Isaac Sim prop asset onto the stage with collision."""
    usd_path = assets_root_path + usd_relative_path
    prim = define_prim(prim_path, "Xform")
    prim.GetReferences().AddReference(usd_path)

    xform = UsdGeom.Xformable(prim)
    xform.ClearXformOpOrder()
    xform.AddTranslateOp().Set(Gf.Vec3d(*position))

    _apply_collision_to_meshes(prim_path)


class GarageScene(Scene):
    """Rectangular garage bay: four walls with a real, closed door filling the
    doorway, plus pallets, storage bins, a dolly, a cabinet, cones, and a wet-floor sign."""

    name = "garage"

    def build(self) -> SceneInfo:
        assets_root_path = get_assets_root_path()
        if assets_root_path is None:
            carb.log_error("Could not find Isaac Sim assets folder")
            raise RuntimeError("Isaac Sim assets root path not found")

        stage_utils.add_reference_to_stage(
            usd_path=assets_root_path + GROUND_ENV_USD_RELATIVE_PATH,
            path=GROUND_PRIM_PATH,
        )

        self._build_walls_and_door()
        self._build_props(assets_root_path)

        return SceneInfo(
            assets_root_path=assets_root_path,
            default_spawn_position=list(DEFAULT_SPAWN_POSITION),
            bounds_half_extent=(GARAGE_HALF_X, GARAGE_HALF_Y),
        )

    def _build_walls_and_door(self) -> None:
        """Build four primitive walls with a door frame in the south wall, filled by
        a closed door leaf sitting flush in the frame."""
        hx, hy, t, h = GARAGE_HALF_X, GARAGE_HALF_Y, WALL_THICKNESS, WALL_HEIGHT
        door_half = DOORWAY_WIDTH / 2.0
        z_center = h / 2.0

        _add_box_collider("/World/Garage/WallNorth", center=(0.0, hy, z_center), dimensions=(2 * hx + 2 * t, t, h))

        south_segment_width = hx - door_half
        _add_box_collider(
            "/World/Garage/WallSouthWest",
            center=(-(door_half + south_segment_width / 2.0), -hy, z_center),
            dimensions=(south_segment_width, t, h),
        )
        _add_box_collider(
            "/World/Garage/WallSouthEast",
            center=(door_half + south_segment_width / 2.0, -hy, z_center),
            dimensions=(south_segment_width, t, h),
        )
        _add_box_collider("/World/Garage/WallEast", center=(hx, 0.0, z_center), dimensions=(t, 2 * hy, h))
        _add_box_collider("/World/Garage/WallWest", center=(-hx, 0.0, z_center), dimensions=(t, 2 * hy, h))

        # Door leaf: sits flush in the door frame between the two south wall
        # segments, fully closing the opening -- a real door object standing in
        # the scene rather than an empty gap. The bay has no passable exit.
        _add_box_collider(
            "/World/Garage/Door",
            center=(0.0, -hy, z_center),
            dimensions=(DOORWAY_WIDTH, DOOR_THICKNESS, DOOR_HEIGHT),
            color=DOOR_COLOR,
        )

    def _build_props(self, assets_root_path: str) -> None:
        """Place pallets, storage bins, a dolly, a cabinet, cones, and a wet-floor
        sign, all with collision, clear of the doorway corridor and spawn point."""
        _reference_prop("/World/Garage/CabinetA", CABINET_RELATIVE_PATH, (-3.2, 2.2, 0.0), assets_root_path)
        _reference_prop("/World/Garage/PalletA", PALLET_RELATIVE_PATH, (3.0, 2.2, 0.0), assets_root_path)
        _reference_prop("/World/Garage/KLTBinA", KLT_BIN_RELATIVE_PATH, (2.3, 2.2, 0.0), assets_root_path)
        _reference_prop("/World/Garage/PalletB", PALLET_RELATIVE_PATH, (3.0, -1.8, 0.0), assets_root_path)
        _reference_prop("/World/Garage/KLTBinB", KLT_BIN_RELATIVE_PATH, (2.3, -1.8, 0.0), assets_root_path)
        _reference_prop("/World/Garage/DollyA", DOLLY_RELATIVE_PATH, (-3.0, -1.8, 0.0), assets_root_path)
        _reference_prop("/World/Garage/TrafficConeA", TRAFFIC_CONE_RELATIVE_PATH, (-1.8, 0.5, 0.0), assets_root_path)
        _reference_prop("/World/Garage/TrafficConeB", TRAFFIC_CONE_RELATIVE_PATH, (1.8, -0.5, 0.0), assets_root_path)
        _reference_prop("/World/Garage/WetFloorSignA", WET_FLOOR_SIGN_RELATIVE_PATH, (2.2, 1.0, 0.0), assets_root_path)
