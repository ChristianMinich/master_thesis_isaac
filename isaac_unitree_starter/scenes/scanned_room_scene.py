"""ScannedRoomScene: the real photogrammetry scan (assets/environment/kf121_final.usdc)
loaded as a proper Scene, so the Go2 drops into it exactly like RoomScene/GarageScene --
same main.py entry point, same Go2Robot/keyboard control, same collision-authoring style.

Two things this scan needs that the synthetic scenes don't:

1. Orientation/units. Authored Y-up, centimeters (metersPerUnit=0.01); this stage is
   Z-up, meters. Fixed with a rotateX(+90) + scale(0.01) xform -- verified against the
   raw point cloud's world bbox (rotateX(-90) would invert the up-axis instead).

   The file is sublayered (`stage.GetRootLayer().subLayerPaths.append(...)`), not
   referenced onto a new prim: the file has no default prim (two top-level siblings,
   /surface and /material), and referencing just /surface drops its material:binding
   (an absolute-path relationship to /material, a sibling -- not carried along by
   reference composition, since /material never gets composed in). Sublayering merges
   the file's content at the same absolute paths it was authored at, so the
   relationship -- and the texture -- resolves correctly. Composing this way still
   lets us author the corrective xform on /surface directly (a stronger opinion in the
   current edit target, the root layer, layering over the sublayer's), so this gets
   both the intact texture and a working transform -- no separate referencing-prim
   workaround needed (contrast deploy_door_nav_policy.py's load_environment(), written
   before this was worked out).

2. Collision. The scan is ~50M vertices -- too large for PhysX to cook as real mesh
   collision; both "none" (exact) and "sdf" (approximate) failed with "BV4 tree failed
   to build" in testing. SDF is still requested here as best-effort (harmless if it
   never finishes cooking), but the *reliable* physics floor is a separate flat
   invisible Cube collider at the scanned floor height -- same static-Cube-collider
   technique RoomScene/GarageScene use for their walls.

Floor location: the scan spans ~105m along the up-axis (a multi-story building; the
origin isn't on any floor), so SPAWN_Z below is not a guess -- it's the centroid of the
densest, widest horizontal point-density band found by histogramming the raw point
cloud along the up-axis (see dev notes / conversation). Other stories exist as similar
bands at other heights.

Lighting: the scan carries no light of its own. A DomeLight alone only lights exposed
exteriors -- it can't reach an enclosed interior with no windows, which is exactly what
was missing. A SphereLight placed at approximate ceiling height above the spawn point
acts as a ceiling light for the room actually being used; DomeLight is kept too, dim,
as ambient fill so nothing outside its throw is pure black.
"""

from __future__ import annotations

import os

import omni.usd
from isaacsim.core.experimental.utils.stage import define_prim
from isaacsim.storage.native import get_assets_root_path
from pxr import Gf, UsdGeom, UsdLux, UsdPhysics

from core.scene import Scene, SceneInfo

ENV_USD_PATH = os.path.normpath(
    os.path.join(os.path.dirname(__file__), "..", "..", "assets", "environment", "kf121_final.usdc")
)
ENV_SURFACE_PRIM_PATH = "/surface"

# Computed floor centroid (see module docstring), with a 0.5m clearance already added --
# same convention room_scene.py/garage_scene.py use (DEFAULT_SPAWN_POSITION z=0.5 above
# their z=0 floor).
SPAWN_X = 13.45
SPAWN_Y = -6.74
SPAWN_Z = -14.15
FLOOR_Z = SPAWN_Z - 0.5
FLOOR_HALF_EXTENT = 100.0

CEILING_LIGHT_HEIGHT_ABOVE_FLOOR = 2.3  # typical room height; tune per-room if too dim/bright
CEILING_LIGHT_INTENSITY = 30000.0
CEILING_LIGHT_RADIUS = 0.3
AMBIENT_DOME_INTENSITY = 300.0


class ScannedRoomScene(Scene):
    """The real scanned building (kf121_final.usdc), oriented, lit, and floor-collidable."""

    name = "scanned"

    def build(self) -> SceneInfo:
        assets_root_path = get_assets_root_path()

        self._load_environment()
        self._build_lighting()
        self._build_floor_collider()

        return SceneInfo(
            assets_root_path=assets_root_path or "",
            default_spawn_position=[SPAWN_X, SPAWN_Y, SPAWN_Z],
            bounds_half_extent=None,  # real building, not a simple rectangular footprint
        )

    def _load_environment(self) -> None:
        stage = omni.usd.get_context().get_stage()
        stage.GetRootLayer().subLayerPaths.append(ENV_USD_PATH)

        surface = stage.GetPrimAtPath(ENV_SURFACE_PRIM_PATH)
        xform = UsdGeom.Xformable(surface)
        xform.ClearXformOpOrder()
        xform.AddRotateXOp().Set(90.0)
        xform.AddScaleOp().Set(Gf.Vec3f(0.01, 0.01, 0.01))

        if not surface.HasAPI(UsdPhysics.CollisionAPI):
            UsdPhysics.CollisionAPI.Apply(surface)
        mesh_collision = UsdPhysics.MeshCollisionAPI.Apply(surface)
        mesh_collision.CreateApproximationAttr().Set("sdf")

    def _build_lighting(self) -> None:
        stage = omni.usd.get_context().get_stage()

        dome = UsdLux.DomeLight.Define(stage, "/World/skyLight")
        dome.CreateIntensityAttr(AMBIENT_DOME_INTENSITY)

        ceiling_light = UsdLux.SphereLight.Define(stage, "/World/ceilingLight")
        ceiling_light.CreateIntensityAttr(CEILING_LIGHT_INTENSITY)
        ceiling_light.CreateRadiusAttr(CEILING_LIGHT_RADIUS)
        UsdGeom.Xformable(ceiling_light).AddTranslateOp().Set(
            Gf.Vec3d(SPAWN_X, SPAWN_Y, FLOOR_Z + CEILING_LIGHT_HEIGHT_ABOVE_FLOOR)
        )

    def _build_floor_collider(self) -> None:
        prim = define_prim("/World/Floor", "Cube")
        cube = UsdGeom.Cube(prim)
        cube.CreateSizeAttr(1.0)
        xform = UsdGeom.Xformable(cube)
        xform.ClearXformOpOrder()
        xform.AddTranslateOp().Set(Gf.Vec3d(SPAWN_X, SPAWN_Y, FLOOR_Z - 0.1))
        xform.AddScaleOp().Set(Gf.Vec3f(2 * FLOOR_HALF_EXTENT, 2 * FLOOR_HALF_EXTENT, 0.2))
        UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
