"""VrLabScene: a real lab, scanned with an Artec scanner (~9 x 8 m, desks, chairs, sofa).

The scan is one textured mesh made by scripts/convert_scan.py (which squares it to the axes
and puts the floor at z = 0). It has no separate objects, so the ones a text prompt can name
are boxes labelled by hand below, from the plan view the converter draws.
"""

from __future__ import annotations

from pathlib import Path

import omni.usd
from isaacsim.core.experimental.utils.stage import define_prim
from isaacsim.storage.native import get_assets_root_path
from pxr import Gf, UsdGeom, UsdLux, UsdPhysics, UsdShade

from core.scene import Scene, SceneInfo

SCAN_PATH = Path(__file__).resolve().parents[2] / "assets" / "environment" / "vr_lab.usdc"
SPAWN = [1.5, 0.0, 0.5]
HALF_EXTENT = (4.5, 4.0)
FLOOR_PATH = "/World/Floor"
SCANNED_FLOOR_PATH = "/World/VrLab/Floor"
FLOOR_FRICTION = 1.0  # what the gait was trained on; on PhysX's default 0.5 it slips and topples in turns
LIGHT_HEIGHT, LIGHT_INTENSITY = 2.6, 22000.0
FILL_INTENSITY = 40000.0  # small spheres that also reach the ceiling and upper walls
LIGHT_POSITIONS = ((-3.0, -2.0), (-3.0, 2.0), (1.6, -2.0), (1.6, 2.0))

# (label, name, low corner, high corner) on the floor plan, in metres.
OBJECTS = (
    ("sofa", "Sofa", (-4.45, -0.6), (-3.7, 1.3)),
    ("stool", "GreenStool", (-3.5, -0.4), (-2.95, 0.13)),
    ("tripod", "Tripod", (-4.5, -1.7), (-3.55, -0.95)),
    ("lectern", "Lectern", (2.6, -1.25), (3.05, -0.7)),
    ("vr_treadmill", "VrTreadmill", (0.6, -3.85), (1.65, -2.6)),
    ("whiteboard", "Whiteboard", (4.25, -2.0), (4.5, 1.5)),
    ("crate", "Crates", (3.75, 0.6), (4.25, 1.7)),
    ("door", "Door", (0.8, 3.9), (1.7, 4.05)),
    ("table", "DeskNorthWest", (-2.35, 0.45), (-1.35, 3.7)),
    ("table", "DeskNorthEast", (-0.45, 0.48), (0.57, 3.7)),
    ("table", "DeskSouthWest", (-2.37, -3.95), (-1.35, -0.7)),
    ("table", "DeskSouthEast", (-0.48, -3.95), (0.52, -0.67)),
    ("table", "TeacherDesk", (2.43, -2.65), (3.25, -1.25)),
    ("chair", "ChairNorthWest", (-2.75, 0.9), (-2.4, 1.55)),
    ("chair", "ChairNorthEast", (-0.8, 1.2), (-0.45, 1.8)),
    ("chair", "ChairSouthWest", (-2.75, -1.55), (-2.4, -1.0)),
    ("chair", "ChairSouthEast", (-0.9, -1.55), (-0.5, -0.85)),
)


class VrLabScene(Scene):
    name = "vr_lab"

    def build(self) -> SceneInfo:
        if not SCAN_PATH.exists():
            raise FileNotFoundError(f"{SCAN_PATH} is missing -- create it with scripts/convert_scan.py")
        stage = omni.usd.get_context().get_stage()
        stage.DefinePrim("/World/VrLab", "Xform").GetReferences().AddReference(str(SCAN_PATH))

        # A flat collider to walk on, and a grey slab 1 cm lower that shows through holes in the scan.
        floor = self._slab(FLOOR_PATH, top=0.0, visible=False)
        UsdPhysics.CollisionAPI.Apply(floor)
        material = UsdShade.Material.Define(stage, "/World/FloorFriction")
        physics = UsdPhysics.MaterialAPI.Apply(material.GetPrim())
        physics.CreateStaticFrictionAttr(FLOOR_FRICTION)
        physics.CreateDynamicFrictionAttr(FLOOR_FRICTION)
        UsdShade.MaterialBindingAPI.Apply(floor).Bind(material, UsdShade.Tokens.weakerThanDescendants, "physics")
        self._slab("/World/FloorFill", top=-0.01, visible=True)

        for i, (x, y) in enumerate(LIGHT_POSITIONS):
            light = UsdLux.RectLight.Define(stage, f"/World/CeilingLight{i}")
            light.CreateWidthAttr(1.2)
            light.CreateHeightAttr(1.2)
            light.CreateIntensityAttr(LIGHT_INTENSITY)
            UsdGeom.Xformable(light).AddTranslateOp().Set(Gf.Vec3d(x, y, LIGHT_HEIGHT))

            fill = UsdLux.SphereLight.Define(stage, f"/World/FillLight{i}")
            fill.CreateRadiusAttr(0.1)
            fill.CreateIntensityAttr(FILL_INTENSITY)
            UsdGeom.Xformable(fill).AddTranslateOp().Set(Gf.Vec3d(x, y, LIGHT_HEIGHT - 0.4))

        return SceneInfo(
            assets_root_path=get_assets_root_path() or "",
            default_spawn_position=list(SPAWN),
            bounds_half_extent=HALF_EXTENT,
            scanned_floor_paths=(FLOOR_PATH, SCANNED_FLOOR_PATH),
            labelled_boxes=OBJECTS,
            camera_points=((4.0, -3.4, 2.4), (-4.0, -3.4, 2.4), (0.0, -3.6, 2.5), (1.2, 3.6, 2.5), (4.0, 1.9, 2.4)),
        )

    @staticmethod
    def _slab(path: str, top: float, visible: bool):
        prim = define_prim(path, "Cube")
        cube = UsdGeom.Cube(prim)
        cube.CreateSizeAttr(1.0)
        cube.CreateDisplayColorAttr([Gf.Vec3f(0.35, 0.34, 0.3)])
        cube.CreateVisibilityAttr("inherited" if visible else "invisible")
        xform = UsdGeom.Xformable(cube)
        xform.ClearXformOpOrder()
        xform.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, top - 0.1))
        xform.AddScaleOp().Set(Gf.Vec3f(2 * HALF_EXTENT[0] + 1, 2 * HALF_EXTENT[1] + 1, 0.2))
        return prim
