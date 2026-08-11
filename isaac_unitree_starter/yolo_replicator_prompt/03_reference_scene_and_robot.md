## Reference: the `Scene` interface, scene registry, and the Go2's camera

### `scenes/registry.py` -- how `main.py`/`replicator_demo.py`-style scripts pick a scene

```python
from core.scene import Scene
from scenes.empty_scene import EmptyScene
from scenes.garage_scene import GarageScene
from scenes.room_scene import RoomScene

SCENE_REGISTRY: dict[str, type[Scene]] = {
    RoomScene.name: RoomScene,
    EmptyScene.name: EmptyScene,
    GarageScene.name: GarageScene,
}


def get_scene(name: str) -> Scene:
    scene_cls = SCENE_REGISTRY.get(name)
    if scene_cls is None:
        available = ", ".join(sorted(SCENE_REGISTRY))
        raise ValueError(f"Unknown scene {name!r}. Available scenes: {available}")
    return scene_cls()
```

`Scene.build()` returns a `SceneInfo(assets_root_path, default_spawn_position,
bounds_half_extent)` -- see `core/scene.py` in the project if you need the exact
dataclass, but you shouldn't need to modify it.

### The Go2's camera -- exact prim path and resolution

From `robots/go2/sensor_manager.py` (already spawned as part of `Go2Robot`, no
extra setup needed):

```python
CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480
CAMERA_SUBPATH = "rgb_depth_camera"
```

and the camera's full stage path is exposed as `go2.sensors.camera.paths[0]`
(a `list`/`Sequence`-like of prim paths; index 0 is the one camera), exactly as
`replicator_demo.py` already uses it to build its render product:

```python
camera_prim_path = go2.sensors.camera.paths[0]
render_product = rep.create.render_product(str(camera_prim_path), (640, 480), name="go2_rgb", force_new=True)
```

### Object prim paths to label, by scene

Apply USD `Semantics` class labels to exactly these prims (the whole Xform
subtree at each path -- don't dig into individual child meshes), using the
class names given. These are the real, already-built objects in each scene;
do not add, rename, or move anything -- see `scenes/room_scene.py` and
`scenes/garage_scene.py` in the project for how each is authored.

**`RoomScene` (`--scene room`)**

| Prim path | Class name |
|---|---|
| `/World/Room/TableA` | `table` |
| `/World/Room/TableB` | `table` |
| `/World/Room/ChairA1` | `chair` |
| `/World/Room/ChairA2` | `chair` |
| `/World/Room/ChairB1` | `chair` |
| `/World/Room/ChairB2` | `chair` |
| `/World/Room/ObstacleBox` | `obstacle_box` |

(`/World/Room/Wall*` are plain primitive wall colliders, not detection targets
-- leave them unlabeled.)

**`GarageScene` (`--scene garage`)**

| Prim path | Class name |
|---|---|
| `/World/Garage/Door` | `door` |
| `/World/Garage/CabinetA` | `cabinet` |
| `/World/Garage/PalletA` | `pallet` |
| `/World/Garage/PalletB` | `pallet` |
| `/World/Garage/KLTBinA` | `klt_bin` |
| `/World/Garage/KLTBinB` | `klt_bin` |
| `/World/Garage/DollyA` | `dolly` |
| `/World/Garage/TrafficConeA` | `traffic_cone` |
| `/World/Garage/TrafficConeB` | `traffic_cone` |
| `/World/Garage/WetFloorSignA` | `wet_floor_sign` |

(`/World/Garage/Wall*` are plain primitive wall colliders, not detection targets
-- leave them unlabeled. `Door` **is** labeled -- it's a real closed door leaf,
not a wall segment.)

Your `classes.txt` (and `class_id` indices used in the YOLO label lines) should
be the union of class names actually used by whichever scene `--scene` selects
for that run, in a fixed, stable order you pick once and document -- don't let
the order vary run to run.
