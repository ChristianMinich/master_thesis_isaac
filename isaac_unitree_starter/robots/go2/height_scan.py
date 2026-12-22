"""Ray-cast terrain height scan around the robot, for the rough-terrain locomotion policy.

Works for any registered scene: every static collider on the stage is triangulated once
into a single Warp mesh, which is then ray-cast each policy step (the same approach Isaac
Lab's RayCaster takes). Call `HeightScanner.from_stage()` after the scene is built.

This reads simulator geometry, not a sensor. It feeds only the frozen low-level gait;
nothing derived from it is recorded as a world-model input.
"""

from __future__ import annotations

import numpy as np
import omni.usd
import warp as wp
from pxr import Usd, UsdGeom, UsdPhysics

# Isaac Lab `Isaac-Velocity-Rough-Unitree-Go2-v0` scan: 1.6 x 1.0 m at 0.1 m, x varying fastest.
GRID_X = np.linspace(-0.8, 0.8, 17)
GRID_Y = np.linspace(-0.5, 0.5, 11)
NUM_RAYS = GRID_X.size * GRID_Y.size
HEIGHT_OFFSET = 0.5
# Start rays just above the robot rather than Isaac Lab's 20 m, so ceilings aren't hit indoors.
RAY_START_ABOVE_BASE = 0.6
MAX_RAY_LENGTH = 5.0

_CUBE_CORNERS = np.array([[x, y, z] for x in (-0.5, 0.5) for y in (-0.5, 0.5) for z in (-0.5, 0.5)])
_CUBE_QUADS = ((0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3))
_PLANE_HALF_EXTENT = 200.0


@wp.kernel
def _cast_down(mesh: wp.uint64, starts: wp.array(dtype=wp.vec3), max_dist: float, out: wp.array(dtype=float)):
    i = wp.tid()
    hit = wp.mesh_query_ray(mesh, starts[i], wp.vec3(0.0, 0.0, -1.0), max_dist)
    out[i] = wp.where(hit.result, starts[i][2] - hit.t, starts[i][2] - max_dist)


def _fan(quads) -> list[tuple[int, int, int]]:
    return [(q[0], q[k], q[k + 1]) for q in quads for k in range(1, len(q) - 1)]


def _triangulate(prim) -> tuple[np.ndarray, np.ndarray] | None:
    """Local-space (vertices, triangles) of one collider prim, or None if unsupported."""
    if prim.IsA(UsdGeom.Cube):
        size = float(UsdGeom.Cube(prim).GetSizeAttr().Get() or 2.0)
        return _CUBE_CORNERS * size, np.array(_fan(_CUBE_QUADS))
    if prim.IsA(UsdGeom.Mesh):
        mesh = UsdGeom.Mesh(prim)
        points, counts, indices = (
            mesh.GetPointsAttr().Get(), mesh.GetFaceVertexCountsAttr().Get(), mesh.GetFaceVertexIndicesAttr().Get(),
        )
        if not points or not counts:
            return None
        faces = np.split(np.asarray(indices), np.cumsum(counts)[:-1])
        return np.asarray(points, dtype=np.float64), np.array(_fan(faces))
    if prim.IsA(UsdGeom.Plane):
        e = _PLANE_HALF_EXTENT
        return np.array([[-e, -e, 0], [e, -e, 0], [e, e, 0], [-e, e, 0]], dtype=np.float64), np.array(_fan([(0, 1, 2, 3)]))
    return None


def _is_collider(prim) -> bool:
    while prim and not prim.IsPseudoRoot():
        if prim.HasAPI(UsdPhysics.CollisionAPI):
            return UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get() is not False
        prim = prim.GetParent()
    return False


class HeightScanner:
    def __init__(self, vertices: np.ndarray, triangles: np.ndarray, device: str) -> None:
        self._device = device
        self._mesh = wp.Mesh(
            points=wp.array(vertices.astype(np.float32), dtype=wp.vec3, device=device),
            indices=wp.array(triangles.astype(np.int32).reshape(-1), dtype=int, device=device),
        )
        gx, gy = np.meshgrid(GRID_X, GRID_Y, indexing="xy")
        self._grid = np.stack([gx.ravel(), gy.ravel()], axis=-1)

    @classmethod
    def from_stage(cls, device: str, exclude_prefix: str | tuple[str, ...], include: tuple[str, ...] = ()) -> HeightScanner:
        """Triangulate every collider not under `exclude_prefix` (at least the robot itself).

        `include` adds prims that do not collide.
        """
        stage = omni.usd.get_context().get_stage()
        cache = UsdGeom.XformCache()
        vertices, triangles, offset = [], [], 0
        for prim in Usd.PrimRange(stage.GetPseudoRoot(), Usd.TraverseInstanceProxies()):
            path = prim.GetPath().pathString
            if path.startswith(exclude_prefix) or not (path in include or _is_collider(prim)):
                continue
            geometry = _triangulate(prim)
            if geometry is None:
                continue
            local, tris = geometry
            matrix = np.array(cache.GetLocalToWorldTransform(prim))  # USD: row vectors
            if prim.IsA(UsdGeom.Plane):
                # Physics planes are infinite whatever their scale; default_environment.usd's is 0.01.
                matrix[:3, :3] /= np.linalg.norm(matrix[:3, :3], axis=1, keepdims=True)
            vertices.append(local @ matrix[:3, :3] + matrix[3, :3])
            triangles.append(tris + offset)
            offset += len(local)
        if not vertices:
            raise RuntimeError("no static colliders on the stage -- build the scene before the height scanner")
        return cls(np.concatenate(vertices), np.concatenate(triangles), device)

    def scan(self, position: np.ndarray, yaw: float) -> "torch.Tensor":
        """Policy-convention scan: base height above each hit minus 0.5, clipped to [-1, 1]."""
        base = float(position[2])
        heights = self._ground_heights(position[:2], yaw, base + RAY_START_ABOVE_BASE)
        # Table tops and walls are not ground. Told about them, the gait (trained on steps up to
        # 23 cm) tries to climb and topples; give it the surrounding ground there instead.
        tall = heights > base
        if tall.any() and not tall.all():
            heights = heights.where(~tall, heights[~tall].median())
        return (base - heights - HEIGHT_OFFSET).clamp(-1.0, 1.0)

    def highest_ground(self, xy, from_z: float) -> float:
        """Highest surface in the robot-sized patch around `xy`, for spawning without overlap."""
        return float(self._ground_heights(np.asarray(xy), 0.0, from_z).max())

    def _ground_heights(self, xy: np.ndarray, yaw: float, from_z: float) -> "torch.Tensor":
        c, s = np.cos(yaw), np.sin(yaw)
        return self.heights_at(self._grid @ np.array([[c, s], [-s, c]]) + xy, from_z)

    def heights_at(self, points: np.ndarray, from_z: float) -> "torch.Tensor":
        """Height of the first surface below `from_z` at each (x, y) of `points`."""
        starts = np.column_stack([points, np.full(len(points), from_z)]).astype(np.float32)
        heights = wp.zeros(len(points), dtype=float, device=self._device)
        wp.launch(
            _cast_down, dim=len(points),
            inputs=[self._mesh.id, wp.array(starts, dtype=wp.vec3, device=self._device), MAX_RAY_LENGTH],
            outputs=[heights], device=self._device,
        )
        return wp.to_torch(heights)
