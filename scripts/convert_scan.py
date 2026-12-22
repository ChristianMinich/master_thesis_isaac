"""Turn a textured room scan (Artec OBJ export: millimetres, Z up) into a USD the scenes can load.

    python scripts/convert_scan.py "F:/Artec Exports/VR-Labor/VR-Labor.obj" "F:/Artec Exports/VR-Labor/VR-Labor_1.jpg" vr_lab

Writes assets/environment/<name>.usdc with /Scan/Visual (textured), /Scan/Obstacles (coarser,
invisible, collides) and /Scan/Floor (invisible, no collision: where floor was actually scanned;
walk on a flat collider instead, the tiny bumpy triangles give broken foot contacts), in metres, floor at z = 0, walls parallel to the axes, room centred on the origin.
Also writes <name>_plan.png, a top view for labelling objects. The scan itself is only read.

Needs meshoptimizer (`uv pip install --target F:/isaac6/tools meshoptimizer`, on PYTHONPATH).
"""

from __future__ import annotations

import argparse
import ctypes
import os
import shutil
import time
from pathlib import Path

os.environ.setdefault("OPENCV_IO_MAX_IMAGE_PIXELS", str(2**36))

import cv2
import meshoptimizer
import numpy as np

OUT_DIR = Path(__file__).resolve().parents[1] / "assets" / "environment"
CHUNK = 64 << 20
FLOOR_BAND_M = 0.04  # triangles entirely this close to z = 0 are floor

# meshoptimizer 0.2.30a0 leaves this function's C signature undeclared, so ctypes rejects the floats.
_ptr = ctypes.c_void_p
_simplify_uv = meshoptimizer.simplifier.lib.meshopt_simplifyWithAttributes
_simplify_uv.restype = ctypes.c_size_t
_simplify_uv.argtypes = [
    _ptr, _ptr, ctypes.c_size_t, _ptr, ctypes.c_size_t, ctypes.c_size_t, _ptr, ctypes.c_size_t, _ptr,
    ctypes.c_size_t, _ptr, ctypes.c_size_t, ctypes.c_float, ctypes.c_uint, _ptr,
]


def load_obj(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(positions, uvs, triangles as (F, 3, 2) of position/uv index) of a `v/vt` triangle OBJ."""
    positions, uvs, faces, tail = [], [], [], b""
    with open(path, "rb") as handle:
        while chunk := handle.read(CHUNK):
            chunk = tail + chunk
            cut = chunk.rfind(b"\n") + 1
            tail, lines = chunk[cut:], chunk[:cut].split(b"\n")
            v = [line[2:] for line in lines if line[:2] == b"v "]
            t = [line[3:] for line in lines if line[:3] == b"vt "]
            f = [line[2:].replace(b"/", b" ") for line in lines if line[:2] == b"f "]
            if v:
                positions.append(np.array(b" ".join(v).split(), dtype=np.float32).reshape(len(v), -1)[:, :3])
            if t:
                uvs.append(np.array(b" ".join(t).split(), dtype=np.float32).reshape(len(t), -1)[:, :2])
            if f:
                faces.append(np.array(b" ".join(f).split(), dtype=np.int32).reshape(len(f), 3, 2) - 1)
    return np.concatenate(positions), np.concatenate(uvs), np.concatenate(faces)


def normals_and_areas(p: np.ndarray, tri: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    n = np.cross(p[tri[:, 1]] - p[tri[:, 0]], p[tri[:, 2]] - p[tri[:, 0]])
    length = np.linalg.norm(n, axis=1)
    return n / np.maximum(length, 1e-12)[:, None], length / 2


def align(p: np.ndarray, tri: np.ndarray) -> np.ndarray:
    """Metres, floor at 0, walls along the axes, centred."""
    p = p / 1000.0
    n, area = normals_and_areas(p, tri)
    centers = p[tri].mean(1)
    floor = (n[:, 2] > 0.95) & (centers[:, 2] < p[:, 2].min() + 0.4)
    p[:, 2] -= np.median(centers[floor, 2])
    walls = np.abs(n[:, 2]) < 0.1
    angle = np.degrees(np.arctan2(n[walls, 1], n[walls, 0])) % 90
    histogram, edges = np.histogram(angle, 360, (0, 90), weights=area[walls])
    turn = -np.radians(edges[histogram.argmax()] + 0.125)
    c, s = np.cos(turn), np.sin(turn)
    p[:, :2] = p[:, :2] @ np.array([[c, s], [-s, c]])
    lo, hi = np.percentile(p[tri[floor]].reshape(-1, 3)[:, :2], (0.1, 99.9), axis=0)
    p[:, :2] -= (lo + hi) / 2
    print(f"turned {np.degrees(turn):.1f} deg; floor {hi[0] - lo[0]:.2f} x {hi[1] - lo[1]:.2f} m; height {p[:, 2].max():.2f} m")
    return p.astype(np.float32)


def compact(indices: np.ndarray, *arrays: np.ndarray):
    used, indices = np.unique(indices, return_inverse=True)
    return indices.reshape(-1, 3), *(a[used] for a in arrays)


def simplify(p: np.ndarray, tri: np.ndarray, count: int, uv: np.ndarray | None = None):
    flat, out = tri.reshape(-1).astype(np.uint32), np.zeros(tri.size, dtype=np.uint32)
    error = np.zeros(1, dtype=np.float32)
    if uv is None:
        n = meshoptimizer.simplify(out, flat, p, target_index_count=3 * count, target_error=1.0, result_error=error)
    else:
        n = meshoptimizer.simplify_with_attributes(
            out, flat, p, uv, np.array([1.0, 1.0], np.float32), target_index_count=3 * count, target_error=1.0, result_error=error
        )
    print(f"{len(tri):,} -> {n // 3:,} triangles, relative error {error[0]:.5f}")
    return out[:n]


def plan_view(path: Path, p, tri, uv, uv_tri, texture: np.ndarray, pixel=0.01, below=1.8) -> None:
    c, t = p[tri].mean(1), uv[uv_tri].mean(1)
    keep = c[:, 2] < below
    c, t = c[keep], t[keep]
    order = np.argsort(c[:, 2])
    lo = np.floor(c[:, :2].min(0))
    size = np.ceil((c[:, :2].max(0) - lo) / pixel).astype(int) + 1
    ij = ((c[order, :2] - lo) / pixel).astype(int)
    h, w = texture.shape[:2]
    image = np.zeros((size[0], size[1], 3), np.uint8)
    image[ij[:, 0], ij[:, 1]] = texture[
        np.clip((1 - t[order, 1]) * h, 0, h - 1).astype(int), np.clip(t[order, 0] * w, 0, w - 1).astype(int)
    ]
    image = image.transpose(1, 0, 2)[::-1].copy()
    for metre in range(int(lo[0]), int(lo[0] + size[0] * pixel) + 1):
        x = int((metre - lo[0]) / pixel)
        cv2.line(image, (x, 0), (x, image.shape[0]), (90, 90, 90), 1)
        cv2.putText(image, str(metre), (x + 3, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    for metre in range(int(lo[1]), int(lo[1] + size[1] * pixel) + 1):
        y = image.shape[0] - int((metre - lo[1]) / pixel)
        cv2.line(image, (0, y), (image.shape[1], y), (90, 90, 90), 1)
        cv2.putText(image, str(metre), (3, y - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    cv2.imwrite(str(path), image)


def write_usd(path: Path, texture: str, visual, obstacles, floor) -> None:
    from pxr import Sdf, Usd, UsdGeom, UsdPhysics, UsdShade, Vt

    path.unlink(missing_ok=True)
    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, "/Scan").GetPrim())

    def mesh(name: str, p: np.ndarray, tri: np.ndarray):
        prim = UsdGeom.Mesh.Define(stage, f"/Scan/{name}")
        prim.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(p))
        prim.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(tri.reshape(-1).astype(np.int32)))
        prim.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(tri), 3, np.int32)))
        prim.CreateSubdivisionSchemeAttr("none")
        prim.CreateDoubleSidedAttr(True)
        prim.CreateExtentAttr(Vt.Vec3fArray.FromNumpy(np.stack([p.min(0), p.max(0)])))
        return prim

    p, tri, uv = visual
    shown = mesh("Visual", p, tri)
    UsdGeom.PrimvarsAPI(shown).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, "vertex").Set(Vt.Vec2fArray.FromNumpy(uv))
    material = UsdShade.Material.Define(stage, "/Scan/Material")
    surface = UsdShade.Shader.Define(stage, "/Scan/Material/Surface")
    surface.CreateIdAttr("UsdPreviewSurface")
    surface.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.9)
    reader = UsdShade.Shader.Define(stage, "/Scan/Material/St")
    reader.CreateIdAttr("UsdPrimvarReader_float2")
    reader.CreateInput("varname", Sdf.ValueTypeNames.String).Set("st")
    image = UsdShade.Shader.Define(stage, "/Scan/Material/Texture")
    image.CreateIdAttr("UsdUVTexture")
    image.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(f"./{texture}")
    image.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(reader.CreateOutput("result", Sdf.ValueTypeNames.Float2))
    color = image.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
    surface.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(color)
    material.CreateSurfaceOutput().ConnectToSource(surface.CreateOutput("surface", Sdf.ValueTypeNames.Token))
    UsdShade.MaterialBindingAPI.Apply(shown.GetPrim()).Bind(material)

    mesh("Floor", *floor).CreateVisibilityAttr("invisible")
    solid = mesh("Obstacles", *obstacles)
    solid.CreateVisibilityAttr("invisible")
    UsdPhysics.CollisionAPI.Apply(solid.GetPrim())
    UsdPhysics.MeshCollisionAPI.Apply(solid.GetPrim()).CreateApproximationAttr("none")
    stage.GetRootLayer().Save()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("obj", type=Path)
    parser.add_argument("texture", type=Path)
    parser.add_argument("name")
    parser.add_argument("--visual-triangles", type=int, default=1_500_000)
    parser.add_argument("--collision-triangles", type=int, default=300_000)
    args = parser.parse_args()

    started = time.time()
    p, uv, faces = load_obj(args.obj)
    print(f"loaded {len(faces):,} triangles in {time.time() - started:.0f}s")
    p = align(p, faces[..., 0])
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    plan_view(OUT_DIR / f"{args.name}_plan.png", p, faces[..., 0], uv, faces[..., 1], cv2.imread(str(args.texture)))
    tri, solid_p = compact(simplify(p, faces[..., 0], args.collision_triangles), p)
    on_floor = (np.abs(solid_p[tri, 2]) < FLOOR_BAND_M).all(1)
    solids = [compact(tri[mask], solid_p)[::-1] for mask in (~on_floor, on_floor)]

    # One vertex per (position, uv) pair, so texture seams survive.
    key, inverse = np.unique(faces[..., 0].astype(np.int64) * len(uv) + faces[..., 1], return_inverse=True)
    p, uv, tri = p[key // len(uv)], uv[key % len(uv)], inverse.reshape(-1, 3)
    tri, p, uv = compact(simplify(p, tri, args.visual_triangles, uv), p, uv)

    texture = f"{args.name}{args.texture.suffix}"
    shutil.copyfile(args.texture, OUT_DIR / texture)
    write_usd(OUT_DIR / f"{args.name}.usdc", texture, (p, tri, uv), *solids)
    print(f"wrote {OUT_DIR / args.name}.usdc in {time.time() - started:.0f}s")


if __name__ == "__main__":
    main()
