"""The shared LiDAR conversion, on hand-made buffers -- needs only the sensor module's one function."""

from __future__ import annotations

import ast
from pathlib import Path
from types import SimpleNamespace

import numpy as np

SOURCE = Path(__file__).resolve().parents[2] / "isaac_unitree_starter/robots/go2/sensor_manager.py"


def _lidar_points():
    """sensor_manager imports Isaac Sim, so lift out just the function under test."""
    tree = ast.parse(SOURCE.read_text(encoding="utf-8"))
    node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "lidar_points")
    scope = {"np": np}
    exec(compile(ast.Module([node], []), str(SOURCE), "exec"), scope)
    return scope["lidar_points"]


def _buffer(kind: str, x, y, z):
    return SimpleNamespace(numElements=len(x), x=x, y=y, z=z, elementsCoordsType=SimpleNamespace(name=kind))


def test_spherical_buffer_holds_azimuth_elevation_range():
    points = _lidar_points()(_buffer("SPHERICAL", [0.0, 90.0, 0.0], [0.0, 0.0, -90.0], [2.0, 3.0, 0.4]))
    np.testing.assert_allclose(points, [[2, 0, 0], [0, 3, 0], [0, 0, -0.4]], atol=1e-6)


def test_cartesian_buffer_is_unchanged():
    points = _lidar_points()(_buffer("CARTESIAN", [1.0], [2.0], [3.0]))
    np.testing.assert_allclose(points, [[1, 2, 3]])
