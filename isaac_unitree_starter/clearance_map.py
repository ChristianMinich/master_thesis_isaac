"""Where the Go2 can stand in a scene: distance to the nearest obstacle, on a 10 cm grid.

Built once from the ray-cast scene geometry, so it works for any bounded registered scene.
Used to pick spawns, goals and stand-off points, and to route around furniture. The world model
never sees it, only the next point to head for (`Route.waypoint`).
"""

from __future__ import annotations

import heapq
import math
import random

import numpy as np
from scipy.ndimage import distance_transform_edt

CELL_M = 0.1
OBSTACLE_HEIGHT_M = 0.08
PASSABLE_M, COMFORTABLE_M = 0.28, 0.5  # clearance the Go2 needs, and prefers
TIGHT_COST = 30.0  # squeezing through less than that: only to get out of a tight spot
CEILING_M = 1.5  # look down from here: table tops count as obstacles, lamps above do not


class ClearanceMap:
    def __init__(self, heights: np.ndarray, origin: tuple[float, float], floor_z: float) -> None:
        """`heights[i, j]` is the surface height at origin + (i, j) * CELL_M."""
        blocked = np.abs(heights - floor_z) > OBSTACLE_HEIGHT_M  # a hole is as impassable as a box
        padded = np.pad(blocked, 1, constant_values=True)
        self.clearance = distance_transform_edt(~padded)[1:-1, 1:-1] * CELL_M
        self.origin = np.asarray(origin, dtype=float)

    @classmethod
    def from_scanner(cls, scanner, bounds_half_extent: tuple[float, float], floor_z: float = 0.0) -> ClearanceMap:
        xs, ys = (np.arange(-half, half + CELL_M / 2, CELL_M) for half in bounds_half_extent)
        gx, gy = np.meshgrid(xs, ys, indexing="ij")
        heights = scanner.heights_at(np.column_stack([gx.ravel(), gy.ravel()]), floor_z + CEILING_M)
        return cls(heights.cpu().numpy().reshape(gx.shape), (xs[0], ys[0]), floor_z)

    def at(self, xy) -> float:
        i, j = np.rint((np.asarray(xy, dtype=float) - self.origin) / CELL_M).astype(int)
        inside = 0 <= i < self.clearance.shape[0] and 0 <= j < self.clearance.shape[1]
        return float(self.clearance[i, j]) if inside else 0.0

    def sample(self, rng: random.Random, clearance: float) -> tuple[float, float]:
        cells = np.argwhere(self.clearance >= clearance)
        if not len(cells):
            raise RuntimeError(f"no floor in this scene is {clearance} m clear of obstacles")
        x, y = self.origin + cells[rng.randrange(len(cells))] * CELL_M
        return float(x), float(y)

    def line_clearance(self, a, b) -> float:
        """Smallest clearance along the straight line from a to b."""
        a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
        steps = max(2, math.ceil(np.linalg.norm(b - a) / CELL_M) + 1)
        return min(self.at(a + t * (b - a)) for t in np.linspace(0.0, 1.0, steps))

    def routes_from(self, start) -> Route:
        """Cheapest ways from `start` to everywhere, preferring to keep clear of obstacles."""
        clearance = self.clearance
        factor = np.interp(clearance, (PASSABLE_M, COMFORTABLE_M), (3.0, 1.0))
        factor[clearance < PASSABLE_M] = TIGHT_COST
        cost = np.full(clearance.shape, np.inf)
        previous = np.full((*clearance.shape, 2), -1, dtype=int)
        first = tuple(np.clip(np.rint((np.asarray(start, dtype=float) - self.origin) / CELL_M).astype(int), 0, np.array(cost.shape) - 1))
        cost[first] = 0.0
        queue = [(0.0, first)]
        while queue:
            so_far, (i, j) = heapq.heappop(queue)
            if so_far > cost[i, j]:
                continue
            for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)):
                a, b = i + di, j + dj
                if not (0 <= a < cost.shape[0] and 0 <= b < cost.shape[1]) or clearance[a, b] <= 0.0:
                    continue
                total = so_far + CELL_M * math.hypot(di, dj) * factor[a, b]
                if total < cost[a, b]:
                    cost[a, b], previous[a, b] = total, (i, j)
                    heapq.heappush(queue, (total, (a, b)))
        return Route(self, tuple(float(v) for v in start), cost, previous)


class Route:
    """Result of `ClearanceMap.routes_from`."""

    def __init__(self, grid: ClearanceMap, start, cost: np.ndarray, previous: np.ndarray) -> None:
        self._grid, self._start, self._cost, self._previous = grid, start, cost, previous

    def _cell(self, xy) -> tuple[int, int]:
        cell = np.rint((np.asarray(xy, dtype=float) - self._grid.origin) / CELL_M).astype(int)
        return tuple(np.clip(cell, 0, np.array(self._cost.shape) - 1))

    def cost_to(self, xy) -> float:
        """Walking distance in metres, longer where it is tight; inf if there is no way."""
        return float(self._cost[self._cell(xy)])

    def path_to(self, goal) -> list[tuple[float, float]]:
        """Points every 10 cm from the start to `goal`; just the goal if there is no way."""
        cell = self._cell(goal)
        if not math.isfinite(self._cost[cell]):
            return [tuple(goal)]
        cells = []
        while cell[0] >= 0:
            cells.append(cell)
            cell = tuple(self._previous[cell])
        points = [tuple((self._grid.origin + np.array(c) * CELL_M).tolist()) for c in cells[-2:0:-1]]
        return [*points, tuple(goal)]

    def waypoint(self, goal) -> tuple[float, float]:
        """The furthest point of the way to `goal` that can be walked to in a straight line."""
        path = self.path_to(goal)
        for point in reversed(path):
            length = math.dist(self._start, point)
            if length < 0.4:
                return point
            t = 0.3 / length  # the robot may already stand close to something
            begin = tuple(s + t * (p - s) for s, p in zip(self._start, point))
            needed = min(PASSABLE_M, self._grid.at(point) - 1e-9)
            if self._grid.line_clearance(begin, point) >= needed > 0.0:
                return point
        return path[min(4, len(path) - 1)]
