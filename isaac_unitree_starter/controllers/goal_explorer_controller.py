"""Goal-seeking driver with deliberate command variety, for world-model data collection.

Mostly walks toward the scene's goal (so every part of a course gets visited), but
regularly holds a random command instead: a model trained only on straight-line walking
cannot learn what turning, strafing or slowing down does.
"""

from __future__ import annotations

import math
import random

SEEK_SPEED_RANGE = (0.6, 1.0)
EXPLORE_PROBABILITY = 0.4
EXPLORE_LOW, EXPLORE_HIGH = (-0.3, -0.3, -0.8), (1.0, 0.3, 0.8)
HOLD_RANGE_S = (0.6, 2.0)
HEADING_GAIN = 1.5
MAX_YAW_SPEED = 0.8


class GoalExplorerController:
    def __init__(self, goal_position: list[float], explore: bool = True, seed: int | None = None) -> None:
        self._goal = goal_position
        self._explore = explore
        self._rng = random.Random(seed)
        self._time_left = 0.0
        self._random_command: list[float] | None = None
        self._speed = SEEK_SPEED_RANGE[1]

    def set_goal(self, goal_position) -> None:
        self._goal = goal_position

    def command(self, dt: float, x: float, y: float, yaw: float) -> list[float]:
        self._time_left -= dt
        if self._explore and self._time_left <= 0.0:
            self._time_left = self._rng.uniform(*HOLD_RANGE_S)
            self._speed = self._rng.uniform(*SEEK_SPEED_RANGE)
            exploring = self._rng.random() < EXPLORE_PROBABILITY
            self._random_command = (
                [self._rng.uniform(lo, hi) for lo, hi in zip(EXPLORE_LOW, EXPLORE_HIGH)] if exploring else None
            )
        if self._random_command is not None:
            return self._random_command
        error = math.atan2(self._goal[1] - y, self._goal[0] - x) - yaw
        error = (error + math.pi) % (2 * math.pi) - math.pi
        yaw_rate = max(-MAX_YAW_SPEED, min(MAX_YAW_SPEED, HEADING_GAIN * error))
        return [self._speed * max(0.0, math.cos(error)), 0.0, yaw_rate]
