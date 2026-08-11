"""OrbitController: drives the Go2 in a continuous circular sweep around the
scene center, giving evenly-varied viewing angles around every object in the
scene -- a different data-collection bias than RandomWalkController's
free-roam wander (see controllers/registry.py for other movement policies).

Steers with a pure-pursuit heading toward a look-ahead point on the target
circle, so it converges onto the circle regardless of the robot's starting
position rather than requiring it to already be on the circle. Picks a new
random radius + direction periodically so successive orbits aren't identical
loops.
"""

from __future__ import annotations

import math
import random

import isaacsim.core.experimental.utils.transform as transform_utils
from isaacsim.core.deprecation_manager import import_module

FORWARD_SPEED = 0.6  # m/s while orbiting
MIN_RADIUS = 1.0  # meters
RADIUS_MARGIN = 1.0  # meters kept clear of the scene bounds, if bounded
DEFAULT_MAX_RADIUS = 2.5  # meters, used when the scene reports no bounds
LOOKAHEAD_ANGLE = 0.35  # radians ahead along the orbit direction, pure-pursuit aim point
HEADING_GAIN = 2.0
MAX_YAW_SPEED = 1.0  # rad/s
MIN_ORBIT_HOLD_S = 8.0
MAX_ORBIT_HOLD_S = 15.0


def _wrap_to_pi(angle: float) -> float:
    return (angle + math.pi) % (2 * math.pi) - math.pi


class OrbitController:
    """Generates a [v_x, v_y, w_z] command that circles the scene center."""

    def __init__(
        self,
        command_device: str,
        go2_controller,
        bounds_half_extent: tuple[float, float] | None = None,
        seed: int | None = None,
    ) -> None:
        self._device = command_device
        self._go2 = go2_controller
        self._rng = random.Random(seed)

        max_radius = DEFAULT_MAX_RADIUS
        if bounds_half_extent is not None:
            half_x, half_y = bounds_half_extent
            max_radius = max(MIN_RADIUS, min(half_x, half_y) - RADIUS_MARGIN)
        self._max_radius = max_radius

        self._radius = 0.0
        self._direction = 1.0
        self._time_until_change = 0.0
        self._pick_new_orbit()

    def _pick_new_orbit(self) -> None:
        self._radius = (
            self._rng.uniform(MIN_RADIUS, self._max_radius) if self._max_radius > MIN_RADIUS else self._max_radius
        )
        self._direction = self._rng.choice([-1.0, 1.0])
        self._time_until_change = self._rng.uniform(MIN_ORBIT_HOLD_S, MAX_ORBIT_HOLD_S)

    def _current_pose_2d(self) -> tuple[float, float, float]:
        """Return (x, y, yaw) of the robot base in world frame."""
        position, orientation = self._go2.policy.robot.get_world_poses()
        pos = position.numpy()[0]
        rot = transform_utils.quaternion_to_rotation_matrix(orientation).numpy()[0]
        yaw = math.atan2(rot[1, 0], rot[0, 0])
        return float(pos[0]), float(pos[1]), yaw

    def update(self, dt: float):
        """Advance the internal timer by dt and return the current command tensor."""
        torch = import_module("torch")

        self._time_until_change -= dt
        if self._time_until_change <= 0.0:
            self._pick_new_orbit()

        x, y, yaw = self._current_pose_2d()

        theta = math.atan2(y, x)
        look_theta = theta + self._direction * LOOKAHEAD_ANGLE
        target_x = self._radius * math.cos(look_theta)
        target_y = self._radius * math.sin(look_theta)

        desired_yaw = math.atan2(target_y - y, target_x - x)
        yaw_error = _wrap_to_pi(desired_yaw - yaw)
        w_z = max(-MAX_YAW_SPEED, min(MAX_YAW_SPEED, HEADING_GAIN * yaw_error))

        return torch.tensor([FORWARD_SPEED, 0.0, w_z], device=self._device)
