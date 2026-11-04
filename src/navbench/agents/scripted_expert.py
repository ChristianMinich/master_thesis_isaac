"""Sensor-grounded scripted expert.

Not a research approach -- a minimum baseline (per
``go2_unified_inspection_dataset_and_model_pipelines.md`` §16: "Ground-truth
expert: privileged planner used only to establish an upper bound") used here
to prove the scene/episode/action/scoring/metrics loop actually works before
any real approach is built.

Previously read the target's ground-truth pose directly; now reads only
``sim.perception.SensorPerception`` -- the camera-grounded detection the real
harness provides (visible/bearing/distance only when the target is actually
in the camera's frame). When the target isn't visible, this agent falls back
to turning in place to scan for it, since it has no other information to act
on -- a crude stand-in for real exploration, not a frontier-search module.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from navbench.domain.action import ActionLimits, HighLevelAction
from navbench.sim.perception import SensorPerception

DEFAULT_LIMITS = ActionLimits()


@dataclass
class ScriptedExpertAgent:
    """Turn-toward-target-then-walk controller, stops once inside the success band.

    Attributes:
        success_distance_m: Stop requesting once within this range (should
            match ``sim.scoring.BENCHMARK_SUCCESS_CRITERIA.max_distance_m``).
        success_bearing_rad: ...and within this bearing error.
        forward_gain: m/s of forward command per metre of remaining distance.
        yaw_gain: rad/s of yaw command per radian of bearing error.
        search_yaw_rate: rad/s to turn in place while the target isn't visible.
    """

    success_distance_m: float = 1.0
    success_bearing_rad: float = math.radians(45.0)
    forward_gain: float = 0.6
    yaw_gain: float = 1.2
    search_yaw_rate: float = 0.5
    limits: ActionLimits = DEFAULT_LIMITS

    def act(self, perception: SensorPerception) -> HighLevelAction:
        """Return the next high-level command given this tick's sensor perception."""
        if not perception.target_visible:
            # Nothing to servo toward -- turn in place to scan for it.
            return HighLevelAction(cmd_yaw_rate_rps=self.search_yaw_rate)

        distance = perception.target_distance_m
        bearing = perception.target_bearing_rad

        if distance <= self.success_distance_m and abs(bearing) <= self.success_bearing_rad:
            return HighLevelAction(
                cmd_vx_mps=0.0, cmd_vy_mps=0.0, cmd_yaw_rate_rps=0.0, terminate_trigger=1.0
            )

        yaw_rate = self.yaw_gain * bearing
        # Full forward speed while roughly facing the target (within 90 deg);
        # taper only beyond that, rather than killing forward speed the
        # moment there's any bearing error at all -- found live that the
        # earlier "taper from the first degree of error" shape left the
        # robot nearly stationary, slowly turning in place, for most of a
        # long episode before bearing ever narrowed enough to move.
        half_pi = math.pi / 2.0
        if abs(bearing) <= half_pi:
            forward_scale = 1.0
        else:
            forward_scale = max(0.0, 1.0 - (abs(bearing) - half_pi) / half_pi)
        vx = self.forward_gain * min(distance, 3.0) * forward_scale
        action = HighLevelAction(cmd_vx_mps=vx, cmd_vy_mps=0.0, cmd_yaw_rate_rps=yaw_rate)
        return action.clipped(self.limits)
