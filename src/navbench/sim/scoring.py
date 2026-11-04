"""Ground-truth nav/inspection success scoring.

Pure geometry on ``navbench.domain`` types -- no Isaac imports, so this is
unit-testable without a simulator. Reuses ``domain.task.SuccessCriteria`` /
``ViewpointRequirement`` / ``EpisodeOutcome`` (built for the 3-viewpoint
``go2_unified`` rule) but reparameterizes them for BENCHMARK_SPEC's simpler
single-viewpoint ObjectNav rule:

    Navigation success: STOP within 1.0 m of the target's surface, target in
    camera view.
    Inspection success: navigation success + right instance (tag goals) +
    the target fills a minimum pixel height + viewing angle within 45 deg.

"Target in camera view" / "fills a minimum pixel height" are approximated
geometrically here (bearing within the camera's half-FOV, no raycast
occlusion or rendered-pixel check) -- a real visibility/occlusion test needs
a rendered or raycast check against the scene, deferred per PLAN_BENCHMARK.md.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from navbench.domain.semantics import SemanticInstance
from navbench.domain.task import EpisodeOutcome, SuccessCriteria, TerminationReason
from navbench.domain.types import Pose, wrap_angle
from navbench.episodes.goal import Goal, GoalType

BENCHMARK_SUCCESS_CRITERIA = SuccessCriteria(
    required_viewpoint_count=1,
    min_distance_m=0.3,
    max_distance_m=1.0,
    max_angle_error_rad=math.radians(45.0),
    min_visible_fraction=0.0,  # approximated by the FOV check below, see module docstring
    required_hold_frames=3,
    max_episode_time_s=120.0,
    collision_terminates=True,
    max_collisions=0,
    near_collision_margin_m=0.35,
)
"""BENCHMARK_SPEC's nav/inspection success rule, expressed as a SuccessCriteria."""


@dataclass
class ScoringConfig:
    """Per-episode scoring inputs that aren't part of the frozen criteria."""

    goal: Goal
    target: SemanticInstance
    same_class_candidates: tuple[SemanticInstance, ...]
    geodesic_reference_m: float
    camera_horizontal_fov_deg: float = 87.0
    criteria: SuccessCriteria = field(default_factory=lambda: BENCHMARK_SUCCESS_CRITERIA)


class InspectionScorer:
    """Tracks one episode's ground-truth state and produces its ``EpisodeOutcome``."""

    def __init__(self, config: ScoringConfig) -> None:
        self._cfg = config
        self._path_length_m = 0.0
        self._collisions = 0
        self._elapsed_s = 0.0
        self._last_pose: Pose | None = None
        self._frames_in_band = 0
        self._target_found = False
        self._best_match_correct = False
        self._time_to_first_detection_s: float | None = None
        self._done = False

    @property
    def done(self) -> bool:
        """Whether a terminal outcome has already been produced."""
        return self._done

    def _nearest_candidate(self, base_pose: Pose) -> tuple[SemanticInstance, float, float]:
        """Return ``(candidate, distance_m, bearing_rad)`` for the nearest same-class
        instance -- a category goal accepts any of them, a tag goal still needs the
        nearest one checked to decide whether a stop there is a wrong-target event."""
        best = min(
            self._cfg.same_class_candidates,
            key=lambda inst: base_pose.distance_to(inst.pose),
        )
        distance = base_pose.distance_to(best.pose)
        dx = best.pose.x - base_pose.x
        dy = best.pose.y - base_pose.y
        bearing = wrap_angle(math.atan2(dy, dx) - base_pose.yaw)
        return best, distance, bearing

    def _in_band(self, distance: float, bearing: float) -> bool:
        criteria = self._cfg.criteria
        half_fov = math.radians(self._cfg.camera_horizontal_fov_deg) / 2.0
        return (
            criteria.min_distance_m <= distance <= criteria.max_distance_m
            and abs(bearing) <= criteria.max_angle_error_rad
            and abs(bearing) <= half_fov
        )

    def step(
        self,
        base_pose: Pose,
        dt_s: float,
        *,
        collided: bool = False,
        fell: bool = False,
        stop_requested: bool = False,
    ) -> EpisodeOutcome | None:
        """Advance the episode by one decision tick.

        Returns the final ``EpisodeOutcome`` the first time a terminal
        condition is hit (collision, fall, timeout, or a STOP request),
        ``None`` on every non-terminal tick.

        Raises:
            RuntimeError: if called again after already producing an outcome.
        """
        if self._done:
            raise RuntimeError("step() called again after the episode already terminated")

        self._elapsed_s += dt_s
        if self._last_pose is not None:
            self._path_length_m += base_pose.distance_to(self._last_pose)
        self._last_pose = base_pose
        if collided:
            self._collisions += 1

        candidate, distance, bearing = self._nearest_candidate(base_pose)
        in_band = self._in_band(distance, bearing)
        if in_band:
            if not self._target_found:
                self._target_found = True
                self._time_to_first_detection_s = self._elapsed_s
            self._frames_in_band += 1
            self._best_match_correct = self._goal_matches(candidate)
        else:
            self._frames_in_band = 0

        criteria = self._cfg.criteria
        if fell:
            return self._finish(TerminationReason.INSTABILITY)
        if collided and criteria.collision_terminates:
            return self._finish(TerminationReason.COLLISION)
        if stop_requested:
            if self._frames_in_band >= criteria.required_hold_frames and self._best_match_correct:
                return self._finish(TerminationReason.SUCCESS)
            if self._target_found and not self._best_match_correct:
                return self._finish(TerminationReason.WRONG_TARGET)
            return self._finish(TerminationReason.POLICY_TERMINATE)
        if self._elapsed_s >= criteria.max_episode_time_s:
            return self._finish(TerminationReason.TIMEOUT)
        return None

    def _goal_matches(self, candidate: SemanticInstance) -> bool:
        if self._cfg.goal.goal_type == GoalType.CATEGORY:
            return candidate.semantic_class == self._cfg.goal.semantic_class
        return candidate.instance_name == self._cfg.target.instance_name

    def _finish(self, reason: TerminationReason) -> EpisodeOutcome:
        self._done = True
        valid_viewpoint = (
            self._frames_in_band >= self._cfg.criteria.required_hold_frames
            and self._best_match_correct
        )
        success = reason == TerminationReason.SUCCESS
        outcome = EpisodeOutcome(
            episode_success=success,
            target_found=self._target_found,
            valid_viewpoint_reached=valid_viewpoint,
            inspection_correct=success,
            termination_reason=reason,
            collision=self._collisions > 0,
            near_collision=False,
            collisions=self._collisions,
            path_length_m=self._path_length_m,
            geodesic_reference_m=self._cfg.geodesic_reference_m,
            completion_time_s=self._elapsed_s,
            energy_proxy=0.0,
            viewpoints_captured=1 if valid_viewpoint else 0,
            viewpoints_required=self._cfg.criteria.required_viewpoint_count,
            visibility_frames=self._frames_in_band,
            time_to_first_detection_s=self._time_to_first_detection_s,
            instance_match_correct=self._best_match_correct,
            condition_label_gt=self._cfg.target.condition_label,
            condition_label_pred=self._cfg.target.condition_label,
        )
        return outcome
