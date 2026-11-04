import math

import pytest

from navbench.domain.semantics import EvidenceKind, SemanticInstance
from navbench.domain.task import TerminationReason
from navbench.domain.types import AABB, Pose
from navbench.episodes.goal import Goal, GoalType
from navbench.sim.scoring import BENCHMARK_SUCCESS_CRITERIA, InspectionScorer, ScoringConfig


def _instance(name: str, x: float, y: float, semantic_class: str = "fire_extinguisher"):
    pose = Pose.from_xy_yaw(x, y, 0.0)
    return SemanticInstance(
        instance_uid=hash(name) & 0xFFFF,
        instance_id=name,
        semantic_class=semantic_class,
        instance_name=name,
        prim_path=f"/World/{name}",
        pose=pose,
        bbox=AABB.from_points([pose.position]),
        inspectable=True,
        evidence=(EvidenceKind.LABEL_PLATE,),
    )


def _scorer(goal_type: GoalType, target, candidates) -> InspectionScorer:
    goal = Goal(goal_type, target.semantic_class, target.semantic_class)
    cfg = ScoringConfig(
        goal=goal,
        target=target,
        same_class_candidates=candidates,
        geodesic_reference_m=5.0,
    )
    return InspectionScorer(cfg)


def test_category_goal_success_when_in_band_and_stopped() -> None:
    target = _instance("fire_extinguisher_0", 5.0, 0.0)
    scorer = _scorer(GoalType.CATEGORY, target, (target,))
    # Far away: not yet in band.
    assert scorer.step(Pose.from_xy_yaw(0.0, 0.0, 0.0), dt_s=0.2) is None
    # Close and facing the target, held for enough frames, then STOP.
    close_pose = Pose.from_xy_yaw(4.5, 0.0, 0.0)
    for _ in range(BENCHMARK_SUCCESS_CRITERIA.required_hold_frames):
        outcome = scorer.step(close_pose, dt_s=0.2)
    outcome = scorer.step(close_pose, dt_s=0.2, stop_requested=True)
    assert outcome is not None
    assert outcome.episode_success is True
    assert outcome.termination_reason == TerminationReason.SUCCESS
    assert outcome.target_found is True


def test_tag_goal_wrong_target_when_stopping_at_distractor() -> None:
    target = _instance("fire_extinguisher_0", 5.0, 0.0)
    distractor = _instance("fire_extinguisher_1", 2.0, 0.0)
    scorer = _scorer(GoalType.TAG, target, (target, distractor))
    close_to_distractor = Pose.from_xy_yaw(1.5, 0.0, 0.0)
    for _ in range(BENCHMARK_SUCCESS_CRITERIA.required_hold_frames):
        scorer.step(close_to_distractor, dt_s=0.2)
    outcome = scorer.step(close_to_distractor, dt_s=0.2, stop_requested=True)
    assert outcome is not None
    assert outcome.episode_success is False
    assert outcome.termination_reason == TerminationReason.WRONG_TARGET
    assert outcome.target_found is True
    assert outcome.instance_match_correct is False


def test_fall_terminates_with_instability() -> None:
    target = _instance("fire_extinguisher_0", 5.0, 0.0)
    scorer = _scorer(GoalType.CATEGORY, target, (target,))
    outcome = scorer.step(Pose.from_xy_yaw(0.0, 0.0, 0.0), dt_s=0.2, fell=True)
    assert outcome is not None
    assert outcome.termination_reason == TerminationReason.INSTABILITY
    assert outcome.episode_success is False


def test_collision_terminates_when_criteria_says_so() -> None:
    target = _instance("fire_extinguisher_0", 5.0, 0.0)
    scorer = _scorer(GoalType.CATEGORY, target, (target,))
    outcome = scorer.step(Pose.from_xy_yaw(0.0, 0.0, 0.0), dt_s=0.2, collided=True)
    assert outcome is not None
    assert outcome.termination_reason == TerminationReason.COLLISION
    assert outcome.collisions == 1


def test_timeout_when_elapsed_exceeds_max_episode_time() -> None:
    target = _instance("fire_extinguisher_0", 50.0, 0.0)
    scorer = _scorer(GoalType.CATEGORY, target, (target,))
    outcome = None
    elapsed = 0.0
    dt = 10.0
    while elapsed <= BENCHMARK_SUCCESS_CRITERIA.max_episode_time_s and outcome is None:
        outcome = scorer.step(Pose.from_xy_yaw(0.0, 0.0, 0.0), dt_s=dt)
        elapsed += dt
    assert outcome is not None
    assert outcome.termination_reason == TerminationReason.TIMEOUT


def test_step_after_done_raises() -> None:
    target = _instance("fire_extinguisher_0", 5.0, 0.0)
    scorer = _scorer(GoalType.CATEGORY, target, (target,))
    scorer.step(Pose.from_xy_yaw(0.0, 0.0, 0.0), dt_s=0.2, fell=True)
    with pytest.raises(RuntimeError):
        scorer.step(Pose.from_xy_yaw(0.0, 0.0, 0.0), dt_s=0.2)


def test_out_of_fov_bearing_not_in_band() -> None:
    # Target is close but behind the robot -- outside the camera's FOV/angle tolerance.
    target = _instance("fire_extinguisher_0", -1.0, 0.0)
    scorer = _scorer(GoalType.CATEGORY, target, (target,))
    outcome = scorer.step(Pose.from_xy_yaw(0.0, 0.0, 0.0), dt_s=0.2, stop_requested=True)
    assert outcome is not None
    assert outcome.termination_reason == TerminationReason.POLICY_TERMINATE
    assert outcome.episode_success is False
