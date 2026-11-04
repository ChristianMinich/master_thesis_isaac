import pytest

from navbench.domain.task import EpisodeOutcome, TerminationReason
from navbench.eval.harness import run_eval
from navbench.eval.schema import METRIC_SCHEMA, MetricSchemaError, validate


def _outcome(**overrides) -> EpisodeOutcome:
    base = dict(
        episode_success=True,
        target_found=True,
        valid_viewpoint_reached=True,
        inspection_correct=True,
        termination_reason=TerminationReason.SUCCESS,
        collision=False,
        near_collision=False,
        collisions=0,
        path_length_m=5.0,
        geodesic_reference_m=5.0,
        completion_time_s=20.0,
        energy_proxy=0.0,
        viewpoints_captured=1,
        viewpoints_required=1,
        visibility_frames=3,
        time_to_first_detection_s=10.0,
        instance_match_correct=True,
        condition_label_gt="normal",
        condition_label_pred="normal",
    )
    base.update(overrides)
    return EpisodeOutcome(**base)


def test_validate_rejects_missing_key() -> None:
    metrics = dict(METRIC_SCHEMA)
    metrics.pop("spl")
    with pytest.raises(MetricSchemaError):
        validate(metrics)


def test_validate_rejects_extra_key() -> None:
    metrics = {k: 0 for k in METRIC_SCHEMA}
    metrics["unexpected_metric"] = 1
    with pytest.raises(MetricSchemaError):
        validate(metrics)


def test_validate_accepts_exact_key_set() -> None:
    validate({k: 0 for k in METRIC_SCHEMA})


def test_run_eval_empty_raises() -> None:
    with pytest.raises(ValueError):
        run_eval([])


def test_run_eval_all_success_is_perfect() -> None:
    outcomes = [_outcome(), _outcome()]
    metrics = run_eval(outcomes)
    assert metrics["episode_count"] == 2
    assert metrics["inspection_success_rate"] == 1.0
    assert metrics["navigation_success_rate"] == 1.0
    assert metrics["spl"] == 1.0
    assert metrics["wrong_target_rate"] == 0.0
    assert metrics["collision_rate_per_100m"] == 0.0
    assert metrics["fall_rate_per_1000"] == 0.0


def test_run_eval_mixed_outcomes() -> None:
    success = _outcome()
    wrong_target = _outcome(
        episode_success=False,
        inspection_correct=False,
        instance_match_correct=False,
        termination_reason=TerminationReason.WRONG_TARGET,
    )
    fall = _outcome(
        episode_success=False,
        target_found=False,
        valid_viewpoint_reached=False,
        inspection_correct=False,
        instance_match_correct=False,
        termination_reason=TerminationReason.INSTABILITY,
        path_length_m=2.0,
        geodesic_reference_m=5.0,
    )
    collision = _outcome(
        episode_success=False,
        target_found=False,
        valid_viewpoint_reached=False,
        inspection_correct=False,
        instance_match_correct=False,
        termination_reason=TerminationReason.COLLISION,
        collision=True,
        collisions=2,
        path_length_m=4.0,
        geodesic_reference_m=5.0,
    )
    metrics = run_eval([success, wrong_target, fall, collision])
    assert metrics["episode_count"] == 4
    assert metrics["inspection_success_rate"] == pytest.approx(0.25)
    assert metrics["wrong_target_rate"] == pytest.approx(0.25)
    assert metrics["fall_rate_per_1000"] == pytest.approx(250.0)
    total_path = 5.0 + 5.0 + 2.0 + 4.0
    assert metrics["collision_rate_per_100m"] == pytest.approx(2 / total_path * 100.0)
