import random

import pytest

from navbench.domain.semantics import EvidenceKind, InstanceRegistry, SemanticInstance
from navbench.domain.types import AABB, Pose
from navbench.episodes.goal import (
    Goal,
    GoalType,
    sample_category_goal,
    sample_tag_goal,
    same_class_distractors,
)


def _instance(uid: int, semantic_class: str, instance_id: str) -> SemanticInstance:
    pose = Pose.from_xy_yaw(float(uid), 0.0, 0.0)
    return SemanticInstance(
        instance_uid=uid,
        instance_id=instance_id,
        semantic_class=semantic_class,
        instance_name=f"{semantic_class}_{instance_id}",
        prim_path=f"/World/{semantic_class}_{instance_id}",
        pose=pose,
        bbox=AABB.from_points([pose.position]),
        inspectable=True,
        evidence=(EvidenceKind.LABEL_PLATE,),
    )


def _registry() -> InstanceRegistry:
    return InstanceRegistry(
        [
            _instance(0, "fire_extinguisher", "0"),
            _instance(1, "fire_extinguisher", "1"),
            _instance(2, "electrical_cabinet", "0"),
        ]
    )


def test_sample_category_goal_targets_any_inspectable_instance() -> None:
    registry = _registry()
    goal, target = sample_category_goal(registry, random.Random(0))
    assert goal.goal_type == GoalType.CATEGORY
    assert goal.value == target.semantic_class
    assert target in registry.instances


def test_sample_category_goal_empty_registry_raises() -> None:
    with pytest.raises(ValueError):
        sample_category_goal(InstanceRegistry(), random.Random(0))


def test_sample_tag_goal_encodes_instance_id() -> None:
    registry = _registry()
    goal, target = sample_tag_goal(registry, random.Random(1))
    assert goal.goal_type == GoalType.TAG
    assert goal.value == f"{target.semantic_class} {target.instance_id}"


def test_goal_dict_round_trip() -> None:
    goal = Goal(GoalType.TAG, "fire_extinguisher 0", "fire_extinguisher")
    assert Goal.from_dict(goal.to_dict()) == goal


def test_same_class_distractors_excludes_target_and_other_classes() -> None:
    registry = _registry()
    target = registry.by_name("fire_extinguisher_0")
    distractors = same_class_distractors(registry, target)
    assert [d.instance_name for d in distractors] == ["fire_extinguisher_1"]
