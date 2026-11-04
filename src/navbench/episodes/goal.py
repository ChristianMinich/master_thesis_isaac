"""Goal specification and sampling.

BENCHMARK_SPEC.md "How the goal is given". Only the two Must-priority goal
types are implemented: asset category (standard ObjectNav) and asset tag (one
instance, identified by its registered ``instance_id``). Image and language
goals are deferred (see PLAN_BENCHMARK.md) -- they need a rendered reference
image / an NLP parser respectively, neither of which exists yet.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from enum import Enum

from navbench.domain.semantics import InstanceRegistry, SemanticInstance


class GoalType(Enum):
    """Which BENCHMARK_SPEC goal type this ``Goal`` carries."""

    CATEGORY = "category"
    TAG = "tag"


@dataclass(frozen=True)
class Goal:
    """A resolved navigation/inspection goal.

    Attributes:
        goal_type: How the goal was specified.
        value: The semantic class (``CATEGORY``) or ``f"{class} {instance_id}"``
            tag text (``TAG``) an operator would actually type/say.
        semantic_class: The target's semantic class, always known even for a
            tag goal (needed to find same-class distractors).
    """

    goal_type: GoalType
    value: str
    semantic_class: str

    def to_dict(self) -> dict[str, str]:
        """Return a JSON-serializable mapping."""
        return {
            "goal_type": self.goal_type.value,
            "value": self.value,
            "semantic_class": self.semantic_class,
        }

    @staticmethod
    def from_dict(data: dict[str, str]) -> Goal:
        """Inverse of :meth:`to_dict`."""
        return Goal(GoalType(data["goal_type"]), data["value"], data["semantic_class"])


def sample_category_goal(
    registry: InstanceRegistry, rng: random.Random
) -> tuple[Goal, SemanticInstance]:
    """Sample a category goal: any inspectable instance's class is a valid target.

    Under a category goal there is no single "correct" instance -- per
    BENCHMARK_SPEC, success means reaching *any* instance of the requested
    class, matching standard ObjectNav semantics. The returned instance is the
    nearest-in-generation-order candidate used to compute the shortest-path
    distance bin; every same-class instance still counts as a valid stop.

    Raises:
        ValueError: if the registry has no inspectable instances.
    """
    candidates = registry.inspectable()
    if not candidates:
        raise ValueError("registry has no inspectable instances to sample a goal from")
    target = rng.choice(candidates)
    goal = Goal(GoalType.CATEGORY, target.semantic_class, target.semantic_class)
    return goal, target


def sample_tag_goal(
    registry: InstanceRegistry, rng: random.Random
) -> tuple[Goal, SemanticInstance]:
    """Sample a tag goal: exactly one registered instance is correct.

    Raises:
        ValueError: if the registry has no inspectable instances.
    """
    candidates = registry.inspectable()
    if not candidates:
        raise ValueError("registry has no inspectable instances to sample a goal from")
    target = rng.choice(candidates)
    value = f"{target.semantic_class} {target.instance_id}"
    goal = Goal(GoalType.TAG, value, target.semantic_class)
    return goal, target


def same_class_distractors(
    registry: InstanceRegistry, target: SemanticInstance
) -> list[SemanticInstance]:
    """Return other instances of ``target``'s class -- all are valid stops for a
    category goal, and all are wrong-target candidates for a tag goal."""
    return registry.distractors(target)
