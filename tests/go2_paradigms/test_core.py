"""Pure-python tests for go2_paradigms.core -- no isaaclab dependency, run with plain
pytest. The isaaclab-dependent tests (test_obs_dims, test_reward_hash, ...) live
alongside them but are skipped unless isaaclab is importable -- see conftest-free
`pytest.importorskip` usage in those modules.
"""

from __future__ import annotations

import pytest
import torch

from go2_paradigms.core.interfaces import (
    DEPLOYABLE,
    DERIVED,
    FORBIDDEN,
    DeployabilityError,
    assert_deployable,
)
from go2_paradigms.core.registry import Registry
from go2_paradigms.core.seeding import SeedBundle, derive_seed
from go2_paradigms.core.types import ActionBatch, ObsBatch


class _FakeAgent:
    def __init__(self, terms: frozenset[str], requires_perception_stack: bool = False) -> None:
        self.arm_id = "TEST"
        self.control_hz = 50.0
        self._terms = terms
        self.requires_perception_stack = requires_perception_stack

    @property
    def deployed_input_terms(self) -> frozenset[str]:
        return self._terms


def test_deployable_derived_forbidden_are_disjoint():
    assert DEPLOYABLE & DERIVED == set()
    assert DEPLOYABLE & FORBIDDEN == set()
    assert DERIVED & FORBIDDEN == set()


def test_assert_deployable_accepts_clean_agent():
    assert_deployable(_FakeAgent(frozenset({"base_ang_vel", "joint_pos_rel"})))


def test_assert_deployable_rejects_forbidden_term():
    with pytest.raises(DeployabilityError):
        assert_deployable(_FakeAgent(frozenset({"base_ang_vel", "base_lin_vel"})))


def test_assert_deployable_requires_perception_stack_flag_for_derived_term():
    with pytest.raises(DeployabilityError):
        assert_deployable(_FakeAgent(frozenset({"height_scan"})))
    assert_deployable(_FakeAgent(frozenset({"height_scan"}), requires_perception_stack=True))


def test_assert_deployable_rejects_unclassified_term():
    with pytest.raises(DeployabilityError):
        assert_deployable(_FakeAgent(frozenset({"some_unclassified_term"})))


def test_registry_round_trip():
    reg: Registry = Registry("thing")

    @reg.register("a")
    class A:
        pass

    assert reg.get("a") is A
    assert isinstance(reg.build("a"), A)
    assert reg.names() == ["a"]
    with pytest.raises(KeyError):
        reg.get("missing")


def test_registry_rejects_conflicting_registration():
    reg: Registry = Registry("thing")

    @reg.register("a")
    class A:
        pass

    with pytest.raises(ValueError):

        @reg.register("a")
        class B:
            pass


def test_derive_seed_is_deterministic_and_namespace_separated():
    assert derive_seed(123, "lighting") == derive_seed(123, "lighting")
    assert derive_seed(123, "lighting") != derive_seed(123, "materials")
    assert derive_seed(123, "x") != derive_seed(124, "x")


def test_seed_bundle_child_is_independent_stream():
    root = SeedBundle(42)
    child_a = root.child("terrain", "train")
    child_b = root.child("terrain", "eval")
    assert child_a.master_seed != child_b.master_seed
    assert child_a.master_seed == root.seed_for("terrain", "train")


def test_obs_batch_group_access():
    groups = {"policy_blind": torch.zeros(4, 495), "critic": torch.zeros(4, 263)}
    batch = ObsBatch(groups)
    assert batch.num_envs == 4
    assert batch["policy_blind"].shape == (4, 495)
    assert "critic" in batch
    assert "policy_scan" not in batch


def test_action_batch_applied_prefers_processed():
    raw = torch.ones(2, 12)
    processed = torch.zeros(2, 12)
    assert torch.equal(ActionBatch(raw).applied(), raw)
    assert torch.equal(ActionBatch(raw, processed).applied(), processed)
