"""Pure-python tests for the agents that are still stubs -- no isaaclab/rsl_rl/FastTD3
needed since none of these import them at module scope. `FastTD3Agent` graduated out
of this file once it became a real implementation (PLAN.md Phase 2.3/2.4) -- it now
needs a live env to construct at all (it reads obs dims straight off `env`), so its
coverage lives in `tests/go2_paradigms/manual_smoke/smoke_fasttd3_agent.py` instead.
`PPOEstimatorAgent` (A3) graduated the same way once it became a real implementation
(Package B) -- see `tests/go2_paradigms/manual_smoke/smoke_ppo_estimator_agent.py`.
`DreamerAgent` (C0) graduated too (Package A, subclasses PPOAgent -- PLAN.md Phase
3.2/3.3) -- see `tests/go2_paradigms/manual_smoke/smoke_dreamer_agent.py`.
"""

from __future__ import annotations

import pytest

from go2_paradigms.agents.vla_agent import VLAAgent
from go2_paradigms.core.interfaces import FORBIDDEN
from go2_paradigms.core.registry import AGENTS


@pytest.mark.parametrize(
    "cls,expected_arm,expected_hz",
    [
        (VLAAgent, "D0", 5.0),
    ],
)
def test_stub_agent_constructs_and_declares_arm(cls, expected_arm, expected_hz):
    agent = cls()
    assert agent.arm_id == expected_arm
    assert agent.control_hz == expected_hz
    # construction already ran assert_deployable (§7) -- re-assert the invariant it
    # checked so a future change to a stub's deployed_input_terms can't silently break it.
    assert agent.deployed_input_terms & FORBIDDEN == set()


@pytest.mark.parametrize("cls", [VLAAgent])
def test_stub_agent_behavior_methods_are_unimplemented(cls):
    agent = cls()
    with pytest.raises(NotImplementedError):
        agent.act(None, deterministic=True)
    with pytest.raises(NotImplementedError):
        agent.update()


def test_all_arms_registered():
    import go2_paradigms.agents.fasttd3_agent  # noqa: F401 -- import-only, to trigger its
    # @AGENTS.register("fasttd3") decorator; it's not constructible with no args like the
    # other stubs here since it needs a live env (see module docstring), so this is the
    # only place this test file touches it at all.
    import go2_paradigms.agents.ppo_estimator_agent  # noqa: F401 -- same reasoning, A3.
    import go2_paradigms.agents.dreamer_agent  # noqa: F401 -- same reasoning, C0.

    for name in ("ppo", "ppo_estimator", "fasttd3", "dreamer", "vla"):
        assert name in AGENTS
