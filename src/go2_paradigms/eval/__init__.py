"""The evaluation harness (SPEC.md §8).

MUST NOT import from `agents/` except through the `core.interfaces.Agent` protocol, and
MUST NOT read any reward value (§8) -- no arm's reward function is a metric. Every
module in this package is checked against that rule by
`tests/go2_paradigms/test_eval_no_agent_import.py`.
"""

from __future__ import annotations
