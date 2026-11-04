"""Shared Agent boilerplate (§4). Optional -- the Agent contract is structural
(typing.Protocol), so nothing requires inheriting this; it just removes the
construction-time deployability check and param_count plumbing from every arm.
"""

from __future__ import annotations

from pathlib import Path

from go2_paradigms.core.interfaces import assert_deployable


class BaseAgent:
    arm_id: str
    control_hz: float
    requires_perception_stack: bool = False

    def __init__(
        self,
        arm_id: str,
        control_hz: float,
        deployed_input_terms: frozenset[str],
        *,
        requires_perception_stack: bool = False,
    ) -> None:
        self.arm_id = arm_id
        self.control_hz = control_hz
        self.requires_perception_stack = requires_perception_stack
        self._deployed_input_terms = deployed_input_terms
        # MUST run at construction time (§7) -- fail loudly here, not three weeks into
        # a training run when someone reads back the checkpoint's obs layout.
        assert_deployable(self)

    @property
    def deployed_input_terms(self) -> frozenset[str]:
        return self._deployed_input_terms

    @property
    def param_count(self) -> int:
        module = getattr(self, "module", None)
        if module is None:
            return 0
        return sum(p.numel() for p in module.parameters())

    def act(self, obs, *, deterministic: bool):
        raise NotImplementedError

    def observe_transition(self, transition) -> None:
        raise NotImplementedError

    def update(self) -> dict[str, float]:
        raise NotImplementedError

    def save(self, path: Path) -> None:
        raise NotImplementedError

    def load(self, path: Path) -> None:
        raise NotImplementedError

    def export_onnx(self, path: Path) -> None:
        raise NotImplementedError
