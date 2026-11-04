"""VLA adapter -- run-matrix arms D0 (hierarchical), D1 (end-to-end) (§10, Tier B,
built last, on a frozen A0 or A3 per the build order).

Scaffolding only (agreed scope for this pass). Tier B runs at 5 Hz, not 50 Hz (§4) --
it is not supposed to hit the 20 ms budget (§15: "it is not supposed to -- Tier B only,
with action chunking; report latency as a result"), so `control_hz=5.0` here is load-
bearing, not a placeholder default. `D2` (oracle commands, privileged upper bound) is
deliberately not a subclass of this: it's an eval-only reference baseline that reads
privileged state on purpose, so it must never go through `assert_deployable` at all --
build it directly against the eval harness once that exists, not as an Agent.

To finish D0/D1:

1. D0 (hierarchical): `AnjieCheng/NaVILA` + `yang-zj1026/NaVILA-Bench` (§11) --
   NaVILA-Bench is pinned to Isaac Lab 1.1.0. Run it in a **separate conda env against
   its own Isaac Lab checkout**; do not attempt to unify with this project's Isaac Lab
   2.x env (§11 -- this is a hard constraint, not a suggestion).
2. D1 (end-to-end): `huggingface/lerobot` SmolVLA (§11) -- preferred over OpenVLA,
   whose 7B manipulation pretraining transfers nothing to velocity commands.
3. Both consume `policy_depth`'s RGB/depth image alongside a text instruction slot
   (outside the ObservationManager's tensor groups entirely -- language conditioning
   needs its own plumbing, not an ObsTerm) and write to the `command` observation
   group's Tier-B slot (§5.3) rather than raw joint actions.
"""

from __future__ import annotations

from pathlib import Path

from go2_paradigms.agents.base import BaseAgent
from go2_paradigms.core.registry import AGENTS

_DEPLOYED_TERMS = frozenset({"rgb_image", "depth_image"})


@AGENTS.register("vla")
class VLAAgent(BaseAgent):
    def __init__(self, *, arm_id: str = "D0", device: str = "cuda:0") -> None:
        self._device = device
        super().__init__(
            arm_id=arm_id,
            control_hz=5.0,
            deployed_input_terms=_DEPLOYED_TERMS,
            requires_perception_stack=False,
        )

    def act(self, obs, *, deterministic: bool):
        raise NotImplementedError("D0/D1 (VLA): see module docstring -- NaVILA / SmolVLA integration")

    def observe_transition(self, transition) -> None:
        raise NotImplementedError

    def update(self) -> dict[str, float]:
        """No-op is a legitimate answer here (§4's design note) once NaVILA/SmolVLA are
        wired in frozen/inference-only; still NotImplementedError until then so a
        silent no-op doesn't get mistaken for "arm finished, learns nothing."""
        raise NotImplementedError

    def save(self, path: Path) -> None:
        raise NotImplementedError

    def load(self, path: Path) -> None:
        raise NotImplementedError

    def export_onnx(self, path: Path) -> None:
        raise NotImplementedError
