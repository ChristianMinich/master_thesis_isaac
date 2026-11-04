"""Protocols (structural types, no inheritance required) plus the deployability
whitelist -- SPEC.md §4 and §7.

Keep these small. A fat Agent protocol forces the world-model and VLA arms into a PPO
shape; a fat MetricProbe protocol forces every metric into one accumulation pattern.
"""

from __future__ import annotations

from pathlib import Path
from typing import Protocol, runtime_checkable

from torch import Tensor

from go2_paradigms.core.types import ActionBatch, ObsBatch, Transition

# -- §7 deployability whitelist --------------------------------------------------

DEPLOYABLE = frozenset(
    {
        "base_ang_vel",
        "projected_gravity",
        "joint_pos_rel",
        "joint_vel_rel",
        "last_action",
        "velocity_commands",
        "foot_contact",  # EDU+ foot force sensors
        "depth_image",
        "rgb_image",
    }
)
DERIVED = frozenset({"height_scan"})  # needs an elevation-mapping stack
FORBIDDEN = frozenset(
    {
        "base_lin_vel",
        "friction",
        "restitution",
        "added_mass",
        "com_offset",
        "external_wrench",
        "terrain_height_under_feet",
        "terrain_level",
    }
)


class DeployabilityError(ValueError):
    """Raised when an Agent's inference path touches a FORBIDDEN term, or uses a
    DERIVED term without declaring `requires_perception_stack`."""


def assert_deployable(agent: "Agent") -> None:
    """MUST run at Agent construction time (§7). Fails loudly rather than letting a
    privileged tensor leak into an actor -- that failure mode is silent and only shows
    up as an unreproducible sim-to-real gap much later.

    Does not check the "eval config MUST include A0-real" half of §7 -- that's an
    eval/suites.py concern (out of scope for this pass; see SPEC.md §8.2).
    """
    terms = agent.deployed_input_terms
    forbidden_hit = terms & FORBIDDEN
    if forbidden_hit:
        raise DeployabilityError(
            f"agent {agent.arm_id!r} reads FORBIDDEN observation term(s) {sorted(forbidden_hit)} "
            "on its inference path -- these are training-time-only (§7 of SPEC.md)."
        )
    derived_hit = terms & DERIVED
    if derived_hit and not getattr(agent, "requires_perception_stack", False):
        raise DeployabilityError(
            f"agent {agent.arm_id!r} reads DERIVED term(s) {sorted(derived_hit)} but does not set "
            "requires_perception_stack = True (§7) -- it needs an elevation-mapping stack to "
            "reconstruct this on hardware, and its eval config must include the A0-real suite."
        )
    unknown = terms - DEPLOYABLE - DERIVED
    if unknown:
        raise DeployabilityError(
            f"agent {agent.arm_id!r} declares deployed_input_terms {sorted(unknown)} that are in "
            "neither DEPLOYABLE nor DERIVED -- classify them in core/interfaces.py before use."
        )


@runtime_checkable
class Agent(Protocol):
    """Anything that maps observations to actions and can be trained."""

    arm_id: str
    control_hz: float

    def act(self, obs: ObsBatch, *, deterministic: bool) -> ActionBatch: ...
    def observe_transition(self, transition: Transition) -> None: ...
    def update(self) -> dict[str, float]:
        """Return scalar train logs. May be a no-op for frozen agents."""
        ...
    def save(self, path: Path) -> None: ...
    def load(self, path: Path) -> None: ...
    def export_onnx(self, path: Path) -> None: ...

    @property
    def deployed_input_terms(self) -> frozenset[str]:
        """Observation terms on the inference path. Checked against DEPLOYABLE/
        DERIVED/FORBIDDEN at construction time -- see assert_deployable()."""
        ...

    @property
    def param_count(self) -> int: ...


@runtime_checkable
class Encoder(Protocol):
    """Maps one observation modality to a latent. Composable (modules/§6)."""

    out_dim: int

    def forward(self, x: Tensor) -> Tensor: ...


@runtime_checkable
class MetricProbe(Protocol):
    """Stateless-per-episode accumulator. Never imports agent code (§8)."""

    name: str

    def reset(self, env_ids: Tensor) -> None: ...
    def step(self, env, actions: Tensor, dones: Tensor) -> None: ...
    def compute(self) -> dict[str, Tensor]: ...
