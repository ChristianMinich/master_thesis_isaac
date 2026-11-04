"""Framework-agnostic batch/record dataclasses passed across the Agent boundary (§4).

Kept as thin wrappers around a dict-of-tensors rather than a fixed schema: the whole
point of one ObservationManager (SPEC.md §0 rule 1) is that different arms subscribe to
different *groups* of the same manager, so ObsBatch has to carry named groups, not a
single flat tensor.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import torch
from torch import Tensor


@dataclass
class ObsBatch:
    """One batch of observations, keyed by ObservationManager group name
    (e.g. "policy_blind", "critic") -- see env/observations.py."""

    groups: dict[str, Tensor]

    def __getitem__(self, group: str) -> Tensor:
        return self.groups[group]

    def __contains__(self, group: str) -> bool:
        return group in self.groups

    @property
    def num_envs(self) -> int:
        return next(iter(self.groups.values())).shape[0]

    @property
    def device(self) -> torch.device:
        return next(iter(self.groups.values())).device


@dataclass
class ActionBatch:
    """One batch of actions. `raw` is what the agent proposed (pre-clip); `processed`
    is what the ActionManager actually applied -- kept separate so safety clipping is
    never mistaken for the policy's own output when logging/analysis reads it back."""

    raw: Tensor
    processed: Tensor | None = None

    def applied(self) -> Tensor:
        return self.processed if self.processed is not None else self.raw


@dataclass
class Transition:
    """One (s, a, r, s', done) step, plus whatever extras an algorithm needs
    (log_prob/value for PPO, discount/is_first for a world model, ...)."""

    obs: ObsBatch
    action: ActionBatch
    reward: Tensor
    next_obs: ObsBatch
    done: Tensor
    timed_out: Tensor
    extras: dict[str, Any] = field(default_factory=dict)


@dataclass
class RolloutStats:
    """Summary of one rollout/training update, independent of any eval metric (§8) --
    this is what Agent.update() returns, not what the eval harness reports."""

    num_steps: int
    mean_reward: float
    logs: dict[str, float] = field(default_factory=dict)
