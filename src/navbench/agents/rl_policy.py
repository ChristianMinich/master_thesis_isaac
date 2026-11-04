"""Trained RL navigation policy.

Unlike ``agents/scripted_expert.py`` (a hand-coded turn-then-walk control
law), ``RLPolicyAgent`` emits its action from an actual small MLP trained by
PPO (``agents/train_rl_policy.py``) in the pure-Python proxy environment
(``agents/rl_proxy_env.py``). It implements the shared sensor-grounded
``act(perception: SensorPerception) -> HighLevelAction`` contract (see
``sim/perception.py``), so it is a drop-in replacement for
``sim.inspection_env.run_episode``'s ``agent`` parameter -- see
PLAN_BENCHMARK_RL.md for the training setup and live verification results.

**Round 4 (4 Nov 2026) migration**: previously ``act(base_pose, target_pose)``
read the target's ground-truth pose directly and computed bearing/distance
itself. Now ``act()`` takes a ``SensorPerception`` and reads
``target_visible``/``target_bearing_rad``/``target_distance_m`` straight off
it -- no pose math, no privileged lookup. This is also simpler than before:
a real camera already gives bearing+distance, so there is nothing left for
this agent to compute geometrically. The one invariant that matters most:
:func:`_observation_from_perception` below must build the *exact* same
4-vector ``rl_proxy_env.ProxyNavEnv._observation()`` produces, since that is
what the network was trained on -- a mismatch here would be a silent,
hard-to-detect bug, not a crash.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
from torch import nn

from navbench.agents.rl_proxy_env import OBS_SCALE_M
from navbench.domain.action import ActionLimits, HighLevelAction
from navbench.sim.perception import SensorPerception

OBS_DIM = 4
"""``[visible, bearing, distance, time_frac]``, normalized -- see
``rl_proxy_env.ProxyNavEnv._observation`` for the exact construction, mirrored
below in :func:`_observation_from_perception` so training and evaluation can
never disagree on what the network sees. ``visible`` is 1.0/0.0;
``bearing``/``distance`` are 0.0 whenever ``visible`` is 0.0, matching
``SensorPerception``'s own "0.0 when not visible" convention."""
ACTION_DIM = 4
"""``(cmd_vx_mps, cmd_vy_mps, cmd_yaw_rate_rps, stop)``, each in ``[-1, 1]``
before being scaled by ``ActionLimits``; ``inspect_trigger`` is left at 0 --
the harness's scorer does not consume it (see ``sim/scoring.py``)."""

DEFAULT_CHECKPOINT = (
    Path(__file__).resolve().parents[3] / "runs" / "navbench_rl_policy" / "checkpoint.pt"
)
DEFAULT_LIMITS = ActionLimits()


class PolicyNet(nn.Module):
    """Small MLP actor-critic: shared tanh trunk, Gaussian actor head, value head.

    Trained with a plain (unsquashed) diagonal Gaussian over the 4 action
    dims -- both PPO (training) and :meth:`act_deterministic` (evaluation)
    clip the sample/mean into ``[-1, 1]`` only when it leaves the network,
    which keeps the log-probability computation exact (no tanh-Jacobian
    correction needed) at the cost of occasional saturation at the clip
    boundary; acceptable for a 4-D low-dimensional action space.
    """

    def __init__(self, obs_dim: int = OBS_DIM, action_dim: int = ACTION_DIM, hidden: int = 64):
        super().__init__()
        self.trunk = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
        )
        self.mean_head = nn.Linear(hidden, action_dim)
        self.log_std = nn.Parameter(torch.full((action_dim,), -0.5))
        self.value_head = nn.Linear(hidden, 1)

    def forward(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return ``(mean, log_std, value)`` for a batch of observations."""
        features = self.trunk(obs)
        mean = self.mean_head(features)
        value = self.value_head(features).squeeze(-1)
        log_std = self.log_std.expand_as(mean)
        return mean, log_std, value

    def act_deterministic(self, obs: torch.Tensor) -> torch.Tensor:
        """Return the clipped mean action (no sampling) -- used at evaluation time."""
        mean, _, _ = self.forward(obs)
        return torch.clamp(mean, -1.0, 1.0)


def _observation_from_perception(
    perception: SensorPerception, elapsed_s: float, horizon_s: float
) -> np.ndarray:
    """Build the exact observation :class:`rl_proxy_env.ProxyNavEnv` trained on,
    straight off ``SensorPerception`` -- no pose math, no privileged lookup.
    Must stay byte-for-byte in sync with ``ProxyNavEnv._observation()``'s
    ``(visible, bearing, distance, time_frac)`` construction."""
    visible = perception.target_visible
    bearing = perception.target_bearing_rad if visible else 0.0
    distance = perception.target_distance_m if visible else 0.0
    time_frac = min(1.0, elapsed_s / horizon_s) if horizon_s > 0.0 else 0.0
    return np.array(
        [
            1.0 if visible else 0.0,
            bearing / math.pi,
            distance / OBS_SCALE_M,
            time_frac,
        ],
        dtype=np.float32,
    )


@dataclass
class RLPolicyAgent:
    """``act(perception: SensorPerception) -> HighLevelAction`` backed by a
    trained PPO MLP.

    Attributes:
        checkpoint_path: Where ``agents/train_rl_policy.py`` saved the
            trained weights.
        limits: Same shared ``ActionLimits`` every approach is clipped to.
        decision_hz: Must match the harness's real decision rate
            (``sim.inspection_env.DECISION_HZ``) -- used only to advance this
            agent's own elapsed-time estimate, since ``act()`` is given
            sensor perception, not a clock.
        horizon_s: The proxy training horizon (``rl_proxy_env.
            PROXY_MAX_EPISODE_TIME_S``) the ``time_frac`` observation feature
            was normalized against.
    """

    checkpoint_path: Path = DEFAULT_CHECKPOINT
    limits: ActionLimits = DEFAULT_LIMITS
    decision_hz: float = 5.0
    horizon_s: float = 30.0
    device: str = "cpu"
    _net: PolicyNet = field(init=False, repr=False)
    _elapsed_s: float = field(init=False, repr=False, default=0.0)

    def __post_init__(self) -> None:
        self._net = PolicyNet()
        checkpoint = torch.load(self.checkpoint_path, map_location=self.device)
        self._net.load_state_dict(checkpoint["model_state_dict"])
        self._net.eval()
        self._elapsed_s = 0.0

    def reset(self) -> None:
        """Zero the internal elapsed-time estimate. Call this between episodes --
        ``run_episode`` reuses one agent instance across many episodes and never
        calls it for you (same convention as ``ScriptedExpertAgent``, which has
        no episode-local state to reset)."""
        self._elapsed_s = 0.0

    def act(self, perception: SensorPerception) -> HighLevelAction:
        """Return the next high-level command given this tick's sensor perception."""
        obs = _observation_from_perception(perception, self._elapsed_s, self.horizon_s)
        self._elapsed_s += 1.0 / self.decision_hz

        with torch.no_grad():
            obs_tensor = torch.from_numpy(obs).unsqueeze(0)
            action = self._net.act_deterministic(obs_tensor).squeeze(0).numpy()

        vx = float(action[0]) * self.limits.vx_max
        vy = float(action[1]) * self.limits.vy_max
        yaw_rate = float(action[2]) * self.limits.yaw_rate_max
        stop_requested = float(action[3]) >= 0.0

        return HighLevelAction(
            cmd_vx_mps=vx,
            cmd_vy_mps=vy,
            cmd_yaw_rate_rps=yaw_rate,
            inspect_trigger=0.0,
            terminate_trigger=1.0 if stop_requested else 0.0,
        ).clipped(self.limits)
