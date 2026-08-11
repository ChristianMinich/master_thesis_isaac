"""SpinInPlaceController: rotates the Go2 on the spot, with only a small
forward creep, so consecutive captures sweep the onboard camera through many
headings from roughly the same position -- useful for dense multi-angle
coverage of whatever's nearby, especially combined with generate_dataset.py's
--randomize-go2-pose to relocate between sweeps (see controllers/registry.py
for other movement policies).
"""

from __future__ import annotations

import random

from isaacsim.core.deprecation_manager import import_module

YAW_SPEED_RANGE = (0.6, 1.2)  # rad/s
CREEP_SPEED_RANGE = (0.0, 0.15)  # m/s, small forward drift while spinning
MIN_HOLD_S = 2.0
MAX_HOLD_S = 5.0


class SpinInPlaceController:
    """Generates a [v_x, v_y, w_z] command that mostly rotates in place."""

    def __init__(
        self,
        command_device: str,
        go2_controller=None,
        bounds_half_extent: tuple[float, float] | None = None,
        seed: int | None = None,
    ) -> None:
        # go2_controller/bounds_half_extent are unused here (no pose feedback or
        # wall-avoidance needed for an in-place spin) but accepted so every
        # registered controller shares one constructor signature -- see
        # controllers/registry.py.
        self._device = command_device
        self._rng = random.Random(seed)
        self._command = [0.0, 0.0, 0.0]
        self._time_until_change = 0.0
        self._pick_new_command()

    def _pick_new_command(self) -> None:
        w_z = self._rng.uniform(*YAW_SPEED_RANGE) * self._rng.choice([-1.0, 1.0])
        v_x = self._rng.uniform(*CREEP_SPEED_RANGE)
        self._command = [v_x, 0.0, w_z]
        self._time_until_change = self._rng.uniform(MIN_HOLD_S, MAX_HOLD_S)

    def update(self, dt: float):
        """Advance the internal timer by dt and return the current command tensor."""
        torch = import_module("torch")

        self._time_until_change -= dt
        if self._time_until_change <= 0.0:
            self._pick_new_command()

        return torch.tensor(self._command, device=self._device)
