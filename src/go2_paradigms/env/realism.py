"""Elevation-mapping realism wrapper for `height_scan` (SPEC.md §5.8).

Used ONLY at evaluation, to produce the `A0-real` run: the A0 -> A0-real gap is the
honest cost of the privileged scan input (§5.8's own framing -- without this, a
reviewer will assume the scan baseline is inflated, correctly). Never wired into a
training-time group.

Simulates an elevation-mapping pipeline rather than ray-cast ground truth:

* 10 Hz update, zero-order hold between updates (control runs at 50 Hz -> hold for 5 steps)
* 50 ms latency (~2-3 control steps, reusing env/events.py's ring-buffer mechanism)
* 15% per-cell dropout, replaced by the last known value for that cell (a real elevation
  map degrades to stale data, not to a hole)
* per-env pose noise added to the scan before the height lookup (approximates
  localisation error propagating into the map)
* thin-obstacle erosion: a min-filter over the 3x3 neighbourhood of each cell, which is
  what causes a real elevation-mapping pipeline to smooth away a thin beam/threshold
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.managers import ManagerTermBase, RewardTermCfg
from isaaclab.managers import SceneEntityCfg

from go2_paradigms.env.events import _RingBuffer
from go2_paradigms.env.observations import height_scan as _raw_height_scan

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

UPDATE_DECIMATION = 5  # 50 Hz control / 5 = 10 Hz elevation-map update
LATENCY_STEPS = 3  # ~50-60 ms at 50 Hz control
DROPOUT_PROB = 0.15
POSE_NOISE_STD = 0.02  # m, added to the raw scan before hold/erosion
GRID_SHAPE = (17, 11)


class RealisticHeightScan(ManagerTermBase):
    """Stateful ObsTerm -- see module docstring. `cfg.params={"sensor_cfg": ...}`."""

    def __init__(self, cfg: RewardTermCfg, env: "ManagerBasedRLEnv") -> None:
        super().__init__(cfg, env)
        n_rays = GRID_SHAPE[0] * GRID_SHAPE[1]
        self._held = torch.zeros(env.num_envs, n_rays, device=env.device)
        self._dropout_mask = torch.zeros(env.num_envs, n_rays, dtype=torch.bool, device=env.device)
        self._step_count = 0
        self._latency_buffer = _RingBuffer(env.num_envs, n_rays, LATENCY_STEPS, env.device)
        self._lag = torch.full((env.num_envs,), LATENCY_STEPS, dtype=torch.long, device=env.device)

    def reset(self, env_ids: torch.Tensor | None = None) -> None:
        if env_ids is None:
            self._held[:] = 0.0
            self._dropout_mask[:] = False
        else:
            self._held[env_ids] = 0.0
            self._dropout_mask[env_ids] = False

    def __call__(self, env: "ManagerBasedRLEnv", sensor_cfg: SceneEntityCfg) -> torch.Tensor:
        if self._step_count % UPDATE_DECIMATION == 0:
            raw = _raw_height_scan(env, sensor_cfg=sensor_cfg)
            noisy = raw + torch.randn_like(raw) * POSE_NOISE_STD
            eroded = self._erode(noisy)
            self._dropout_mask = torch.rand_like(eroded) < DROPOUT_PROB
            self._held = torch.where(self._dropout_mask, self._held, eroded)
        self._step_count += 1
        return self._latency_buffer.push_and_get(self._held, self._lag)

    @staticmethod
    def _erode(flat: torch.Tensor) -> torch.Tensor:
        """3x3 min-filter approximating an elevation map's tendency to smooth over thin
        obstacles (a beam/threshold thinner than one cell gets averaged away)."""
        grid = flat.view(flat.shape[0], 1, *GRID_SHAPE)
        eroded = -torch.nn.functional.max_pool2d(-grid, kernel_size=3, stride=1, padding=1)
        return eroded.view(flat.shape[0], -1)
