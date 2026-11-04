"""Symmetry-augmentation data-augmentation function for A4 (SPEC.md run-matrix, "PPO +
symmetry aug", data augmentation) -- Phase 6.4 / package C of PLAN.md.

A4 is *not* a new Agent class (rsl_rl's own `PPO.symmetry` mechanism, `mittal2024symmetry`,
is a first-class field on the already-installed `RslRlPpoAlgorithmCfg`/`PPO` -- confirmed
by reading `rsl_rl/algorithms/ppo.py` and `isaaclab_rl/rsl_rl/symmetry_cfg.py` directly).
It only needs a `data_augmentation_func(env, obs, actions) -> (obs, actions)` callable of
the exact shape rsl_rl already calls internally, hung off `PPOAgent.alg.symmetry` *after*
construction (see `tests/go2_paradigms/manual_smoke/train_ppo_symmetry.py`) -- no edit to
`ppo_agent.py`/`train_ppo.py` needed, since `PPO.update()` reads `self.symmetry` as a plain
dict at call time, not something baked in only at `__init__`.

Follows the exact structure of Isaac Lab's own shipped reference implementation for
ANYmal (`isaaclab_tasks...locomotion.velocity.mdp.symmetry.anymal.compute_symmetric_states`)
-- four augmentations (original, left-right, front-back, diagonal=front-back-of-left-right)
of the *actor's* obs_group only, leaving any other TensorDict key (e.g. "critic") as a
verbatim `.repeat(4)` tile rather than a properly-mirrored copy, matching ANYmal's own
implementation (which also only mirrors "policy", not "critic").

Go2-specific layout (all confirmed live against the actual installed isaaclab, not
guessed -- see `tests/go2_paradigms/manual_smoke/smoke_symmetry.py`):

- Joint order (`robot.data.joint_names`, also the action term's order): FL_hip, FR_hip,
  RL_hip, RR_hip, FL_thigh, FR_thigh, RL_thigh, RR_thigh, FL_calf, FR_calf, RL_calf,
  RR_calf -- i.e. 3 blocks of 4 (hip/thigh/calf), each block ordered [FL, FR, RL, RR].
  Left-right mirror swaps (FL,FR) and (RL,RR) within each block; front-back mirror swaps
  (FL,RL) and (FR,RR).
- Sign convention for the hip (abduction) joints comes straight from
  `UNITREE_GO2_CFG.init_state.joint_pos`: `.*L_hip_joint: 0.1`, `.*R_hip_joint: -0.1` --
  a left/right sign asymmetry baked into the URDF, meaning a `joint_pos_rel`/`joint_vel_rel`
  /`last_action` delta on a left hip must negate to land on the corresponding right hip
  under left-right mirror. Thigh/calf (pitch) joints have no such left/right sign split in
  their defaults (`F[L,R]_thigh_joint: 0.8`) -- consistent with the standard
  abduction+2x-pitch quadruped topology (same as ANYmal's HAA/HFE/KFE), where pitch
  instead flips sign under *front-back* mirror (a pitch rotation reverses sense under a
  reflection that inverts the forward axis).
- `policy_scan`'s term order/dims (682 = 45 P-current + 450 P-history + 187 height_scan):
  base_ang_vel(3)[+history 30], projected_gravity(3)[+30], velocity_commands(3)[+30],
  joint_pos_rel(12)[+120], joint_vel_rel(12)[+120], last_action(12)[+120), height_scan(187).
  History blocks are `(history_length, term_dim)` flattened row-major (history-major,
  confirmed by reading `ObservationManager._compute_group_observations`'s
  `circular_buffer.buffer.reshape(num_envs, -1)`), so the same per-dim transform applies
  after a `.view(..., HISTORY_LENGTH, term_dim)` reshape.
- `height_scan` grid: `GridPatternCfg(resolution=0.1, size=(1.6, 1.0))` -> 17 (x) x 11 (y)
  points, flattened as `(11, 17)` (row-major, y-major) -- identical config to ANYmal's own
  shipped symmetry function, so the same `view(-1, 11, 17).flip(dims=[1 or 2])` applies.

Offsets are computed dynamically from `env.unwrapped.observation_manager` at call time
(cheap -- ~13 terms) rather than hardcoded, so a future change to `P_TERMS`/history length
can't silently desync this module the way a hardcoded slice table would.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from tensordict import TensorDict

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

__all__ = ["compute_symmetric_states"]

_OBS_GROUP = "policy_scan"
_HEIGHT_SCAN_GRID = (11, 17)  # (y, x) -- see module docstring

# -- joint permutation/sign tables (order: hip x4, thigh x4, calf x4; each block [FL,FR,RL,RR]) --
_PERM_LR = torch.tensor([1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10])
_SIGN_LR = torch.tensor([-1.0, -1.0, -1.0, -1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0])
_PERM_FB = torch.tensor([2, 3, 0, 1, 6, 7, 4, 5, 10, 11, 8, 9])
_SIGN_FB = torch.tensor([1.0, 1.0, 1.0, 1.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0])

_JOINT_TERMS = frozenset({"joint_pos_rel", "joint_vel_rel", "last_action"})
# (base term name) -> (left-right signs, front-back signs) for the plain 3-vectors.
_VEC3_SIGNS: dict[str, tuple[tuple[float, float, float], tuple[float, float, float]]] = {
    "base_ang_vel": ((-1.0, 1.0, -1.0), (1.0, -1.0, -1.0)),
    "projected_gravity": ((1.0, -1.0, 1.0), (-1.0, 1.0, 1.0)),
    "velocity_commands": ((1.0, -1.0, -1.0), (-1.0, 1.0, -1.0)),
}


def _term_offsets(env: "ManagerBasedRLEnv", group_name: str) -> dict[str, tuple[int, int]]:
    om = env.unwrapped.observation_manager
    names = om.active_terms[group_name]
    dims = om.group_obs_term_dim[group_name]
    offsets: dict[str, tuple[int, int]] = {}
    cursor = 0
    for name, dim in zip(names, dims):
        size = dim[0] if isinstance(dim, (tuple, list)) else int(dim)
        offsets[name] = (cursor, cursor + size)
        cursor += size
    return offsets


def _mirror_joint_block(x: torch.Tensor, perm: torch.Tensor, sign: torch.Tensor, *, history: bool) -> torch.Tensor:
    perm = perm.to(x.device)
    sign = sign.to(device=x.device, dtype=x.dtype)
    if history:
        shape = x.shape[:-1] + (-1, 12)
        x = x.view(shape)
        x = x[..., perm] * sign
        return x.reshape(x.shape[:-2] + (-1,))
    return x[..., perm] * sign


def _mirror_vec3(x: torch.Tensor, sign: tuple[float, float, float], *, history: bool) -> torch.Tensor:
    sign_t = torch.tensor(sign, device=x.device, dtype=x.dtype)
    if history:
        shape = x.shape[:-1] + (-1, 3)
        x = x.view(shape) * sign_t
        return x.reshape(x.shape[:-2] + (-1,))
    return x * sign_t


def _mirror_height_scan(x: torch.Tensor, *, flip_dim: int) -> torch.Tensor:
    grid = x.view(*x.shape[:-1], *_HEIGHT_SCAN_GRID)
    grid = grid.flip(dims=[flip_dim])
    return grid.reshape(*x.shape[:-1], -1)


def _mirror_flat(x: torch.Tensor, offsets: dict[str, tuple[int, int]], *, mode: str) -> torch.Tensor:
    """Mirror one flat obs-group tensor (last dim = concatenated terms). `mode` is
    "lr" or "fb". Terms this function doesn't recognize (e.g. a future addition) are
    left untouched, matching ANYmal's own reference implementation's scope."""
    out = x.clone()
    for name, (lo, hi) in offsets.items():
        base = name[: -len("_history")] if name.endswith("_history") else name
        is_history = name.endswith("_history")
        if base in _JOINT_TERMS:
            perm, sign = (_PERM_LR, _SIGN_LR) if mode == "lr" else (_PERM_FB, _SIGN_FB)
            out[..., lo:hi] = _mirror_joint_block(x[..., lo:hi], perm, sign, history=is_history)
        elif base in _VEC3_SIGNS:
            lr_sign, fb_sign = _VEC3_SIGNS[base]
            sign = lr_sign if mode == "lr" else fb_sign
            out[..., lo:hi] = _mirror_vec3(x[..., lo:hi], sign, history=is_history)
        elif base == "height_scan":
            flip_dim = -2 if mode == "lr" else -1  # (..., 11, 17): dim -2 = y (lateral), -1 = x (longitudinal)
            out[..., lo:hi] = _mirror_height_scan(x[..., lo:hi], flip_dim=flip_dim)
    return out


def _mirror_actions_lr(actions: torch.Tensor) -> torch.Tensor:
    return _mirror_joint_block(actions, _PERM_LR, _SIGN_LR, history=False)


def _mirror_actions_fb(actions: torch.Tensor) -> torch.Tensor:
    return _mirror_joint_block(actions, _PERM_FB, _SIGN_FB, history=False)


@torch.no_grad()
def compute_symmetric_states(
    env: "ManagerBasedRLEnv",
    obs: TensorDict | None = None,
    actions: torch.Tensor | None = None,
):
    """rsl_rl `RslRlSymmetryCfg.data_augmentation_func` contract (§ module docstring):
    augments `obs`/`actions` with 3 extra mirrored copies (left-right, front-back,
    diagonal), returning batch_size * 4. Either argument may be None independently
    (rsl_rl calls this once for obs-only during data augmentation, and again for
    actions-only when computing the mirror loss -- see `rsl_rl/algorithms/ppo.py`).
    """
    if obs is not None:
        batch_size = obs.batch_size[0]
        obs_aug = obs.repeat(4)
        offsets = _term_offsets(env, _OBS_GROUP)
        original = obs[_OBS_GROUP]
        lr = _mirror_flat(original, offsets, mode="lr")
        fb = _mirror_flat(original, offsets, mode="fb")
        diag = _mirror_flat(lr, offsets, mode="fb")
        obs_aug[_OBS_GROUP] = torch.cat([original, lr, fb, diag], dim=0)
    else:
        obs_aug = None

    if actions is not None:
        lr = _mirror_actions_lr(actions)
        fb = _mirror_actions_fb(actions)
        diag = _mirror_actions_fb(lr)
        actions_aug = torch.cat([actions, lr, fb, diag], dim=0)
    else:
        actions_aug = None

    return obs_aug, actions_aug
