"""High-level action term: PPO outputs [vx, vy, wz], the project's existing Go2
flat-terrain locomotion checkpoint converts that into 12 joint position targets.

Vectorized re-implementation of Go2FlatTerrainPolicy._compute_observation()/forward()
(isaacsim.robot.policy.examples.robots.go2.Go2FlatTerrainPolicy) using Isaac Lab's
batched Articulation data instead of that class's single-robot tensors -- same
checkpoint, same 48-dim observation layout/order, same action_scale, so the policy
weights transfer without retraining. See robot_cfg.py for why the underlying USD
asset must match exactly.
"""

from __future__ import annotations

from dataclasses import MISSING
from typing import TYPE_CHECKING

import torch

from isaaclab.managers import ActionTerm, ActionTermCfg
from isaaclab.utils.assets import check_file_path, read_file
from isaaclab.utils.configclass import configclass

if TYPE_CHECKING:
    from isaaclab.assets import Articulation
    from isaaclab.envs import ManagerBasedRLEnv

POLICY_DIR_RELATIVE_PATH = "/Isaac/Samples/Policies/go2"


def default_go2_policy_path() -> str:
    """The same checkpoint isaac_unitree_starter's Go2FlatTerrainPolicy loads by default.

    isaacsim.storage.native isn't always enabled by every Kit experience file, so this is imported lazily
    (matching robots/go2/sensor_manager.py's enable_extension() pattern) rather than at module load time.
    """
    from isaacsim.core.experimental.utils.app import enable_extension

    enable_extension("isaacsim.storage.native")
    from isaacsim.storage.native import get_assets_root_path

    return f"{get_assets_root_path()}{POLICY_DIR_RELATIVE_PATH}/physx_policy.pt"


class Go2VelocityCommandAction(ActionTerm):
    """Defined before its Cfg (below) so the Cfg's class_type default can reference it directly --
    `from __future__ import annotations` makes the `cfg: Go2VelocityCommandActionCfg` type hint below a
    lazy string, so the forward reference to the not-yet-defined Cfg class is fine."""

    cfg: Go2VelocityCommandActionCfg

    def __init__(self, cfg: Go2VelocityCommandActionCfg, env: ManagerBasedRLEnv) -> None:
        super().__init__(cfg, env)

        self.robot: Articulation = env.scene[cfg.asset_name]

        if not check_file_path(cfg.policy_path):
            raise FileNotFoundError(f"Go2 locomotion policy not found: {cfg.policy_path}")
        file_bytes = read_file(cfg.policy_path)
        self.policy = torch.jit.load(file_bytes).to(self.device).eval()

        self._raw_actions = torch.zeros(self.num_envs, 3, device=self.device)
        # Holds the low-level action from the *previous* decimated inference -- fed back into the
        # observation, then overwritten, exactly matching Go2FlatTerrainPolicy's own bookkeeping order.
        self._last_low_level_action = torch.zeros(self.num_envs, 12, device=self.device)
        self._counter = 0

        self._command_lb = torch.tensor(cfg.command_lb, device=self.device)
        self._command_ub = torch.tensor(cfg.command_ub, device=self.device)

    @property
    def action_dim(self) -> int:
        return 3

    @property
    def raw_actions(self) -> torch.Tensor:
        return self._raw_actions

    @property
    def processed_actions(self) -> torch.Tensor:
        return self._raw_actions

    def process_actions(self, actions: torch.Tensor) -> None:
        self._raw_actions[:] = torch.max(torch.min(actions, self._command_ub), self._command_lb)

    def apply_actions(self) -> None:
        if self._counter % self.cfg.low_level_decimation == 0:
            # Uses self._last_low_level_action (from the previous decimated inference) as the
            # "previous action" observation slot, THEN overwrites it -- matching
            # Go2FlatTerrainPolicy.forward()'s ordering exactly.
            obs = self._compute_low_level_observation()
            with torch.no_grad():
                new_action = self.policy(obs)

            default_pos = self.robot.data.default_joint_pos.torch
            target_pos = default_pos + new_action * self.cfg.action_scale
            self.robot.set_joint_position_target_index(target=target_pos, joint_ids=None)

            self._last_low_level_action[:] = new_action
            self._counter = 0
        self._counter += 1

    def reset(self, env_ids: torch.Tensor | None = None) -> None:
        if env_ids is None:
            self._last_low_level_action[:] = 0.0
        else:
            self._last_low_level_action[env_ids] = 0.0

    def _compute_low_level_observation(self) -> torch.Tensor:
        """48-dim obs, matching Go2FlatTerrainPolicy._compute_observation()'s layout exactly:
        [lin_vel_b(3), ang_vel_b(3), gravity_b(3), command(3), joint_pos_err(12), joint_vel(12), prev_action(12)]."""
        data = self.robot.data
        joint_pos_err = data.joint_pos.torch - data.default_joint_pos.torch
        obs = torch.cat(
            [
                data.root_lin_vel_b.torch,
                data.root_ang_vel_b.torch,
                data.projected_gravity_b.torch,
                self._raw_actions,
                joint_pos_err,
                data.joint_vel.torch,
                self._last_low_level_action,
            ],
            dim=-1,
        )
        return obs


@configclass
class Go2VelocityCommandActionCfg(ActionTermCfg):
    """High-level [vx, vy, wz] command consumed by the pretrained Go2 locomotion policy."""

    class_type: type = Go2VelocityCommandAction

    asset_name: str = "robot"
    policy_path: str = MISSING
    """Path to the jit-scripted low-level policy (.pt). Defaults to the project's own checkpoint."""
    action_scale: float = 0.25
    low_level_decimation: int = 4
    """Physics steps between low-level policy inferences (4 steps @ 200 Hz sim.dt == 50 Hz, matching
    Go2FlatTerrainPolicy's own decimation)."""
    command_lb: tuple[float, float, float] = (-1.0, -0.5, -1.5)
    command_ub: tuple[float, float, float] = (1.0, 0.5, 1.5)
