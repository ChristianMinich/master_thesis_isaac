"""Vectorized, framework-independent toy door-approach environment.

Not a physics simulation -- a kinematic stand-in with the same MDP shape as
rl/isaac_lab/'s real task (same action semantics, same observation groups,
same reward terms, same success condition), so PPO logic can be validated in
seconds on a laptop CPU before spending GPU time in Isaac Sim.

World: a closed rectangular room (four solid walls, like the project's
GarageScene garage bay -- no passable gap) with a door embedded in the south
wall. The door is a navigation target (pose + inward normal), not a
passage: touching it counts as a wall collision, same as any other wall.

Robot: a velocity-controlled kinematic base (first-order lag towards the
commanded body-frame [vx, vy, wz], like the Go2 + its locomotion controller
tracks a high-level velocity command). No joint-level dynamics here -- that
realism lives in rl/isaac_lab/ via the actual Go2FlatTerrainPolicy.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch


@dataclass
class DoorEnvConfig:
    num_envs: int = 256
    device: str = "cpu"
    dt: float = 0.02  # 50 Hz high-level command rate (matches RENDERING_DT in app_config.py)
    max_episode_length_s: float = 12.0

    # Room / door geometry (meters), matching GarageScene's scale.
    room_half_x: float = 4.0
    room_half_y: float = 3.0
    door_width: float = 1.4
    door_center_x_range: tuple[float, float] = (-1.0, 1.0)
    robot_radius: float = 0.35

    # Target = door_pos + inward_normal * stand_off_distance.
    stand_off_distance: float = 0.75

    # Velocity tracking (first-order lag) + action bounds.
    vel_tau: float = 0.15
    max_lin_vel: float = 1.0
    max_ang_vel: float = 1.5

    # Reset randomization.
    spawn_min_wall_clearance: float = 0.6

    # Success tolerances.
    pos_tolerance: float = 0.15
    yaw_tolerance: float = 0.17  # ~10 deg
    lin_vel_tolerance: float = 0.15
    ang_vel_tolerance: float = 0.3

    # Reward weights (final positioning reward dominates progress shaping).
    w_progress: float = 1.0
    w_positioning: float = 8.0
    w_orientation: float = 1.5
    w_stability: float = 2.0
    w_success_bonus: float = 50.0
    w_collision_penalty: float = -30.0
    w_timeout_penalty: float = -5.0
    w_action_rate_penalty: float = -0.05
    w_action_penalty: float = -0.01
    positioning_pos_std: float = 0.5
    positioning_yaw_std: float = 0.6
    near_radius_for_stability: float = 0.6

    # Sensor/domain noise (applied to actor obs only, matching real onboard sensor noise).
    obs_noise_std: float = 0.0


class DoorApproachEnvToy:
    """Batched torch env. step()/reset() follow the (obs_dict, reward, terminated, truncated, info) shape
    used by rl/isaac_lab/, where obs_dict has "actor" and "critic" keys (asymmetric observations)."""

    def __init__(self, cfg: DoorEnvConfig) -> None:
        self.cfg = cfg
        self.device = torch.device(cfg.device)
        N = cfg.num_envs
        self.max_steps = int(round(cfg.max_episode_length_s / cfg.dt))

        self.pos = torch.zeros(N, 2, device=self.device)
        self.yaw = torch.zeros(N, device=self.device)
        self.vel_body = torch.zeros(N, 3, device=self.device)  # vx, vy, wz (current, lagged)
        self.prev_action = torch.zeros(N, 3, device=self.device)
        self.door_center_x = torch.zeros(N, device=self.device)
        self.episode_len = torch.zeros(N, dtype=torch.long, device=self.device)
        self.prev_distance = torch.zeros(N, device=self.device)

        self._lidar_angles = torch.linspace(
            -math.pi, math.pi, steps=8, device=self.device
        )[:-1]  # 7 rays, evenly spaced (avoids duplicate wraparound ray)

        self.reset(torch.arange(N, device=self.device))

    # ------------------------------------------------------------------ #
    # Geometry helpers
    # ------------------------------------------------------------------ #

    def door_pos(self) -> torch.Tensor:
        return torch.stack([self.door_center_x, -torch.full_like(self.door_center_x, self.cfg.room_half_y)], dim=-1)

    def door_normal_inward(self) -> torch.Tensor:
        # South wall's inward (into-room) normal is +y for every env.
        n = torch.zeros(self.cfg.num_envs, 2, device=self.device)
        n[:, 1] = 1.0
        return n

    def target_pose(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (target_pos [N,2], target_yaw [N]) computed from door pose + normal + stand-off distance."""
        normal = self.door_normal_inward()
        target_pos = self.door_pos() + normal * self.cfg.stand_off_distance
        # Facing the door means heading from target_pos towards door_pos, i.e. -normal direction.
        target_yaw = torch.atan2(-normal[:, 1], -normal[:, 0])
        return target_pos, target_yaw

    def _dist_to_walls(self, pos: torch.Tensor, angles: torch.Tensor) -> torch.Tensor:
        """Ray-march distance from `pos` to the room boundary along `angles` (world frame). angles: (N, K)."""
        hx, hy = self.cfg.room_half_x, self.cfg.room_half_y
        cos_a, sin_a = torch.cos(angles), torch.sin(angles)
        px = pos[:, 0:1].expand_as(cos_a)
        py = pos[:, 1:2].expand_as(sin_a)
        eps = 1e-6
        t_x = torch.where(cos_a > 0, (hx - px) / (cos_a + eps), (-hx - px) / (cos_a - eps))
        t_y = torch.where(sin_a > 0, (hy - py) / (sin_a + eps), (-hy - py) / (sin_a - eps))
        t_x = torch.where(cos_a.abs() < eps, torch.full_like(t_x, float("inf")), t_x)
        t_y = torch.where(sin_a.abs() < eps, torch.full_like(t_y, float("inf")), t_y)
        return torch.minimum(t_x.clamp_min(0.0), t_y.clamp_min(0.0))

    def _min_wall_clearance(self, pos: torch.Tensor) -> torch.Tensor:
        hx, hy = self.cfg.room_half_x, self.cfg.room_half_y
        clearance = torch.minimum(hx - pos[:, 0].abs(), hy - pos[:, 1].abs())
        return clearance

    # ------------------------------------------------------------------ #
    # Reset / step
    # ------------------------------------------------------------------ #

    def reset(self, env_ids: torch.Tensor) -> None:
        if env_ids.numel() == 0:
            return
        cfg = self.cfg
        n = env_ids.numel()
        margin = cfg.spawn_min_wall_clearance
        self.pos[env_ids, 0] = (torch.rand(n, device=self.device) * 2 - 1) * (cfg.room_half_x - margin)
        self.pos[env_ids, 1] = (torch.rand(n, device=self.device) * 2 - 1) * (cfg.room_half_y - margin)
        self.yaw[env_ids] = (torch.rand(n, device=self.device) * 2 - 1) * math.pi
        self.vel_body[env_ids] = 0.0
        self.prev_action[env_ids] = 0.0
        lo, hi = cfg.door_center_x_range
        self.door_center_x[env_ids] = lo + torch.rand(n, device=self.device) * (hi - lo)
        self.episode_len[env_ids] = 0

        target_pos, _ = self.target_pose()
        self.prev_distance[env_ids] = torch.linalg.norm(self.pos[env_ids] - target_pos[env_ids], dim=-1)

    def step(self, actions: torch.Tensor) -> tuple[dict[str, torch.Tensor], torch.Tensor, torch.Tensor, torch.Tensor, dict]:
        cfg = self.cfg
        actions = actions.clone()
        actions[:, 0:2] = actions[:, 0:2].clamp(-cfg.max_lin_vel, cfg.max_lin_vel)
        actions[:, 2] = actions[:, 2].clamp(-cfg.max_ang_vel, cfg.max_ang_vel)

        alpha = cfg.dt / cfg.vel_tau
        self.vel_body += alpha * (actions - self.vel_body)

        cos_y, sin_y = torch.cos(self.yaw), torch.sin(self.yaw)
        vx_w = self.vel_body[:, 0] * cos_y - self.vel_body[:, 1] * sin_y
        vy_w = self.vel_body[:, 0] * sin_y + self.vel_body[:, 1] * cos_y
        self.pos[:, 0] += vx_w * cfg.dt
        self.pos[:, 1] += vy_w * cfg.dt
        self.yaw = torch.atan2(torch.sin(self.yaw + self.vel_body[:, 2] * cfg.dt), torch.cos(self.yaw + self.vel_body[:, 2] * cfg.dt))

        self.episode_len += 1

        target_pos, target_yaw = self.target_pose()
        pos_error = torch.linalg.norm(self.pos - target_pos, dim=-1)
        yaw_error = torch.atan2(torch.sin(self.yaw - target_yaw), torch.cos(self.yaw - target_yaw)).abs()
        lin_speed = torch.linalg.norm(self.vel_body[:, :2], dim=-1)
        ang_speed = self.vel_body[:, 2].abs()

        clearance = self._min_wall_clearance(self.pos)
        collided = clearance < cfg.robot_radius

        success = (
            (pos_error < cfg.pos_tolerance)
            & (yaw_error < cfg.yaw_tolerance)
            & (lin_speed < cfg.lin_vel_tolerance)
            & (ang_speed < cfg.ang_vel_tolerance)
        )
        timed_out = self.episode_len >= self.max_steps

        reward, info = self._compute_reward(pos_error, yaw_error, lin_speed, ang_speed, collided, success, actions)

        terminated = collided | success
        truncated = timed_out & ~terminated

        self.prev_action = actions
        self.prev_distance = pos_error

        obs = self._get_obs(target_pos, target_yaw, pos_error)

        info.update(
            success=success,
            collision=collided,
            timeout=timed_out,
            pos_error=pos_error,
            yaw_error=yaw_error,
        )

        done_ids = torch.nonzero(terminated | truncated, as_tuple=False).squeeze(-1)
        self.reset(done_ids)

        return obs, reward, terminated, truncated, info

    def _compute_reward(self, pos_error, yaw_error, lin_speed, ang_speed, collided, success, actions):
        cfg = self.cfg
        progress = (self.prev_distance - pos_error) * cfg.w_progress

        positioning = torch.exp(-pos_error / cfg.positioning_pos_std) * torch.exp(-yaw_error / cfg.positioning_yaw_std)
        positioning = positioning * cfg.w_positioning

        orientation = torch.cos(yaw_error) * cfg.w_orientation

        near = pos_error < cfg.near_radius_for_stability
        stability = torch.where(near, -(lin_speed + ang_speed) * cfg.w_stability, torch.zeros_like(pos_error))

        action_rate = ((actions - self.prev_action) ** 2).sum(dim=-1) * cfg.w_action_rate_penalty
        action_penalty = (actions**2).sum(dim=-1) * cfg.w_action_penalty

        reward = progress + positioning + orientation + stability + action_rate + action_penalty
        reward = reward + collided.float() * cfg.w_collision_penalty
        reward = reward + success.float() * cfg.w_success_bonus
        timed_out_not_success = (self.episode_len >= self.max_steps) & ~success & ~collided
        reward = reward + timed_out_not_success.float() * cfg.w_timeout_penalty

        info = {
            "reward/progress": progress.mean().item(),
            "reward/positioning": positioning.mean().item(),
            "reward/orientation": orientation.mean().item(),
            "reward/stability": stability.mean().item(),
            "reward/action_rate": action_rate.mean().item(),
        }
        return reward, info

    def _get_obs(self, target_pos, target_yaw, pos_error) -> dict[str, torch.Tensor]:
        cfg = self.cfg
        cos_y, sin_y = torch.cos(self.yaw), torch.sin(self.yaw)
        rel = target_pos - self.pos
        rel_body_x = rel[:, 0] * cos_y + rel[:, 1] * sin_y
        rel_body_y = -rel[:, 0] * sin_y + rel[:, 1] * cos_y

        target_yaw_error = torch.atan2(torch.sin(self.yaw - target_yaw), torch.cos(self.yaw - target_yaw))

        angles = self._lidar_angles.unsqueeze(0) + self.yaw.unsqueeze(-1)
        lidar = self._dist_to_walls(self.pos, angles).clamp(max=10.0)

        actor_obs = torch.cat(
            [
                rel_body_x.unsqueeze(-1),
                rel_body_y.unsqueeze(-1),
                pos_error.unsqueeze(-1),
                torch.sin(target_yaw_error).unsqueeze(-1),
                torch.cos(target_yaw_error).unsqueeze(-1),
                self.vel_body,
                self.prev_action,
                lidar,
            ],
            dim=-1,
        )
        if cfg.obs_noise_std > 0:
            actor_obs = actor_obs + torch.randn_like(actor_obs) * cfg.obs_noise_std

        door_pos = self.door_pos()
        critic_obs = torch.cat(
            [
                actor_obs,
                self.pos,
                self.yaw.unsqueeze(-1),
                door_pos,
                self.door_normal_inward(),
                target_pos,
                target_yaw.unsqueeze(-1),
            ],
            dim=-1,
        )
        return {"actor": actor_obs, "critic": critic_obs}

    @property
    def actor_obs_dim(self) -> int:
        return 2 + 1 + 2 + 3 + 3 + (self._lidar_angles.numel())

    @property
    def critic_obs_dim(self) -> int:
        return self.actor_obs_dim + 3 + 2 + 2 + 3

    @property
    def action_dim(self) -> int:
        return 3
