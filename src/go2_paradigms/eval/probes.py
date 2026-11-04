"""MetricProbe implementations (SPEC.md §8, core.interfaces.MetricProbe).

Each probe only ever touches `env` (a live ManagerBasedRLEnv), `actions`, and `dones` --
never an agent object, never a reward value. That's not a style preference, it's the
enforcement mechanism for §8's "no arm's reward function is a metric" rule: a probe
that could read the reward manager would be one copy-paste away from smuggling a
training objective in as an evaluation metric.

Four of METRIC_SCHEMA's 19 keys genuinely can't come from a probe at all, and
eval/harness.py is responsible for supplying them instead:

* `inference_latency_ms_mean` / `inference_latency_ms_p99` / `param_count` -- these are
  properties of the *agent*, not the environment; a probe that could read them would
  have to import agent code, which §8 forbids. The harness times its own
  `agent.act()` calls and reads `agent.param_count` directly.
* `env_steps_to_80pct` / `wall_clock_hours` / `gpu_hours` -- properties of a *training
  run's history*, not of an eval rollout. These come from the training script's own
  progress log (e.g. `train_ppo.py`'s `progress.jsonl`), supplied to the harness as
  metadata, not computed here.

`ang_vel_mae` and `lin_vel_mae` are split "flat vs on-obstacle" using
`mean_terrain_level > 0` as the on-obstacle proxy (§5.3's terrain-level curriculum is
the only per-step difficulty signal available without a full per-tile-type lookup) --
documented approximation, same disclosure style as env/rewards.py's own.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.managers import SceneEntityCfg

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

_FOOT_CONTACT_CFG = SceneEntityCfg("contact_forces", body_names=".*_foot")
_NON_FOOT_CONTACT_CFG = SceneEntityCfg("contact_forces", body_names="^(?!.*_foot$).*")
_FOOT_BODY_CFG = SceneEntityCfg("robot", body_names=".*_foot")


class SuccessAndTerrainProbe:
    """success_rate, mean_terrain_level.

    "Success" has no dedicated termination in this velocity-tracking env (unlike a
    goal-reaching task) -- the defensible proxy is "survived the full episode without
    falling," i.e. terminated by timeout rather than illegal base contact.
    """

    name = "success_and_terrain"

    def __init__(self) -> None:
        self._successes = 0
        self._episodes = 0
        self._terrain_level_sum = 0.0
        self._terrain_level_n = 0

    def reset(self, env_ids: torch.Tensor) -> None:
        del env_ids  # per-episode counters are global sums, not per-env state to clear

    def step(self, env: "ManagerBasedRLEnv", actions: torch.Tensor, dones: torch.Tensor) -> None:
        del actions
        dones_bool = dones.bool()
        if dones_bool.any():
            timed_out = env.termination_manager.get_term("time_out")[dones_bool]
            self._successes += int(timed_out.sum().item())
            self._episodes += int(dones_bool.sum().item())
        level = env.scene.terrain.terrain_levels.float().mean().item()
        self._terrain_level_sum += level
        self._terrain_level_n += 1

    def compute(self) -> dict[str, torch.Tensor]:
        success_rate = self._successes / self._episodes if self._episodes else float("nan")
        mean_level = self._terrain_level_sum / self._terrain_level_n if self._terrain_level_n else float("nan")
        return {
            "success_rate": torch.tensor(success_rate),
            "mean_terrain_level": torch.tensor(mean_level),
        }


class DistanceProbe:
    """distance_before_failure (m) -- xy distance travelled per episode, averaged over
    episodes that ended in a fall (illegal base contact), not a timeout: the metric is
    about how far it gets before failing, not how far a successful run happened to go.
    """

    name = "distance"

    def __init__(self, num_envs: int, device) -> None:
        self._device = device
        self._distance = torch.zeros(num_envs, device=device)
        self._last_pos = None
        self._fall_distances: list[float] = []

    def reset(self, env_ids: torch.Tensor) -> None:
        self._distance[env_ids] = 0.0
        if self._last_pos is not None:
            self._last_pos = None  # force a resync next step, positions just jumped

    def step(self, env: "ManagerBasedRLEnv", actions: torch.Tensor, dones: torch.Tensor) -> None:
        del actions
        pos = env.scene["robot"].data.root_pos_w.torch[:, :2]
        if self._last_pos is not None and self._last_pos.shape == pos.shape:
            self._distance += torch.linalg.norm(pos - self._last_pos, dim=-1)
        self._last_pos = pos.clone()

        dones_bool = dones.bool()
        if dones_bool.any():
            timed_out = env.termination_manager.get_term("time_out")[dones_bool]
            fell = ~timed_out.bool()
            if fell.any():
                self._fall_distances.extend(self._distance[dones_bool][fell].tolist())
            self._distance[dones_bool] = 0.0

    def compute(self) -> dict[str, torch.Tensor]:
        value = sum(self._fall_distances) / len(self._fall_distances) if self._fall_distances else float("nan")
        return {"distance_before_failure": torch.tensor(value)}


class VelocityTrackingProbe:
    """lin_vel_mae, ang_vel_mae -- mean absolute tracking error against the commanded
    base velocity, split flat vs on-obstacle (see module docstring for the proxy)."""

    name = "velocity_tracking"

    def __init__(self) -> None:
        self._lin_err_flat: list[float] = []
        self._lin_err_obstacle: list[float] = []
        self._ang_err_flat: list[float] = []
        self._ang_err_obstacle: list[float] = []

    def reset(self, env_ids: torch.Tensor) -> None:
        del env_ids

    def step(self, env: "ManagerBasedRLEnv", actions: torch.Tensor, dones: torch.Tensor) -> None:
        del actions, dones
        robot = env.scene["robot"]
        cmd = env.command_manager.get_command("base_velocity")
        lin_err = torch.linalg.norm(cmd[:, :2] - robot.data.root_lin_vel_b.torch[:, :2], dim=-1)
        ang_err = torch.abs(cmd[:, 2] - robot.data.root_ang_vel_b.torch[:, 2])
        on_obstacle = env.scene.terrain.terrain_levels.float() > 0

        self._lin_err_flat.extend(lin_err[~on_obstacle].tolist())
        self._lin_err_obstacle.extend(lin_err[on_obstacle].tolist())
        self._ang_err_flat.extend(ang_err[~on_obstacle].tolist())
        self._ang_err_obstacle.extend(ang_err[on_obstacle].tolist())

    @staticmethod
    def _mean(values: list[float]) -> float:
        return sum(values) / len(values) if values else float("nan")

    def compute(self) -> dict[str, torch.Tensor]:
        # "reported flat vs on-obstacle separately" (§8.1) but the schema reserves one
        # key -- stored as a 2-element [flat, on_obstacle] tensor rather than inventing
        # extra top-level keys, which would break the frozen exact-key-set contract.
        return {
            "lin_vel_mae": torch.tensor([self._mean(self._lin_err_flat), self._mean(self._lin_err_obstacle)]),
            "ang_vel_mae": torch.tensor([self._mean(self._ang_err_flat), self._mean(self._ang_err_obstacle)]),
        }


class SafetyProbe:
    """foot_collisions_per_m, body_collisions_per_s, stumbles_per_s, falls_per_km --
    the ViNL-convention obstacle-safety metrics (§8.1)."""

    name = "safety"

    def __init__(self, num_envs: int, device) -> None:
        self._device = device
        self._last_pos = None
        # Cumulative across the whole eval run, never reset per-episode -- the "_per_m"
        # / "_per_km" metrics normalize by total distance travelled, "_per_s" ones by
        # total wall time in sim, and conflating the two (both originally driven off
        # the same time-based denominator) silently mislabels three of these four
        # numbers with the wrong unit.
        self._total_distance_m = 0.0
        self._time_s = 0.0
        self._foot_collisions = 0
        self._body_collisions = 0
        self._stumbles = 0
        self._falls = 0

    def reset(self, env_ids: torch.Tensor) -> None:
        del env_ids  # cumulative totals, nothing per-env to clear

    def step(self, env: "ManagerBasedRLEnv", actions: torch.Tensor, dones: torch.Tensor) -> None:
        del actions
        pos = env.scene["robot"].data.root_pos_w.torch[:, :2]
        if self._last_pos is not None and self._last_pos.shape == pos.shape:
            self._total_distance_m += torch.linalg.norm(pos - self._last_pos, dim=-1).sum().item()
        self._last_pos = pos.clone()
        self._time_s += env.step_dt * env.num_envs

        foot_sensor = env.scene.sensors[_FOOT_CONTACT_CFG.name]
        foot_forces = foot_sensor.data.net_forces_w.torch[:, _FOOT_CONTACT_CFG.body_ids, :]
        edge_hit = torch.linalg.norm(foot_forces, dim=-1).max(dim=-1).values > 1.0
        self._foot_collisions += int(edge_hit.sum().item())

        non_foot_sensor = env.scene.sensors[_NON_FOOT_CONTACT_CFG.name]
        non_foot_forces = non_foot_sensor.data.net_forces_w.torch[:, _NON_FOOT_CONTACT_CFG.body_ids, :]
        self._body_collisions += int((torch.linalg.norm(non_foot_forces, dim=-1) > 1.0).any(dim=-1).sum().item())

        xy = torch.linalg.norm(foot_forces[..., :2], dim=-1)
        z = foot_forces[..., 2].abs()
        robot = env.scene["robot"]
        foot_speed = torch.linalg.norm(robot.data.body_lin_vel_w.torch[:, _FOOT_BODY_CFG.body_ids, :2], dim=-1)
        stumble = ((xy > 4.0 * z) & (foot_speed > 0.15)).any(dim=-1)
        self._stumbles += int(stumble.sum().item())

        dones_bool = dones.bool()
        if dones_bool.any():
            timed_out = env.termination_manager.get_term("time_out")[dones_bool]
            self._falls += int((~timed_out.bool()).sum().item())

    def compute(self) -> dict[str, torch.Tensor]:
        distance_km = max(self._total_distance_m, 1e-6) / 1000.0
        return {
            "foot_collisions_per_m": torch.tensor(self._foot_collisions / max(self._total_distance_m, 1e-6)),
            "body_collisions_per_s": torch.tensor(self._body_collisions / max(self._time_s, 1e-6)),
            "stumbles_per_s": torch.tensor(self._stumbles / max(self._time_s, 1e-6)),
            "falls_per_km": torch.tensor(self._falls / distance_km),
        }


class EfficiencyProbe:
    """cost_of_transport, mean_torque, torque_saturation_frac."""

    name = "efficiency"

    def __init__(self, effort_limit: float) -> None:
        self._effort_limit = effort_limit
        self._torque_sum = 0.0
        self._torque_abs_n = 0
        self._saturated = 0
        self._total_joint_readings = 0
        self._cot_numerator = 0.0
        self._cot_distance = 0.0

    def reset(self, env_ids: torch.Tensor) -> None:
        del env_ids

    def step(self, env: "ManagerBasedRLEnv", actions: torch.Tensor, dones: torch.Tensor) -> None:
        del actions, dones
        robot = env.scene["robot"]
        torque = robot.data.applied_torque.torch
        joint_vel = robot.data.joint_vel.torch
        power = torch.abs(torque * joint_vel).sum(dim=-1)
        speed = torch.linalg.norm(robot.data.root_lin_vel_b.torch[:, :2], dim=-1).clamp(min=1e-3)

        self._torque_sum += torque.abs().sum().item()
        self._total_joint_readings += torque.numel()
        self._saturated += int((torque.abs() > 0.95 * self._effort_limit).sum().item())
        self._cot_numerator += power.sum().item() * env.step_dt
        self._cot_distance += (speed * env.step_dt).sum().item()

    def compute(self) -> dict[str, torch.Tensor]:
        mean_torque = self._torque_sum / self._total_joint_readings if self._total_joint_readings else float("nan")
        sat_frac = self._saturated / self._total_joint_readings if self._total_joint_readings else float("nan")
        # Cost of transport = energy / (weight * distance) -- weight left as a constant
        # factor of 1 (robot mass not threaded through here); comparisons between arms
        # on the same robot are still valid since the missing factor is identical.
        cot = self._cot_numerator / max(self._cot_distance, 1e-6)
        return {
            "mean_torque": torch.tensor(mean_torque),
            "torque_saturation_frac": torch.tensor(sat_frac),
            "cost_of_transport": torch.tensor(cot),
        }


class SmoothnessProbe:
    """action_rate_rms, joint_acc_rms."""

    name = "smoothness"

    def __init__(self) -> None:
        self._last_action: torch.Tensor | None = None
        self._action_rate_sq_sum = 0.0
        self._action_rate_n = 0
        self._joint_acc_sq_sum = 0.0
        self._joint_acc_n = 0

    def reset(self, env_ids: torch.Tensor) -> None:
        del env_ids
        self._last_action = None  # actions jumped across a reset; resync next step

    def step(self, env: "ManagerBasedRLEnv", actions: torch.Tensor, dones: torch.Tensor) -> None:
        del dones
        if self._last_action is not None and self._last_action.shape == actions.shape:
            rate = actions - self._last_action
            self._action_rate_sq_sum += (rate**2).sum().item()
            self._action_rate_n += rate.numel()
        self._last_action = actions.clone()

        joint_acc = env.scene["robot"].data.joint_acc.torch
        self._joint_acc_sq_sum += (joint_acc**2).sum().item()
        self._joint_acc_n += joint_acc.numel()

    def compute(self) -> dict[str, torch.Tensor]:
        action_rate_rms = (self._action_rate_sq_sum / self._action_rate_n) ** 0.5 if self._action_rate_n else float("nan")
        joint_acc_rms = (self._joint_acc_sq_sum / self._joint_acc_n) ** 0.5 if self._joint_acc_n else float("nan")
        return {
            "action_rate_rms": torch.tensor(action_rate_rms),
            "joint_acc_rms": torch.tensor(joint_acc_rms),
        }


def build_default_probes(env: "ManagerBasedRLEnv") -> list:
    """The rollout-computable subset of METRIC_SCHEMA (15 of 19 keys -- see module
    docstring for the other 4)."""
    # Read from the same pinned config actuator_metadata() already uses (§5.4), not a
    # live runtime actuator object -- that config is the one place this project has
    # already verified the attribute name (`effort_limit`) against the real asset.
    from go2_paradigms.env.go2_obstacle_env_cfg import actuator_metadata

    effort_limit = actuator_metadata()["effort_limit"]
    return [
        SuccessAndTerrainProbe(),
        DistanceProbe(env.num_envs, env.device),
        VelocityTrackingProbe(),
        SafetyProbe(env.num_envs, env.device),
        EfficiencyProbe(effort_limit),
        SmoothnessProbe(),
    ]
