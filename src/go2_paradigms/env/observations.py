"""Custom ObsTerms + the six observation groups (SPEC.md §5.3).

`P` (45-dim proprioceptive core) is defined once as a list of (name, func, scale,
noise) tuples and spliced into every group that needs it, so the six groups can never
silently drift apart on what "P" means -- the single most common silent confound this
literature has (module docstring of the corruption-flag test, §5.3).

`base_lin_vel` is deliberately absent from every policy_* group (§7): it's the crux of
the whole deployability guard, so it must never sneak back in through a helper that
"just returns the full proprio vector."
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.envs import mdp as base_mdp
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils.configclass import configclass
from isaaclab.utils.noise import UniformNoiseCfg as Unoise

from go2_paradigms.env.events import delayed

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

HISTORY_LENGTH = 10

# (attr name, mdp func, scale, noise range or None) -- SPEC.md §5.3 table, in order.
P_TERMS: list[tuple[str, object, float, tuple[float, float] | None]] = [
    ("base_ang_vel", base_mdp.base_ang_vel, 0.25, (-0.2, 0.2)),
    ("projected_gravity", base_mdp.projected_gravity, 1.0, (-0.05, 0.05)),
    ("velocity_commands", base_mdp.generated_commands, 1.0, None),
    ("joint_pos_rel", base_mdp.joint_pos_rel, 1.0, (-0.01, 0.01)),
    ("joint_vel_rel", base_mdp.joint_vel_rel, 0.05, (-1.5, 1.5)),
    ("last_action", base_mdp.last_action, 1.0, None),
]
_COMMAND_PARAMS = {"velocity_commands": {"command_name": "base_velocity"}}


def _add_proprio_terms(group: ObsGroup, *, delay_channel: str | None, with_history: bool = True) -> None:
    """Add P's 6 current-step terms, plus (if `with_history`) their 10-step history
    duplicates, as instance attributes on `group` (an ObsGroup instance) -- 45 + 450 =
    495 dims total for the policy_* groups. Set on the *instance*, not the class
    (matches rl/isaac_lab/terrain_rewards.py's identical __post_init__ + setattr
    pattern) -- ObservationManager discovers terms from `self.cfg.__dict__`, and
    mutating the class would leak fields across every group instance built from it,
    including any PLAY/eval variant.

    `with_history=False` for critic/wm_encoder (§5.3: 263/232 dims, no history block --
    confirmed by actually building a live ObservationManager: both groups came back
    450 dims too large before this flag existed, since history duplicates were
    unconditional here regardless of the group).

    `delay_channel`, if given, wraps the *current-step* terms in events.delayed() so
    the group experiences the proprio/exteroception latency of §5.6; the history block
    is left undelayed (an accepted approximation -- see env/events.py's module docstring
    on scope) so it isn't duplicated on top of an already-delayed signal.
    """
    for name, func, scale, noise_range in P_TERMS:
        params = dict(_COMMAND_PARAMS.get(name, {}))
        step_func = delayed(func, delay_channel, max_lag=1) if delay_channel else func
        noise = Unoise(n_min=noise_range[0], n_max=noise_range[1]) if noise_range else None
        setattr(group, name, ObsTerm(func=step_func, scale=scale, noise=noise, params=dict(params)))
        if with_history:
            setattr(
                group,
                f"{name}_history",
                ObsTerm(
                    func=func,
                    scale=scale,
                    params=dict(params),
                    history_length=HISTORY_LENGTH,
                    flatten_history_dim=True,
                ),
            )


def height_scan(env: "ManagerBasedRLEnv", sensor_cfg: SceneEntityCfg, offset: float = 0.5) -> torch.Tensor:
    """17x11 grid height-scan relative to the robot base, clipped to +-1 with a -0.5
    offset (§5.3) -- thin wrapper around the stock mdp term so `clip`/`offset` are
    documented at the one call site instead of scattered across every group."""
    return base_mdp.height_scan(env, sensor_cfg=sensor_cfg, offset=offset)


def _depth_image_chw(env: "ManagerBasedRLEnv") -> torch.Tensor:
    """(N, 1, 58, 87) depth image, channel-first for the CNN trunk (matches
    rl/isaac_lab/observations.py's depth_image_chw convention)."""
    depth = base_mdp.image(env, sensor_cfg=SceneEntityCfg("depth_camera"), data_type="distance_to_image_plane")
    if depth.dim() == 3:
        depth = depth.unsqueeze(-1)
    return depth.permute(0, 3, 1, 2)


def _foot_nearest_ray_height(
    env: "ManagerBasedRLEnv", asset_cfg: SceneEntityCfg, sensor_name: str = "height_scanner"
) -> torch.Tensor:
    """Approximate terrain height under each foot by nearest-neighbour lookup into the
    shared height-scanner's ray grid -- avoids spawning 4 extra per-foot raycasters for
    a privileged (critic-only, not deployed) observation. Returns (N, 4).

    `asset_cfg` is a resolved SceneEntityCfg (body_ids populated once at term
    construction), not `robot.find_bodies(...)` called fresh every step -- regex body
    resolution is expensive and meant to run once (matches this project's own
    `_base_contact_cfg` lazy-caching convention in rl/isaac_lab/terminations.py).

    A ray that misses all geometry reports `ray_hits_w.z = inf`/`-inf` (confirmed by
    actually stepping a live env: `foot_clearance`'s reward went to +inf downstream of
    this within the first 5 steps) -- Isaac Lab's own stock `mdp.height_scan` has the
    same property and relies entirely on the caller clipping the *observation*, which
    doesn't help a reward term reading raw ray hits directly. Sanitized here by
    treating a missed ray as being at the foot's own current height (zero clearance
    error, not a reward spike) rather than propagating +-inf.
    """
    sensor = env.scene.sensors[sensor_name]
    robot = env.scene[asset_cfg.name]
    foot_pos_w = robot.data.body_pos_w.torch[:, asset_cfg.body_ids, :2]  # (N, 4, 2)
    foot_height = robot.data.body_pos_w.torch[:, asset_cfg.body_ids, 2]  # (N, 4)
    ray_hits_xy = sensor.data.ray_hits_w.torch[..., :2]  # (N, R, 2)
    ray_hits_z = torch.nan_to_num(sensor.data.ray_hits_w.torch[..., 2], posinf=0.0, neginf=0.0, nan=0.0)  # (N, R)
    ray_hit_valid = torch.isfinite(sensor.data.ray_hits_w.torch[..., 2])  # (N, R)
    dist = torch.cdist(foot_pos_w, ray_hits_xy)  # (N, 4, R)
    dist = torch.where(ray_hit_valid.unsqueeze(1), dist, torch.full_like(dist, float("inf")))
    nearest = dist.argmin(dim=-1)  # (N, 4)
    picked = torch.gather(ray_hits_z, 1, nearest)  # (N, 4)
    # if literally every ray missed (all-inf row), argmin/dist are meaningless -- fall
    # back to the foot's own height so the caller sees zero clearance error, not junk.
    any_valid = ray_hit_valid.any(dim=-1, keepdim=True).expand_as(picked)  # (N, 4)
    return torch.where(any_valid, picked, foot_height)


def privileged_base_lin_vel(env: "ManagerBasedRLEnv") -> torch.Tensor:
    return base_mdp.base_lin_vel(env)


def privileged_friction(env: "ManagerBasedRLEnv") -> torch.Tensor:
    from go2_paradigms.env.events import _priv_cache

    return _priv_cache(env)["friction"]


def privileged_restitution(env: "ManagerBasedRLEnv") -> torch.Tensor:
    from go2_paradigms.env.events import _priv_cache

    return _priv_cache(env)["restitution"].unsqueeze(-1)


def privileged_mass_and_com(env: "ManagerBasedRLEnv") -> torch.Tensor:
    from go2_paradigms.env.events import _priv_cache

    priv = _priv_cache(env)
    return torch.cat([priv["added_mass"].unsqueeze(-1), priv["com_offset"]], dim=-1)


def privileged_external_wrench(env: "ManagerBasedRLEnv") -> torch.Tensor:
    from go2_paradigms.env.events import _priv_cache

    return _priv_cache(env)["external_wrench"]


def privileged_foot_contact_force_z(env: "ManagerBasedRLEnv", sensor_cfg: SceneEntityCfg) -> torch.Tensor:
    sensor = env.scene.sensors[sensor_cfg.name]
    return sensor.data.net_forces_w.torch[:, sensor_cfg.body_ids, 2]


def privileged_foot_air_time(env: "ManagerBasedRLEnv", sensor_cfg: SceneEntityCfg) -> torch.Tensor:
    sensor = env.scene.sensors[sensor_cfg.name]
    return sensor.data.last_air_time.torch[:, sensor_cfg.body_ids]


def privileged_terrain_height_under_feet(env: "ManagerBasedRLEnv", asset_cfg: SceneEntityCfg) -> torch.Tensor:
    robot = env.scene[asset_cfg.name]
    foot_height = robot.data.body_pos_w.torch[:, asset_cfg.body_ids, 2]
    return foot_height - _foot_nearest_ray_height(env, asset_cfg)


def privileged_terrain_level(env: "ManagerBasedRLEnv") -> torch.Tensor:
    terrain = env.scene.terrain
    levels = terrain.terrain_levels.float() if hasattr(terrain, "terrain_levels") else torch.zeros(env.num_envs, device=env.device)
    return levels.unsqueeze(-1)


_FOOT_SENSOR_CFG = SceneEntityCfg("contact_forces", body_names=".*_foot")
_FOOT_BODY_CFG = SceneEntityCfg("robot", body_names=".*_foot")


@configclass
class Go2ObstacleObservationsCfg:
    @configclass
    class PolicyBlindCfg(ObsGroup):
        """495 dims: P(45) + 10-step history(450). No height_scan -- the exteroception
        ablation arm (A1)."""

        def __post_init__(self):
            _add_proprio_terms(self, delay_channel="proprio")
            self.enable_corruption = True
            self.concatenate_terms = True

    @configclass
    class PolicyScanCfg(ObsGroup):
        """682 dims: P(45) + height_scan(187) + 10-step history(450)."""

        def __post_init__(self):
            _add_proprio_terms(self, delay_channel="proprio")
            self.height_scan = ObsTerm(
                func=delayed(height_scan, "extero", max_lag=3),
                params={"sensor_cfg": SceneEntityCfg("height_scanner")},
                clip=(-1.0, 1.0),
                noise=Unoise(n_min=-0.02, n_max=0.02),
            )
            self.enable_corruption = True
            self.concatenate_terms = True

    @configclass
    class PolicyDepthCfg(ObsGroup):
        """P(45) + 10-step history(450), concatenated, plus an unconcatenated depth
        image term for the CNN trunk (mirrors rl/isaac_lab/observations.py's
        VisionObsCfg pattern) -- A2's perception-realism arm."""

        def __post_init__(self):
            _add_proprio_terms(self, delay_channel="proprio")
            self.enable_corruption = True
            self.concatenate_terms = True

    @configclass
    class DepthImageCfg(ObsGroup):
        """Kept as its own group (not spliced into PolicyDepthCfg) since it must stay
        unconcatenated (image shape, not a flat vector) -- same reasoning as
        rl/isaac_lab/observations.py's VisionObsCfg/DepthObsCfg."""

        depth = ObsTerm(
            func=delayed(_depth_image_chw, "extero", max_lag=3),
            noise=None,
        )

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    @configclass
    class CriticCfg(ObsGroup):
        """263 dims: P(45) + height_scan(187) + privileged(31). Noise-free, no
        latency -- the critic only ever exists in simulation (§0 rule 2)."""

        def __post_init__(self):
            _add_proprio_terms(self, delay_channel=None, with_history=False)
            self.height_scan = ObsTerm(func=height_scan, params={"sensor_cfg": SceneEntityCfg("height_scanner")}, clip=(-1.0, 1.0))
            self.privileged_base_lin_vel = ObsTerm(func=privileged_base_lin_vel)
            self.privileged_friction = ObsTerm(func=privileged_friction)
            self.privileged_restitution = ObsTerm(func=privileged_restitution)
            self.privileged_mass_and_com = ObsTerm(func=privileged_mass_and_com)
            self.privileged_external_wrench = ObsTerm(func=privileged_external_wrench)
            self.privileged_foot_contact_force_z = ObsTerm(func=privileged_foot_contact_force_z, params={"sensor_cfg": _FOOT_SENSOR_CFG})
            self.privileged_foot_air_time = ObsTerm(func=privileged_foot_air_time, params={"sensor_cfg": _FOOT_SENSOR_CFG})
            self.privileged_terrain_height_under_feet = ObsTerm(
                func=privileged_terrain_height_under_feet, params={"asset_cfg": _FOOT_BODY_CFG}
            )
            self.privileged_terrain_level = ObsTerm(func=privileged_terrain_level)
            self.enable_corruption = False
            self.concatenate_terms = True

    @configclass
    class WmEncoderCfg(ObsGroup):
        """232 dims: P(45) + height_scan(187) -- the world model's regression target
        input, not an actor group, so noise-free like the critic (§0 rule 2: reserved
        for reconstruction targets, never an actor's input)."""

        def __post_init__(self):
            _add_proprio_terms(self, delay_channel=None, with_history=False)
            self.height_scan = ObsTerm(func=height_scan, params={"sensor_cfg": SceneEntityCfg("height_scanner")}, clip=(-1.0, 1.0))
            self.enable_corruption = False
            self.concatenate_terms = True

    @configclass
    class CommandCfg(ObsGroup):
        """Tier-B output slot (3 or 8 dims) -- populated by the VLA arms' hierarchical
        command head; not wired to a real term until agents/vla_agent.py exists. A
        genuinely empty ObsGroup risks the ObservationManager choking on a zero-term
        concatenation, so this carries a 3-dim zero placeholder rather than nothing --
        replace `placeholder_zero` with the real command term when D0/D1 land."""

        # NOT leading-underscore-named: Isaac Lab's manager term discovery skips any
        # cfg attribute whose name starts with "_" when collecting terms.
        placeholder_zero = ObsTerm(func=lambda env: torch.zeros(env.num_envs, 3, device=env.device))

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    policy_blind: PolicyBlindCfg = PolicyBlindCfg()
    policy_scan: PolicyScanCfg = PolicyScanCfg()
    critic: CriticCfg = CriticCfg()
    wm_encoder: WmEncoderCfg = WmEncoderCfg()
    command: CommandCfg = CommandCfg()
    # policy_depth/depth_image are NOT declared here: Isaac Lab's ObservationManager
    # computes every declared group unconditionally on every reset/step (there's no
    # lazy, "only if some arm subscribes" evaluation), so a group whose terms need the
    # depth camera sensor would KeyError on any env built from the base
    # Go2ObstacleSceneCfg (no camera) -- confirmed by actually building a live env.
    # See Go2ObstacleDepthObservationsCfg below, paired with Go2ObstacleDepthSceneCfg /
    # Go2ObstacleDepthEnvCfg (env/go2_obstacle_env_cfg.py) for A2.


@configclass
class Go2ObstacleDepthObservationsCfg(Go2ObstacleObservationsCfg):
    """A2 only (§10) -- adds the two camera-dependent groups on top of the base set.
    Pair with `Go2ObstacleDepthSceneCfg`/`Go2ObstacleDepthEnvCfg`."""

    policy_depth: Go2ObstacleObservationsCfg.PolicyDepthCfg = Go2ObstacleObservationsCfg.PolicyDepthCfg()
    depth_image: Go2ObstacleObservationsCfg.DepthImageCfg = Go2ObstacleObservationsCfg.DepthImageCfg()
