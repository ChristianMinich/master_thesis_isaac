"""Terrain level promotion/demotion (SPEC.md §5.7).

Isaac Lab's stock `mdp.terrain_levels_vel` already implements exactly the parkour
promote/demote-by-distance-vs-command convention §5.7 asks for (promote past half the
tile length, demote below `v_cmd . T`) and logs `Metrics/terrain_levels` for free, so
this module is a thin, documented pointer to it rather than a reimplementation --
SPEC.md §1 rules out anything that duplicates a stock Isaac Lab mechanism.
"""

from __future__ import annotations

# locomotion-task-specific, not in the generic isaaclab.envs.mdp (confirmed against
# the pinned isaaclab install -- see env/rewards.py's identical note for feet_air_time).
from isaaclab_tasks.manager_based.locomotion.velocity.mdp import terrain_levels_vel

from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils.configclass import configclass


@configclass
class Go2ObstacleCurriculumCfg:
    # No command_name param in the pinned isaaclab: terrain_levels_vel hardcodes
    # env.command_manager.get_command("base_velocity") internally -- confirmed by
    # reading the real source; that name MUST match CommandsCfg.base_velocity
    # (env/go2_obstacle_env_cfg.py), which it does.
    terrain_levels = CurrTerm(func=terrain_levels_vel, params={"asset_cfg": SceneEntityCfg("robot")})
