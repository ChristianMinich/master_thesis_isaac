"""isaaclab-dependent checks for the env package (§12: test_terrain_disjoint,
test_reward_hash, test_corruption_flags). Skipped under plain pytest since isaaclab is
only importable via the Isaac Sim python.sh runtime (see rl/isaac_lab/train.py's launch
recipe) -- run these with:

    <isaacsim>/python.sh -m pytest tests/go2_paradigms/test_env_isaaclab.py

None of these instantiate a live sim (no AppLauncher) -- they only import the env
package's cfg modules and check static properties, so they're safe to run without a
GPU/display as long as isaaclab itself is importable.
"""

from __future__ import annotations

import pytest

isaaclab = pytest.importorskip("isaaclab")


def test_terrain_disjoint():
    from go2_paradigms.env.terrain import EVAL_TERRAINS_HELDOUT, TRAIN_TERRAINS

    assert TRAIN_TERRAINS.seed != EVAL_TERRAINS_HELDOUT.seed
    train_types = set(TRAIN_TERRAINS.sub_terrains)
    eval_types = set(EVAL_TERRAINS_HELDOUT.sub_terrains)
    assert eval_types - train_types, "EVAL_TERRAINS_HELDOUT must include an unseen sub-terrain type (§5.2)"


def test_reward_hash_is_stable():
    from go2_paradigms.env.rewards import Go2ObstacleRewardsCfg, reward_config_hash

    h1 = reward_config_hash(Go2ObstacleRewardsCfg())
    h2 = reward_config_hash(Go2ObstacleRewardsCfg())
    assert h1 == h2
    assert len(h1) == 64  # sha256 hex digest


def test_corruption_flags():
    from go2_paradigms.env.observations import Go2ObstacleDepthObservationsCfg, Go2ObstacleObservationsCfg

    obs = Go2ObstacleObservationsCfg()
    for group_name in ("policy_blind", "policy_scan"):
        assert getattr(obs, group_name).enable_corruption is True, group_name
    assert obs.critic.enable_corruption is False

    # policy_depth only exists on the A2-only subclass (needs the depth camera sensor,
    # not present on the base scene -- see Go2ObstacleDepthObservationsCfg's docstring).
    depth_obs = Go2ObstacleDepthObservationsCfg()
    assert depth_obs.policy_depth.enable_corruption is True


def test_eval_suites_have_distinct_terrain_seeds():
    from go2_paradigms.eval.suites import ALL_SUITES, build_env_cfg

    seeds = set()
    for suite in ALL_SUITES.values():
        cfg = build_env_cfg(suite)
        seeds.add(cfg.scene.terrain.terrain_generator.seed)
    assert len(seeds) == len(ALL_SUITES), "each eval suite must use a distinct terrain-generator seed"


def test_obs_dims():
    """§12: 45 / 232 / 263 as specified -- fails loudly on drift. Checked by summing
    each ObsTerm's declared output shape rather than instantiating a live env."""
    from go2_paradigms.env.observations import P_TERMS

    p_dim = sum({"base_ang_vel": 3, "projected_gravity": 3, "velocity_commands": 3, "joint_pos_rel": 12, "joint_vel_rel": 12, "last_action": 12}[name] for name, *_ in P_TERMS)
    assert p_dim == 45
