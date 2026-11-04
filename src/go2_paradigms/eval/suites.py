"""Eval suite definitions (SPEC.md §8.2).

Only `in_distribution` and `held_out_geometry` are implemented this pass (PLAN.md
Phase 1.4) -- the robustness sweeps (friction/payload/latency/dropout) and
`perception_realism` are deferred, but `realism.py` (the A0-real wrapper) already
exists and works (live-tested), so wiring `perception_realism` in later is a config
change here, not new engineering.

All suites use fixed terrain seeds, fixed command sequences, deterministic (mean)
actions, `enable_corruption=False` except where a suite explicitly randomises (§8.2) --
enforced here by always building from `Go2ObstacleEnvCfg_PLAY`, never the training cfg.
"""

from __future__ import annotations

from dataclasses import dataclass

from go2_paradigms.env.go2_obstacle_env_cfg import Go2ObstacleEnvCfg_PLAY


@dataclass(frozen=True)
class EvalSuiteCfg:
    name: str
    seed: int
    max_init_terrain_level: int | None
    num_steps: int
    description: str


# Fixed seed distinct from both training's seed=42 and TRAIN_TERRAINS/EVAL_TERRAINS_HELDOUT's
# own generator seeds (env/terrain.py) -- an eval suite must not accidentally reuse a seed
# that lets training-time randomness leak into a result meant to be reproducible on its own.
IN_DISTRIBUTION = EvalSuiteCfg(
    name="in_distribution",
    seed=900001,
    max_init_terrain_level=0,  # matched to what a short training run actually converges
    # to (PLAN.md Phase 0's own finding) -- see evaluate_a0.py's module docstring for why
    # leaving this unset silently re-tests on a difficulty distribution the agent never
    # specialized on.
    num_steps=1000,  # 20s at 50Hz -- one full episode length
    description="Training terrain distribution, held-out seed -- the baseline number "
    "every other suite is compared against.",
)

HELD_OUT_GEOMETRY = EvalSuiteCfg(
    name="held_out_geometry",
    seed=900002,
    max_init_terrain_level=0,
    num_steps=1000,
    description="EVAL_TERRAINS_HELDOUT (env/terrain.py) -- different generator seed AND "
    "a stepping-stones sub-terrain never seen in training (§5.2).",
)

ALL_SUITES: dict[str, EvalSuiteCfg] = {
    IN_DISTRIBUTION.name: IN_DISTRIBUTION,
    HELD_OUT_GEOMETRY.name: HELD_OUT_GEOMETRY,
}


def build_env_cfg(suite: EvalSuiteCfg):
    """Build the (unconstructed) env cfg for a suite. `held_out_geometry` swaps in
    EVAL_TERRAINS_HELDOUT; every other suite uses the standard TRAIN_TERRAINS generator
    (§5.2 -- held-out geometry is specifically about the terrain generator seed/type,
    not a different scene)."""
    cfg = Go2ObstacleEnvCfg_PLAY()
    cfg.seed = suite.seed
    if suite.max_init_terrain_level is not None:
        cfg.scene.terrain.max_init_terrain_level = suite.max_init_terrain_level

    if suite.name == HELD_OUT_GEOMETRY.name:
        from go2_paradigms.env.terrain import EVAL_TERRAINS_HELDOUT, build_terrain_importer_cfg

        cfg.scene.terrain = build_terrain_importer_cfg(EVAL_TERRAINS_HELDOUT)
        if suite.max_init_terrain_level is not None:
            cfg.scene.terrain.max_init_terrain_level = suite.max_init_terrain_level

    return cfg
