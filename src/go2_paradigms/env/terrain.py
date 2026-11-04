"""Obstacle terrain generator cfgs (SPEC.md §5.2).

Built entirely from Isaac Lab's own `TerrainGeneratorCfg` + stock sub-terrain classes
(isaaclab.terrains.terrain_generator_cfg) -- per SPEC.md §1's "do not build a terrain
mesh generator" rule, nothing here hand-authors geometry the way
rl/isaac_lab/terrain_scene_cfg.py's corridor does. Six sub-terrain types map onto
Isaac Lab's height-field/mesh terrain classes:

    hurdles            -> MeshRepeatedBoxesTerrainCfg (box_height_range)
    discrete_obstacles -> HfDiscreteObstaclesTerrainCfg
    gaps               -> MeshGapTerrainCfg (gap_width_range)
    stairs_up          -> HfPyramidStairsTerrainCfg
    stairs_down        -> HfInvertedPyramidStairsTerrainCfg
    rough              -> HfRandomUniformTerrainCfg

Every `*_range` field is interpolated by Isaac Lab's terrain generator across
`num_rows` difficulty levels (row 0 -> level-0 value, row `num_rows-1` -> level-9
value) -- that's the built-in curriculum mechanism `curriculum=True` switches on, not
anything reimplemented here.

Go2 is small (~0.30 m hip height) so every range below is the Go2-scaled value, not
the ANYmal default (see module docstring precedent this follows: the shipped Go2
rough-terrain config already shrinks `grid_height_range`/`random_rough` the same way).
"""

from __future__ import annotations

import isaaclab.terrains as terrain_gen
from isaaclab.terrains import TerrainGeneratorCfg, TerrainImporterCfg

_TILE_SIZE = (8.0, 8.0)
_NUM_ROWS = 10  # difficulty levels, 0 (easiest) -> 9 (hardest)
_NUM_COLS = 20  # terrain-type repeats per row

# -- shared sub-terrain proportions: every type gets an equal slice of each row --
_BASE_SUB_TERRAINS = {
    "hurdles": terrain_gen.MeshRepeatedBoxesTerrainCfg(
        proportion=0.2,
        # object_type="box" MUST be this literal short string: the class's own
        # `{DIR}.utils:make_box`-style default gets pre-resolved to a fully-qualified
        # path at construction time, but `repeated_objects_terrain()` does
        # `globals().get(f"make_{cfg.object_type}")` expecting the short name -- so the
        # class default is actually unusable as-is; only an explicit short literal
        # works. Found by generating a live mesh against the installed isaaclab, not by
        # reading the source alone.
        object_type="box",
        # num_objects/height live on ObjectCfg, not on the outer cfg -- and (bonus over
        # the original spec table) are themselves curriculum-interpolated start->end
        # just like height, so obstacle *count* also ramps with difficulty.
        object_params_start=terrain_gen.MeshRepeatedBoxesTerrainCfg.ObjectCfg(
            num_objects=4, height=0.05, size=(1.0, 0.4)
        ),
        object_params_end=terrain_gen.MeshRepeatedBoxesTerrainCfg.ObjectCfg(
            num_objects=8, height=0.20, size=(1.0, 0.4)
        ),
        platform_width=1.0,
    ),
    "discrete_obstacles": terrain_gen.HfDiscreteObstaclesTerrainCfg(
        proportion=0.2,
        obstacle_height_mode="fixed",
        obstacle_height_range=(0.05, 0.22),
        obstacle_width_range=(0.2, 0.5),
        num_obstacles=14,  # midpoint of the spec's 8-20/tile; per-level count isn't a
        # range field in Isaac Lab's stock cfg, only obstacle_height/width are curriculum-scaled
        platform_width=1.0,
        border_width=0.25,
    ),
    "gaps": terrain_gen.MeshGapTerrainCfg(
        proportion=0.2,
        gap_width_range=(0.10, 0.35),
        platform_width=1.5,
    ),
    "stairs_up": terrain_gen.HfPyramidStairsTerrainCfg(
        proportion=0.2,
        step_height_range=(0.05, 0.18),
        step_width=0.3,
        platform_width=1.5,
        border_width=0.25,
    ),
    "stairs_down": terrain_gen.HfInvertedPyramidStairsTerrainCfg(
        proportion=0.15,
        step_height_range=(0.05, 0.18),
        step_width=0.3,
        platform_width=1.5,
        border_width=0.25,
    ),
    "rough": terrain_gen.HfRandomUniformTerrainCfg(
        proportion=0.05,
        noise_range=(0.01, 0.06),
        noise_step=0.01,
        border_width=0.25,
    ),
}

# EVAL_TERRAINS_HELDOUT MUST contain one type never seen in training (SPEC.md §5.2) --
# stepping stones (gap-between-footholds) is qualitatively different from every
# TRAIN_TERRAINS type (none of them force discrete per-foot placement).
_HELDOUT_ONLY_SUB_TERRAIN = {
    "stepping_stones": terrain_gen.HfSteppingStonesTerrainCfg(
        proportion=0.15,
        stone_height_max=0.05,
        stone_width_range=(0.15, 0.35),
        stone_distance_range=(0.05, 0.15),
        holes_depth=-0.3,
        platform_width=1.5,
        border_width=0.25,
    ),
}


def _renormalized(sub_terrains: dict) -> dict:
    total = sum(cfg.proportion for cfg in sub_terrains.values())
    for cfg in sub_terrains.values():
        cfg.proportion = cfg.proportion / total
    return sub_terrains


TRAIN_TERRAINS = TerrainGeneratorCfg(
    seed=20260829,
    size=_TILE_SIZE,
    border_width=20.0,
    num_rows=_NUM_ROWS,
    num_cols=_NUM_COLS,
    horizontal_scale=0.1,
    vertical_scale=0.005,
    slope_threshold=0.75,
    use_cache=False,
    curriculum=True,
    sub_terrains=_renormalized(dict(_BASE_SUB_TERRAINS)),
)

# A different seed AND an extra unseen sub-terrain type -- either alone would satisfy
# "different geometry seeds"; both together is what SPEC.md §5.2 actually asks for
# ("different geometry seeds and one obstacle type never seen in training").
EVAL_TERRAINS_HELDOUT = TerrainGeneratorCfg(
    seed=20270115,
    size=_TILE_SIZE,
    border_width=20.0,
    num_rows=_NUM_ROWS,
    num_cols=_NUM_COLS,
    horizontal_scale=0.1,
    vertical_scale=0.005,
    slope_threshold=0.75,
    use_cache=False,
    curriculum=True,
    sub_terrains=_renormalized({**_BASE_SUB_TERRAINS, **_HELDOUT_ONLY_SUB_TERRAIN}),
)


def assert_terrains_disjoint() -> None:
    """MUST hold per tests/test_terrain_disjoint (§12) -- checked at import time too
    since a seed collision here silently invalidates every held-out-geometry eval."""
    if TRAIN_TERRAINS.seed == EVAL_TERRAINS_HELDOUT.seed:
        raise ValueError("TRAIN_TERRAINS and EVAL_TERRAINS_HELDOUT must not share a generator seed")


assert_terrains_disjoint()


def build_terrain_importer_cfg(terrain_generator: TerrainGeneratorCfg, prim_path: str = "/World/ground") -> TerrainImporterCfg:
    """TerrainImporterCfg wrapping a generator cfg -- the only sanctioned way to get
    terrain into the scene (SPEC.md §1: "Use Isaac Lab's TerrainImporter")."""
    import isaaclab.sim as sim_utils

    return TerrainImporterCfg(
        prim_path=prim_path,
        terrain_type="generator",
        terrain_generator=terrain_generator,
        max_init_terrain_level=_NUM_ROWS - 1,
        collision_group=-1,
        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="multiply",
            restitution_combine_mode="multiply",
            static_friction=1.0,
            dynamic_friction=1.0,
        ),
        visual_material=None,
        debug_vis=False,
    )
