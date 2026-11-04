# Terrain-course task: mandatory sequential indoor locomotion course

`terrain_course_env_cfg.TerrainCourseEnvCfg` — a single, strictly one-directional corridor
that forces the Go2 across ten ground surfaces/obstacles in a fixed order before reaching a
goal wall. See `terrain_geometry.py`'s module docstring for the exact layout/numbers; this
file covers the asset research (task requirement) and the reasoning behind the
procedural-over-downloaded choice for collision geometry.

## Course layout (spawn -> goal, ~18.6 m)

| # | Segment | Kind | Key dimension | Checkpoint |
|---|---------|------|----------------|------------|
| 0 | Spawn zone | flat | — | start |
| 1 | Wood floor | flat, friction 0.6 | 1.2 m | `checkpoint_wood` |
| 2 | Thick carpet | flat, friction 1.0 | 1.2 m | `checkpoint_carpet` |
| 3 | Tile floor | flat, friction 0.35 (slippery) | 1.2 m | `checkpoint_tile` |
| 4 | Rubber mat | flat, friction 1.15 | 1.2 m | `checkpoint_rubber` |
| 5 | Raised threshold | step-over bump | 4 cm high | `checkpoint_threshold` |
| 6 | Low beam | step-over bar | 12 cm high | `checkpoint_beam` |
| 7 | Uneven bed | procedural box grid | ±2 cm | `checkpoint_uneven` |
| 8 | Rough ground | procedural box grid | ±5 cm | `checkpoint_rough` |
| 9 | Step + low platform | vertical riser | 12 cm | `checkpoint_step_platform` |
| 10 | Ramp up / high platform / ramp down | climb | +25 cm, ~14° | `checkpoint_ramp_climb` |
| 11 | Metal surface | flat, friction 0.5 | 1.2 m | `checkpoint_metal` |
| 12 | Goal zone / stand-off pose | flat | — | `success` (termination) |

Every segment spans the corridor's full usable width (`terrain_geometry.SEGMENT_WIDTH`,
~4.0 m) and the floor is one contiguous strip of flush colliders — there is no narrower
alternate path anywhere, so nothing can be walked around, only across (task requirement
#3). Difficulty rises monotonically in obstacle height/amplitude (4 cm -> 12 cm -> ±2 cm ->
±5 cm -> 12 cm step -> 25 cm climb), matching the requested progressive-difficulty
structure (#4). Checked against Unitree's published Go2 specs (max step height ~16 cm, max
slope ~40°) — every geometry challenge here stays comfortably inside that envelope, so the
course is hard but not physically unrealistic for this robot.

## Asset table

| Asset / Surface | Source | URL | Format | License | Intended use |
|---|---|---|---|---|---|
| Go2 articulation | Existing project asset (`isaaclab_assets` Go2, already used by `door_nav`/`obstacle_course`) | Isaac Lab Nucleus: `Robots/Unitree/Go2/go2.usd` | USD | NVIDIA Isaac Lab asset license (research/eval use) | Robot body, reused as-is via `robot_cfg.build_go2_articulation_cfg` |
| All floor pads, threshold, beam, ramps, uneven/rough beds, walls | Procedurally generated in this repo (`terrain_scene_cfg.py`) | n/a — authored here | USD primitive `Cuboid` prims via `isaaclab.sim.CuboidCfg` | Project code, no external license | Collision-critical geometry — see "why procedural" below |
| Per-surface friction | Procedurally generated in this repo | n/a | `isaaclab.sim.RigidBodyMaterialCfg` (PhysX rigid-body material) | Project code | Realistic per-surface grip (wood/tile/rubber/carpet/metal/ramp) |
| Per-surface color tagging | Procedurally generated in this repo | n/a | `UsdGeom.Cube.CreateDisplayColorAttr` (direct USD primvar, via `terrain_events.py`) | Project code | Makes each stage visually distinguishable (and available to any future RGB-camera variant of this task) |
| NVIDIA vMaterials 2 (MDL) | NVIDIA Omniverse — bundled PBR material library (Wood, Carpet, Ceramic/Tile, Metal, Rubber/Plastic categories) | `docs.omniverse.nvidia.com/materials-and-rendering` | MDL | NVIDIA Omniverse license (bundled with Omniverse/Isaac Sim, research/eval use) | **Not used for physics** — candidate for a future visual-fidelity pass: bind real PBR wood/tile/carpet/metal materials to the existing pads instead of flat display colors |
| NVIDIA PhysicalAI-SimReady-Materials | NVIDIA Omniverse (open source) | `github.com/NVIDIA-Omniverse/PhysicalAI-SimReady-Materials` | USD/MaterialX (OpenPBR 1.1), 1705 materials distilled from vMaterials, incl. Carpet/Ceramic/Concrete/Glass categories | Open source (see repo `LICENSE.md`) | Same candidate use as above — an openly licensed, downloadable alternative to the bundled vMaterials if this project ever runs outside a full Omniverse/Isaac Sim install |

## Why procedural geometry, not downloaded assets, for the course itself

Per the task's own guidance ("prefer clean procedural/USD geometry for collision-critical
objects when this provides more reliable physics"): every ramp, step, threshold, beam, and
uneven/rough terrain cell here is a primitive `CuboidCfg` box, not an imported mesh. This
matches the pattern already established by this project's other two tasks
(`door_nav`'s room, `obstacle_course`'s corridor) — primitive colliders spawn with exact,
correct collision from the start, need no post-spawn collision-fixup event (contrast
`props.py`'s furniture, which does, since referenced USD props ship visual-only), and their
dimensions are exact numbers this file can reason about (no gaps, no floating geometry, no
interpenetration — verified directly, see "Testing" below). A downloaded ramp/step asset
would look nicer but reintroduce exactly the collision-reliability problem procedural
geometry avoids, for a purely cosmetic gain.

Visual materials are the one place external, downloaded assets would add real value (the
vMaterials/PhysicalAI-SimReady-Materials libraries above) — swapping the flat
`CreateDisplayColorAttr` colors for bound PBR materials is a natural follow-up once/if this
task grows an RGB-camera variant (mirroring `obstacle_course`'s camera+LiDAR-only actor).
Not done now because (a) it isn't needed for training — friction, not appearance, is what
the physics/reward depend on — and (b) this Kit build's `visual_material=PreviewSurfaceCfg`
spawn path is broken (see `visuals.py`'s docstring), so binding a real downloaded material
would need the same direct-USD-reference technique already used for color tagging, which is
its own follow-up task, not a quick add.

## Testing performed

Ran the full pipeline end-to-end with the project's standard launch recipe
(`isaacsim/python.sh rl/isaac_lab/train.py --task terrain_course ...`):

- `--num_envs 4 --max_iterations 2`: scene builds (2.2 s), all 4 cloned environments spawn
  every segment (walls/pads/threshold/beam/uneven+rough grids/ramps/platforms/goal wall)
  with no errors; all 11 per-checkpoint reward terms plus the rest of `TerrainRewardsCfg`
  appear correctly in the reward manager's term table and in per-iteration logs.
- `--num_envs 64 --max_iterations 60`: stable for 60 iterations, no NaNs, no physics
  errors/exceptions, no exploding contacts from the procedural uneven/rough box grids.
  (Fall rate rises as PPO's exploration noise increases early on — expected, exact same
  pattern documented for `obstacle_course`'s from-scratch training; convergence was not
  attempted here, matching that this is a smoke test, not a full training run.)
- `evaluate.py --task terrain_course --checkpoint <60-iteration checkpoint>`: loads the
  checkpoint, runs deterministic rollouts, exports `policy.pt`/`policy.onnx`, and reports
  the standard metrics dict (success/collision/fall/timeout rate, path length, final pose
  error) — the same diagnostic report `door_nav`/`obstacle_course` already produce, so
  "how far did it get / which terrain caused failure" is answerable by cross-referencing
  `Episode_Reward/checkpoint_<name>` curves during training with this per-episode summary.

Not run: a real multi-thousand-iteration training pass (this task is at least as hard as
`obstacle_course`'s from-scratch locomotion problem, which needed thousands of iterations
and several reward-shaping rounds to stop collapsing to "stand still" — see
`isaac_lab_rl_pipeline.md` project memory). `TerrainCoursePPORunnerCfg.max_iterations`
defaults to 2000 as a starting budget; expect this needs the same kind of iteration on
reward weights the other task went through, not a one-shot success.

## Randomization knobs (curriculum across training runs, not live per-episode)

Every obstacle height/amplitude and every surface's friction is overridable via an
environment variable read once at import time (same mechanism `obstacle_geometry.py`'s
`BARRIER_HEIGHT`/`RAMP_RISE` already use): `TERRAIN_THRESHOLD_HEIGHT`, `TERRAIN_BEAM_HEIGHT`,
`TERRAIN_UNEVEN_AMPLITUDE`, `TERRAIN_ROUGH_AMPLITUDE`, `TERRAIN_STEP_HEIGHT`,
`TERRAIN_RAMP_RISE`, `TERRAIN_FRICTION_<SURFACE>`. None of these touch segment width or
order, so no override can open a bypass — the requirement that randomization must never
let the robot skip a challenge holds for every value in this space, not just the defaults.
