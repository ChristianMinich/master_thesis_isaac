# BENCHMARK_SPEC.md implementation plan

Tracks what's built vs. still needed for the inspection-ObjectNav benchmark
described in `BENCHMARK_SPEC.md`. Extends `src/navbench/` (see that package's
`__init__.py` for the package map) rather than a separate codebase — the
existing `navbench.domain`/`navbench.runtime` layers were already built
against a related, more detailed spec
(`go2_unified_inspection_dataset_and_model_pipelines.md`) and are reused here,
reparameterized where BENCHMARK_SPEC's rules are simpler (see each module's
docstring for the exact mapping).

**How to use this file**: check a box only once it's been verified live
(`<isaacsim>/python.sh`, not just imported/read), matching this repo's own
established discipline. Add a one-line note with the evidence.

---

## Done (Phase 1 slice — one scene family, one goal type, one baseline agent)

- [x] `episodes/` — `Goal`/`GoalType` (category, tag), `Episode` (+ JSON
  round-trip), `distance_bin`, time/energy budget formulas. Pure Python, no
  Isaac needed. `tests/navbench/test_goal.py`, `test_episode.py` (pytest,
  passing).
- [x] `sim/scoring.py` — `InspectionScorer`/`ScoringConfig`, ground-truth
  nav+inspection success scoring on top of the existing
  `domain.task.SuccessCriteria`/`EpisodeOutcome`, reparameterized for
  BENCHMARK_SPEC's single-viewpoint rule. Pure Python.
  `tests/navbench/test_scoring.py` (pytest, passing).
- [x] `eval/schema.py` + `eval/harness.py` — `METRIC_SCHEMA` limited to the
  Must-priority metrics (DV1-DV4, DV9, DV11) + `run_eval` aggregation, same
  frozen-dict pattern as `src/go2_paradigms/eval/schema.py`.
  `tests/navbench/test_eval.py` (pytest, passing).
- [x] `agents/scripted_expert.py` — ground-truth-assisted scripted baseline
  (not a research approach — the minimum baseline
  `go2_unified_inspection_dataset_and_model_pipelines.md` §16 itself calls
  for). `tests/navbench/test_scripted_expert.py` (pytest, passing).
- [x] `scenes/objects.py` + `scenes/plant_room.py` — F1 plant-room layout
  generator (3 Must-priority target categories, 2 instances each so every
  category has a same-class distractor), primitive USD geometry with
  collision (same "procedural over downloaded" convention as
  `rl/isaac_lab/terrain_scene_cfg.py`).
- [x] `sim/locomotion.py` — `FrozenGo2Locomotion`, reimplementing the
  already-proven `isaac_unitree_starter/robots/go2/go2_controller.py` pattern
  (NVIDIA's pretrained `Go2FlatTerrainPolicy`, zero training needed) inside
  `navbench` directly.
- [x] `sim/inspection_env.py` — `generate_episode`/`run_episode`: the live
  Isaac Sim loop tying scene + locomotion + scoring together at the 5 Hz
  decision rate, using the `SimulationManager.register_callback` +
  `simulation_app.update()` pattern (`on_physics_step` alone does not step
  PhysX — found live, fixed).
- [x] **Live end-to-end verification**:
  `PYTHONPATH=src <isaacsim>/python.sh tests/navbench/manual_smoke/run_f1_smoke.py`
  — builds a real F1 layout, spawns the frozen Go2 policy, runs the scripted
  baseline through 3 category-goal episodes, aggregates metrics, validates
  against `METRIC_SCHEMA`. Fixed several real bugs only found by running it:
  - `navbench/__init__.py` imported a `navbench.core.plugin` module that was
    never built (pre-existing, unrelated to this session's code but blocked
    every import of the package) — removed the dead import.
  - `_add_cylinder_collider` didn't `ClearXformOpOrder()` before adding a
    translate op — crashed on the *second* episode's scene rebuild (same prim
    path, USD rejects a duplicate `xformOp:translate`).
  - Reusing one Go2 prim path across episodes carries over PhysX joint
    state (e.g. a collapsed pose) even after repositioning the Xform —
    `run_episode` now takes a `go2_prim_path` that MUST be unique per episode
    in one process.
  - `FALL_HEIGHT_M` was miscalibrated (0.15 m sat inside the policy's normal
    trotting-gait height range, ~0.12-0.13 m) and produced false-positive
    "instability" terminations during ordinary walking — recalibrated to
    0.08 m against `isaac_unitree_starter/main.py --test`'s known-good trace.
  - `ScriptedExpertAgent`'s forward-speed taper killed almost all forward
    motion the moment there was *any* bearing error, leaving it to spend most
    of a long episode slowly turning in place — changed to full speed within
    90° of facing the target, tapering only beyond that. This fixed "stuck in
    place" but exposed a second, still-open problem (see limitations below):
    the robot now covers real ground (observed path lengths of 4-13 m per
    episode) but its heading control overshoots and the trajectory curves
    into a loop instead of converging straight onto the target, so none of
    three live smoke-test episodes reached `SUCCESS` (one `TIMEOUT`, two
    `POLICY_TERMINATE` — the agent requested STOP believing it was in band,
    which the scorer's independent geometry check disagreed with). The
    pipeline itself ran clean: real scene, real frozen-policy locomotion,
    real scoring, a schema-valid metrics dict (`fall_rate_per_1000: 0.0`,
    confirming the earlier false-fall bug is actually fixed, not just
    masked).

## Sensor-grounded perception (4 Nov 2026 — replaces ground-truth target lookup)

Every approach up to this point read the target's ground-truth pose directly
(`agent.act(base_pose, target_pose)`). Per explicit direction, this is no
longer allowed: an agent must act "solely on the input data the Go2 could
perceive... from its sensors." Fixed:

- `scenes/objects.py` now applies real semantic labels (`isaacsim.core.
  experimental.utils.semantics.add_labels`, class + instance taxonomies) to
  every target prim — without this, Replicator's camera annotators cannot
  recognize them at all (confirmed live: zero detections before this).
- `sim/perception.py` (new) — `SensorPerception` (self pose + target
  visible/bearing/distance, only populated when actually visible, +
  `nearest_obstacle_m` from LiDAR) and `CameraTargetDetector`, which reuses
  `isaac_unitree_starter`'s already-built camera/LiDAR construction code
  (`SensorManager._build_camera`/`_build_lidar`, not reimplemented) plus
  Replicator's `bounding_box_2d_tight` annotator to decide whether the target
  is actually in the camera's rendered frame right now — respecting real
  field of view and occlusion, which ground-truth lookup never did. Schema
  verified live against the installed build, not guessed from docs (see the
  module's own docstring). The robot's own pose is still read from
  simulation ground truth, explicitly treated as proprioception/state
  estimation (a disclosed simplification — real odometry drift modeling is
  still future work), not as map-level omniscience about the target.
- `agent.act()`'s contract changed repo-wide:
  `act(perception: SensorPerception) -> HighLevelAction`, not
  `act(base_pose, target_pose)`. `agents/scripted_expert.py` is the
  reference implementation of the new contract, including the one new
  behavior partial observability requires: turn in place to scan when the
  target isn't visible (crude, not real frontier exploration).
- `sim/inspection_env.py::run_episode` builds one `CameraTargetDetector` per
  episode and feeds its output to the agent every decision tick; scoring
  (`sim/scoring.py`) is untouched and still uses ground truth, per
  BENCHMARK_SPEC's own rule that the evaluator may, the policy may not.

**Two real bugs found live** while wiring this in (not in the design, in the
Isaac Sim integration):
1. Building a *full* `SensorManager` (camera + LiDAR + IMU + 4 foot-contact
   sensors) fresh every episode destabilized the physics tensor view by the
   3rd episode — fixed by building only the camera + LiDAR this detector
   actually reads (`SensorManager`'s own `@staticmethod` builders, called
   directly), not the sensors it never uses.
2. Even after that, episode 2 still crashed
   (`TypeError: object of type 'NoneType' has no len()` inside the *next*
   episode's `Go2FlatTerrainPolicy.initialize()`) — caused by discarding the
   `RtxCamera`/`Lidar` prim-wrapper reference returned alongside the sensor
   reader (`_, self._camera_sensor = ...`) instead of keeping both alive as
   attributes, the way `SensorManager.__init__` itself does
   (`self.camera, self.camera_sensor = ...`). The prim wrapper being garbage
   collected while the sensor reader still needed it corrupted Isaac Sim
   state in a way that didn't surface until the following episode's Go2
   spawn — a nasty one to trace back, caught only by actually running 3+
   episodes in a row, not 1.

Live-verified after both fixes: `run_f1_smoke.py`'s scripted baseline
completes 3 episodes with no crash (`SMOKE TEST PASSED`). Result is 0/3 —
expected, not a regression: the task is now genuinely partially observable
(it wasn't before), and the scripted baseline's "turn in place" search is a
placeholder, not real exploration. `pytest tests/navbench/` stays green (39
tests) — `SensorPerception` is pure-Python/import-safe without Isaac Sim
running; only `CameraTargetDetector`'s `__init__` needs a live session,
deferred-imported for exactly that reason.

**Update**: all three (`agents/rl_policy.py`, `agents/world_model.py`,
`agents/vla_policy.py`) have since been migrated to the new
`act(perception: SensorPerception)` contract by three parallel agents, each
with a matching FOV-respecting visibility model in their own proxy env.
Committed, merged into this checkout. See each approach's own
`PLAN_BENCHMARK_{RL,WM,VLA}.md` for its migration details. **Live
success-rate numbers for all three are PENDING** — see the next section for
why a confirmed number isn't available yet.

### Confirmed, unresolved bug: multi-episode runs crash around episode 2

Found independently by two different agents and the coordinator, on three
different pieces of code, running solo with zero GPU contention (ruling out
the original "maybe it's just contention" theory): a 10-episode live run
with `CameraTargetDetector` attached reliably fails around episode index 2
with `TypeError: object of type 'NoneType' has no len()` inside the *next*
episode's `Go2FlatTerrainPolicy.initialize()` -- and because the physics
callback that raises it is caught and logged by Isaac Sim's own event
dispatcher rather than propagated, the process never stops on its own: it
retries the same failing initialization on every subsequent physics tick
forever, burning CPU/wall-clock (one run logged 578,000+ repeated traceback
lines, ~50 minutes, before being killed by hand).

Root cause, read from `SimulationManager`'s own source (not guessed):
`initialize_physics()` -- which `timeline.play()` calls automatically -- is
a no-op once `cls._warmup_needed` is False, which it becomes after the
*first* successful initialization in a process. Every episode after the
first therefore reuses the simulation view built for whichever prims existed
back then, not including each new episode's fresh Go2/camera/LiDAR prims.

**One fix was tried and reverted**: calling `SimulationManager.
invalidate_physics()` before each episode's `.play()` forces a real rebuild
(confirmed: the loud `TypeError` crash stopped occurring). But it traded
that failure for a different, worse one -- episode 1's robot position froze
completely around tick 290 (`base_xyz` printed the identical value for 200+
consecutive ticks) and never moved again, silently, for the full 4000-tick
safety cap (~24 minutes of real time for one dead episode) before this
module's own `RuntimeError` caught it. Reverted rather than merged, since a
silent freeze that only timeout-catches is not an improvement over a loud
crash that at least names the problem immediately.

**Practical, already-proven workaround, not yet made automatic**: every
successful live verification this session that stayed within 2-3 episodes
per process completed cleanly with no crash of either kind (the scripted
baseline's `run_f1_smoke.py`, every approach's first live-verification
round). The actual, reliable limit has not been pinned down precisely
(2 is proven safe, 3 was not reliably tested in isolation from contention,
10 reliably fails) -- treat "a handful of episodes per process" as the
current safe operating envelope, and batch any real evaluation run as
multiple short-lived process invocations (fresh `SimulationApp` per batch)
rather than one long-lived one, until this is fixed properly. A deeper fix
needs to either rebuild the simulation view's prim-tracking incrementally
(extend it, don't just invalidate-and-rebuild-from-scratch) or establish
exactly why a full rebuild silently stops advancing physics for the
newly-rebuilt articulation -- neither attempted here under this session's
time constraints.

## Known limitations of this slice (disclosed, not yet fixed)

- **`ScriptedExpertAgent`'s heading control is unstable** — reducing
  `yaw_gain` from 2.5 to 1.2 only partially damped it; the live trace still
  shows the robot curving into a wide loop around the room rather than
  converging on the target and holding still long enough for
  `required_hold_frames`. This is the main reason `DV1` reads `0.0` in the
  smoke test — not a harness bug, a baseline-controller tuning gap. Next
  concrete step: either a proper pursuit controller (e.g. decouple "turn
  to face" and "walk" into two phases instead of commanding both every tick)
  or just accept a cruder baseline and spend the tuning effort on a real
  approach instead, since the scripted expert's only job was to prove the
  loop runs — which it now does.

- Only F1 (plant room). No pipe racks/narrow aisles/second hall within F1
  either — a single open rectangular room.
- Only the category goal type is wired into `generate_episode` (tag goal
  sampling exists in `episodes/goal.py` and is scored correctly by
  `InspectionScorer`, but nothing generates a tag episode yet).
- No perturbations (P0 nominal only).
- Shortest-path distance is approximated as straight-line spawn-to-target
  distance (`sim/inspection_env.py::generate_episode`) — valid only because
  F1 v1 has no obstacles between spawn and any target; needs a real
  navmesh/graph search once a scene has obstacles.
- Energy budget uses a placeholder per-metre cost
  (`episodes/budgets.py::DEFAULT_ENERGY_PER_METRE_J`), not a measured value.
- Collision detection is not wired up (no contact sensor on the Go2 in this
  scene) — every episode runs with `collided=False`. DV9 will read 0 until
  this exists.
- "Target in camera view" / pixel-height fill is approximated geometrically
  (bearing within the camera's half-FOV) — no raycast occlusion test or
  rendered-pixel check (DV5 is out of scope for this slice anyway).
- Multi-episode robot reset reuses a *new* prim path per episode rather than
  a real reset — fine for a handful of sequential smoke-test episodes, not a
  real throughput story for hundreds/thousands of episodes. A real pipeline
  needs either stage teardown between episodes or a proper tensor-API reset.
- The "frozen locomotion base" is NVIDIA's shipped flat-terrain policy, not a
  rough-terrain policy trained specifically for this benchmark — a deliberate
  substitution (documented in the approved plan) to avoid a training pass
  this session had no budget for; fine for F1's flat floor, will need
  revisiting for F2/F4 (uneven/multi-level terrain).
- `ScriptedExpertAgent`'s gains are hand-tuned from a handful of live runs,
  not calibrated against any target success rate.

## Remaining work (not started)

### Scene families
- [ ] F2 Utility tunnel (Must) — long narrow corridor, repeated sections,
  side niches, low light. `rl/isaac_lab/terrain_scene_cfg.py`'s corridor
  pattern is a closer starting point than F1's open room.
- [ ] F3 Factory floor (Must) — open hall + side rooms, doors, moving
  people/forklifts. Isaac Sim's bundled warehouse USD assets
  (`assets/ASSET_MANIFEST.md`) are a candidate base.
- [ ] F4 Multi-level module (Could) — stairs within the Go2 step limit,
  grated floors. Explicitly optional per BENCHMARK_SPEC and the plan's open
  decisions.
- [ ] Richer F1 layouts: pipe racks, narrow aisles, a second hall, more than
  2 instances per category, the other Must-priority categories (valve, pump
  or motor, level gauge) and the Should/Could ones (cable joint, door).

### Goal types
- [ ] Tag goals wired into `generate_episode` (scoring already supports it).
- [ ] Image goals (Should) — needs a rendered reference image per instance.
- [ ] Language goals (Could) — needs an NLP parser/grounding step; note
  `go2_unified_inspection_dataset_and_model_pipelines.md`'s
  `domain.semantics.parse_instruction`/`INSTRUCTION_TEMPLATES` already cover
  a close cousin of this (symbolic instruction parsing) and are a reasonable
  starting point.

### Perturbations (all 9, at P1 and P2)
- [ ] Objects moved, blocked path, added clutter, closed doors, low light,
  haze/steam, moving people/vehicles, floor (grated/wet/steps), localisation
  (odometry drift / LiDAR dropout).

### Metrics
- [ ] DV5 (view quality), DV6 (time to inspect), DV7 (energy per inspection),
  DV8 (round completion), DV10 (human-safety violations), DV12 (interventions
  by severity), DV13 (mean time between interventions), DV14 (generalisation
  gap), DV15 (robustness ratio), DV16 (memory gain), DV17 (inference
  latency), DV18 (compute cost), DV19 (site-setup effort), DV20
  (interpretability). Most need perturbations, rounds, or a real approach
  comparison that don't exist yet.

### The actual comparison (BENCHMARK_SPEC IV1 — the thesis's main result)
- [x] First three real approaches built against the live harness, each by an
  independent agent working in its own git worktree, each verified live
  against real F1 episodes in Isaac Sim (not just imported). First-round
  results were on a noisy 3-episode sample; all three were then given a
  second round (same worktrees) to add a velocity-tracking lag model to
  their training proxy (none of them modeled the real frozen Go2 policy's
  tracking lag, yaw slower than linear — the shared root cause each doc
  flagged independently) and TensorBoard logging, then re-verified on 10
  episodes each (still well short of a real sample, see below, but a lot
  less noisy than 3):

  | Approach | Design | inspection_success_rate (3 ep → 10 ep, lag fix → 10 ep, +room fix) | spl | TensorBoard | Doc |
  |---|---|---|---|---|---|
  | RL | Hand-written clipped-surrogate PPO + GAE, trained on a pure-Python kinematic proxy env (64 parallel envs, 150 iterations, ~40.7k proxy episodes, 35s CPU) + per-axis velocity-tracking lag (yaw tau=0.15s, linear tau=0.35s) + room walls/same-class distractor added in round 3 | 0.667 → 0.4 → **0.3** | 0.293 | `runs/navbench_rl_policy/tb/` | `PLAN_BENCHMARK_RL.md` |
  | World Model | Learned dynamics MLP (state+action → next state) + CEM planner (256 samples × 5-tick horizon × 3 iterations, warm-started mean, replanned every tick) over a kinematic proxy + the same velocity-tracking lag | 0.333 → 0.2 | 0.2 | `runs/navbench_world_model/tb/` | `PLAN_BENCHMARK_WM.md` |
  | VLA | Instruction-conditioned MLP (bag-of-words text embedding + egocentric state) trained by behavior cloning from the scripted expert in a kinematic proxy (600 episodes) + the same velocity-tracking lag | 0.0 → 0.0 | 0.0 | `runs/navbench_vla_policy/tb/` | `PLAN_BENCHMARK_VLA.md` |

  All three 10-episode numbers are consistent with their 3-episode numbers
  within sampling noise (episodes 0-2 share seeds across both rounds and
  reproduce the same per-episode outcome in every case) — **the lag-model
  fix did not visibly change behavior on any approach**, which is itself a
  real, disclosed finding, not a null result swept under the rug: each
  doc's "round 2" section records that the dominant remaining gap is most
  likely the proxies' complete absence of walls/distractors/a settle-period
  transient, not the velocity-tracking lag this round targeted. VLA's own
  agent ran a standalone tau-sweep (up to physically implausible values) and
  confirmed the lag model has no effect on its outcome at all, because
  behavior cloning only ever reproduces the demonstrator's instantaneous
  geometric law, never an anticipatory one — recorded as this round's most
  concrete lesson about why "fix the proxy physics" alone can't close a
  sim-to-real gap for an imitation-learned policy. A third round then added
  room walls and a same-class distractor to RL's proxy specifically (the
  concrete next lever round 2 itself named) — this *also* didn't help
  (0.4 → 0.3, within one flipped episode of noise on a 10-episode sample).
  Two fix rounds in a row not moving the number on the current leader is
  itself the headline finding so far: **the bottleneck is most plausibly
  sample size and/or the policy's own capacity/training budget, not the
  specific proxy-realism gaps fixed so far.** Not yet applied to World
  Model/VLA's proxies — worth doing before drawing any conclusion from the
  three-way comparison.
  Sample size is 10 episodes per approach — still nowhere near BENCHMARK_
  SPEC's own 246-episode rule of thumb for a ±5-point estimate (see
  "Experimental protocol"); these numbers say "the harness can tell these
  three approaches apart, and RL is currently the strongest of the three,"
  not a claim that would survive a real statistical test yet.
- [ ] Scale each approach's live evaluation to BENCHMARK_SPEC's own episode
  counts (250 for the core comparison, 100 for the others) before treating
  any ranking as real.
- [ ] Close the proxy-vs-real-locomotion gap for real — the round-2 lag-model
  fix didn't move any of the three numbers, so the next concrete step is
  richer proxies (walls, same-class distractors, the settle-period
  transient) rather than more velocity-dynamics tuning, or training directly
  against Isaac Sim rollouts (slower, but removes the gap by construction).
- [ ] Add a 4th/5th approach (modular detector+planner, and/or hybrid) per
  SQ1/SQ3 to round out BENCHMARK_SPEC's "3-5 approaches" IV1 range.
- [ ] Inspection rounds (5 goals, no reset) and long runs — needs multi-
  episode robot reset to actually work first (see limitations above).
- [ ] The full E0-E6 experiment protocol, acceptance-threshold scoring
  (M1-M4/S1-S6/C1-C2), and the statistics (bootstrap CIs, McNemar's test).

## Open decisions (carried over from BENCHMARK_SPEC.md, still unresolved)

- [ ] Which three to five approaches enter IV1.
- [ ] Whether to include F4.
- [ ] Whether to add a depth camera to the Go2 ("extended" sensor config) —
  `domain.calibration.SensorRig.go2_default()` would need a depth camera
  added.
- [ ] Whether to run the real-robot check E6.
