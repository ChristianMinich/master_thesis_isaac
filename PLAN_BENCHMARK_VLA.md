# VLA-style approach: imitation-learning policy (this session's addition)

Extends `src/navbench/` per `PLAN_BENCHMARK.md`'s "the point of keeping the
scripted expert separate from the real agents" -- this is the first real
IV1 approach (BENCHMARK_SPEC's "which approach" question), the VLA class: a
single learned, instruction-conditioned policy trained by behavior cloning,
not a hand-coded control law and not a model-based planner.

**Worktree note**: this worktree's checkout predated the shared
`src/navbench/{agents,episodes,eval,scenes,sim}` Phase-1 slice and the two
root spec/plan docs (its `main` was at an earlier point before that work
existed). Rather than rebuild it from scratch, the exact, already-verified
Phase-1 files were copied in unmodified from a sibling worktree building a
different IV1 approach in parallel on the same base (verified byte-identical
by `diff -rq` before use). Only `src/navbench/agents/vla_policy.py`,
`agents/train_vla_policy.py`, `agents/vla_policy_weights.pt`, and
`tests/navbench/manual_smoke/run_vla_smoke.py` are this session's own new
work; this file documents only that new work.

## What was built

- `src/navbench/agents/vla_policy.py` -- `VLAPolicyAgent` (the
  `act(base_pose, target_pose) -> HighLevelAction` interface, drop-in
  alongside `agents.scripted_expert.ScriptedExpertAgent`), `VLAPolicyNet`
  (the policy network), `encode_instruction` (the text encoder),
  `render_category_instruction` (category-goal instruction text, see
  below).
- `src/navbench/agents/train_vla_policy.py` -- demonstration collection
  (pure-Python kinematic proxy env + the scripted expert) and the BC
  training loop. Not imported by `vla_policy.py` -- kept separate so live
  inference never pulls in training-only code.
- `src/navbench/agents/vla_policy_weights.pt` -- the trained checkpoint
  `VLAPolicyAgent` loads at construction.
- `tests/navbench/manual_smoke/run_vla_smoke.py` -- live Isaac Sim smoke
  test, modeled on `run_f1_smoke.py`.

## Instruction-conditioning design

No real vision-language model is available offline in this session (see
`PLAN_BENCHMARK.md`'s own disclosed simplification) -- the text side here is
a deliberately lightweight, disclosed stand-in for a real VLA's language
grounding, not a claim of competing with one.

- **Instruction text**: BENCHMARK_SPEC category goals (the only goal type
  `generate_episode` produces) have no single target instance, so
  `domain.semantics.render_instruction` (which needs a specific
  `instance_id`) doesn't quite fit. `render_category_instruction` reuses the
  same `domain.semantics.INSTRUCTION_TEMPLATES` with the bare class name
  instead, e.g. `"Inspect Fire Extinguisher."` / `"Check Electrical
  Cabinet."` -- same five paraphrases, just without an instance number.
- **Text encoder**: bag-of-words. `_build_vocab()` tokenizes every
  instruction `INSTRUCTION_TEMPLATES` can produce over the three known F1
  categories into a small fixed vocabulary (deterministic, no external
  corpus); `encode_instruction` returns a word-count vector over it. A real
  (if small) text encoding -- it reads words, not a disguised one-hot class
  index -- and is linearly projected to a 16-dim embedding (`text_proj`)
  inside the network, trained jointly with everything else.
- **State features**: egocentric `[min(distance, 10 m)/10, sin(bearing),
  cos(bearing)]` from the live `base_pose`/`target_pose` pair -- the same
  distance/bearing geometry `ScriptedExpertAgent` itself computes, just
  normalized and sin/cos-encoded so the network never has to learn angle
  wraparound.
- **Network** (`VLAPolicyNet`): `text_proj` (vocab_size -> 16) + a 2-layer
  64-unit MLP body over `[text_embed ; state]`, then two heads: a regression
  head (4 outputs -- `cmd_vx_mps, cmd_vy_mps, cmd_yaw_rate_rps,
  inspect_trigger`, trained with MSE) and a classification head
  (`terminate_trigger` logit, trained with BCE, since that field is a STOP
  decision rather than a velocity). `VLAPolicyAgent.act()` wraps the output
  in `HighLevelAction` and clips it with the shared `ActionLimits`, same as
  `ScriptedExpertAgent`.

## Demonstration collection + training

- **Proxy kinematic env** (`train_vla_policy.py`): a point/unicycle model
  stepped at the same 5 Hz decision rate (`dt = 0.2 s`) the real harness
  uses -- `(vx, vy)` rotated into the world frame by the current yaw, yaw
  integrated by `yaw_rate`. No Isaac Sim, no PhysX, no quadruped gait --
  deliberately idealized (see limitations).
- **Expert**: `agents.scripted_expert.ScriptedExpertAgent` (the same
  already-proven baseline from `PLAN_BENCHMARK.md`), rolled out from a
  random start yaw at the origin to a randomly placed target (one of the
  three known classes, distance uniform 3-15 m i.e. BENCHMARK_SPEC's
  near/mid bins, any bearing), capped at 300 ticks (60 s).
- **Collected**: 600 episodes -> 34,653 ticks (avg 57.8 ticks/episode).
  **All 600/600 episodes terminated before the tick cap** -- i.e. in this
  idealized kinematic proxy (no locomotion lag/momentum), the scripted
  expert converges cleanly every time, unlike its documented behavior on the
  real Go2 (`PLAN_BENCHMARK.md`'s "curving into a wide loop" limitation).
  This gap matters -- see Limitations.
- **Train/val split**: episode-level 90/10 (54 held-out episodes), not
  sample-level -- ticks within one rollout are highly correlated, so a
  sample-level split would leak.
- **Training**: plain PyTorch, Adam `lr=1e-3`, batch size 256, 60 epochs,
  `MSELoss` (regression head) + `BCEWithLogitsLoss` (terminate head), summed.
  Ran in 3.8 s wall-clock on CPU (`<isaacsim>/python.sh`'s torch 2.10+cu128,
  CPU used since the proxy env is pure Python/no GPU work).
- **Actual run output** (`PYTHONPATH=src <isaacsim>/python.sh
  src/navbench/agents/train_vla_policy.py`):

  ```
  >>> [train_vla_policy] collected 34653 ticks over 600 episodes (avg 57.8 ticks/episode, 600/600 terminated before the 300-tick cap)
  >>> [train_vla_policy] training on 31275 ticks, validating on 3378
      epoch   0: train_loss=0.26915 val_loss=0.08552
      epoch  10: train_loss=0.02525 val_loss=0.02521
      epoch  20: train_loss=0.01320 val_loss=0.01491
      epoch  30: train_loss=0.00942 val_loss=0.01583
      epoch  40: train_loss=0.00629 val_loss=0.00570
      epoch  50: train_loss=0.00608 val_loss=0.00481
      epoch  59: train_loss=0.00477 val_loss=0.00445
  >>> [train_vla_policy] done in 3.8s -- final train_loss=0.00477 val_loss=0.00445 val_terminate_accuracy=0.998
  >>> [train_vla_policy] saved checkpoint to .../src/navbench/agents/vla_policy_weights.pt
  ```

## Live verification (real Isaac Sim, real frozen Go2 policy)

Command:

```
PYTHONPATH=src <isaacsim>/python.sh tests/navbench/manual_smoke/run_vla_smoke.py
```

### Before this fix (3 episodes, zero-latency proxy)

Run for real in this session (exit code 0, `SMOKE TEST PASSED` printed
after a schema-validated `run_eval` call) through 3 real F1 category-goal
episodes, with the policy trained on the original zero-latency unicycle
proxy. Independently corroborated by the orchestrating session's own
re-run of the same command, which matched these numbers exactly.

| episode | goal | shortest_path_m | reason | path_length_m | spl |
|---|---|---|---|---|---|
| F1-VLA-000000 | (goal line scrolled past the captured tail, category goal) | - | `timeout` | 6.99 | 0.000 |
| F1-VLA-000001 | electrical_cabinet | 3.41 | `policy_terminate` | 2.67 | 0.000 |
| F1-VLA-000002 | pressure_gauge | 6.14 | `policy_terminate` | 5.24 | 0.000 |

```
episode_count: 3
inspection_success_rate: 0.0
navigation_success_rate: 0.0
spl: 0.0
wrong_target_rate: 0.0
collision_rate_per_100m: 0.0
fall_rate_per_1000: 0.0
```

### After this fix (10 episodes, lagged proxy + retrained policy)

`run_vla_smoke.py`'s `NUM_EPISODES` was bumped 3 -> 10 per this round's
request (a less noisy signal), same per-episode unique `go2_prim_path`
discipline. Run for real, exit code 0, `SMOKE TEST PASSED`:

| episode | goal | shortest_path_m | reason | path_length_m | spl |
|---|---|---|---|---|---|
| F1-VLA-000000 | fire_extinguisher | 4.42 | `timeout` | 6.60 | 0.000 |
| F1-VLA-000001 | electrical_cabinet | 3.41 | `policy_terminate` | 2.67 | 0.000 |
| F1-VLA-000002 | pressure_gauge | 6.14 | `policy_terminate` | 5.20 | 0.000 |
| F1-VLA-000003 | pressure_gauge | 3.84 | `policy_terminate` | 4.70 | 0.000 |
| F1-VLA-000004 | pressure_gauge | 3.40 | `policy_terminate` | 2.69 | 0.000 |
| F1-VLA-000005 | fire_extinguisher | 3.47 | `policy_terminate` | 2.56 | 0.000 |
| F1-VLA-000006 | fire_extinguisher | 2.68 | `policy_terminate` | 3.73 | 0.000 |
| F1-VLA-000007 | pressure_gauge | 5.54 | `policy_terminate` | 4.63 | 0.000 |
| F1-VLA-000008 | pressure_gauge | 2.49 | `policy_terminate` | 3.56 | 0.000 |
| F1-VLA-000009 | pressure_gauge | 3.80 | `policy_terminate` | 4.19 | 0.000 |

```
episode_count: 10
inspection_success_rate: 0.0
navigation_success_rate: 0.0
spl: 0.0
wrong_target_rate: 0.0
collision_rate_per_100m: 0.0
fall_rate_per_1000: 0.0
```

Still 0% on every metric, same failure signature as before (one `timeout`,
nine `policy_terminate`) -- the lag-model fix changed the *training data*
in the intended way (see "Lag-model fix" below) but did not move the live
success rate. Episode F1-VLA-000006's `shortest_path_m=2.68` is the exact
value that crashed the first 10-episode attempt (see "Bugs found" below) --
confirms that crash is fixed.

No falls, no collisions in either run (collision detection is still not
wired into this F1 slice regardless, per `PLAN_BENCHMARK.md` -- every
episode runs with `collided=False` by construction).

## Lag-model fix (this round)

**Why**: the original proxy applied the commanded velocity to the pose
instantaneously (a zero-latency unicycle). The scripted expert converged in
600/600 training rollouts against it, while the real frozen Go2 policy's
gait dynamics destabilized the exact same closed loop once deployed (the
0/3 result above). Per this round's request, `train_vla_policy.py`'s
`_step_lagged_unicycle` now runs the commanded velocity through a
first-order lag filter -- `actual += (commanded - actual) * (dt / tau)` --
before integrating the pose, with `LINEAR_LAG_TAU_S = 0.15`,
`YAW_LAG_TAU_S = 0.35` (yaw lags more than linear velocity, matching this
session's live scripted-expert tuning observation). Because the 0.2 s
decision tick is comparable to these time constants, the filter is
sub-stepped 8x per tick (`LAG_SUBSTEPS`) rather than applied as one coarse
Euler step, which would overshoot and ring from discretization alone
rather than from any real modeled lag.

**What actually happened, honestly reported**: collecting demonstrations
against the lagged proxy at `(0.15, 0.35)` still produced **600/600**
episodes terminating cleanly before the 300-tick cap (35,106 ticks total,
avg 58.5 ticks/episode -- barely different from the unlagged proxy's 600/600
at avg 57.8). This did not match the stated expectation of "fewer than
600/600 clean convergences." Before accepting that, a standalone sweep
(`_step_lagged_unicycle` called directly, bypassing the training pipeline)
was run across a wide range of taus, including values far beyond anything
physically plausible for a quadruped (up to `linear_tau=1.0,
yaw_tau=5.0`):

```
linear_tau=0.15 yaw_tau=0.35: 200/200 converged, avg_ticks=57.5
linear_tau=0.15 yaw_tau=0.90: 200/200 converged, avg_ticks=59.8
linear_tau=0.60 yaw_tau=3.00: 200/200 converged, avg_ticks=74.8
linear_tau=1.00 yaw_tau=5.00: 200/200 converged, avg_ticks=108.2
```

Every setting still converged 100% of the time within the 60 s cap --
`ScriptedExpertAgent`'s reactive turn-then-walk law plus BENCHMARK_SPEC's
generous success band (1.0 m distance, 45 deg bearing) has enough margin
that a bounded first-order lag just slows settling, it doesn't destabilize
this particular closed loop into non-convergence. A linear-systems estimate
backs this up: treating pure rotation-in-place as
`d^2(bearing_error)/dt^2 + (1/tau) d(bearing_error)/dt + (K/tau)
bearing_error = 0` with the expert's `yaw_gain K=1.2`, `tau=0.35` gives
damping ratio `zeta ~= 0.77` (mildly underdamped, not oscillatory) --
getting to a genuinely oscillatory `zeta < 0.3` needs `tau` upwards of ~2 s,
well past anything defensible as "Go2 yaw-tracking lag." **Kept the
requested, physically-plausible `(0.15, 0.35)` rather than inflating tau
just to force a different convergence count** -- forcing it would mean
reporting a result the sim didn't actually produce.

This doesn't make the fix a no-op, though: `DemoSample.action` still stores
the expert's instantaneous commanded action (unchanged), but
`DemoSample.base_pose` is now the pose reached under lagged dynamics --
i.e. the (state -> corrective action) pairs the policy trains on now
reflect states a lag-affected system actually visits, not just the
idealized trajectory. The live numbers suggest that alone isn't sufficient:
behavior cloning only ever teaches the policy to reproduce the expert's
*instantaneous* geometric law from whatever state it's in -- it never
teaches a different, anticipatory/damped control law that would actually
counteract real tracking lag. That's arguably the more important finding
of this round: a velocity-lag-only proxy is not enough to close this gap by
itself; the demonstrator (not just the environment) likely needs to learn
or be given lag-aware corrective behavior.

Retrained `VLAPolicyNet` end-to-end on the new (lagged) demonstrations,
same architecture/hyperparameters as before:

```
>>> [train_vla_policy] collected 35106 ticks over 600 episodes (avg 58.5 ticks/episode, 600/600 terminated before the 300-tick cap)
>>> [train_vla_policy] training on 31685 ticks, validating on 3421
    epoch   0: train_loss=0.24363 val_loss=0.08645 val_terminate_accuracy=0.982
    epoch  10: train_loss=0.02303 val_loss=0.02245 val_terminate_accuracy=0.989
    epoch  20: train_loss=0.01104 val_loss=0.01111 val_terminate_accuracy=0.997
    epoch  30: train_loss=0.00677 val_loss=0.00699 val_terminate_accuracy=0.999
    epoch  40: train_loss=0.00535 val_loss=0.00505 val_terminate_accuracy=1.000
    epoch  50: train_loss=0.00409 val_loss=0.00427 val_terminate_accuracy=0.999
    epoch  59: train_loss=0.00341 val_loss=0.00457 val_terminate_accuracy=0.998
>>> [train_vla_policy] done in 3.8s -- final train_loss=0.00341 val_loss=0.00457 val_terminate_accuracy=0.998
```

## TensorBoard logging (this round)

`train_vla_policy.py` now creates a `torch.utils.tensorboard.SummaryWriter`
at `runs/navbench_vla_policy/tb/` and logs `loss/train`, `loss/val`, and
`accuracy/val_terminate` every epoch (not just the every-10th-epoch print
cadence -- val metrics are now computed every epoch since the val set is
small and cheap to evaluate). Verified, not assumed:

```
$ find runs/navbench_vla_policy/tb -name 'events.out.tfevents*'
runs/navbench_vla_policy/tb/events.out.tfevents.1793341699.deepspace8.444113.0
```

Loaded that file with `tensorboard.backend.event_processing.event_file_loader`
directly (rather than trusting that the API call alone implies a correct
file): 181 real events, scalar tags `{'loss/train', 'loss/val',
'accuracy/val_terminate'}` -- exactly the 3 requested metrics x 60 epochs +
1 metadata event. View with `tensorboard --logdir runs/navbench_vla_policy/tb`.

## Bugs found and fixed this round

- **10-episode run crashed at episode 6** with `ValueError:
  shortest_path_m=2.68 is outside BENCHMARK_SPEC's near/mid/far bins (3-80
  m)` from `episodes.episode.distance_bin()` -- a pre-existing bug in the
  shared base (not VLA-specific), invisible at 3 episodes and hit
  immediately at 10: `scenes.plant_room`'s object placement only keeps
  objects >=1.5 m apart from each other and from spawn, so
  `sample_category_goal` can legitimately land on a same-class instance
  closer than BENCHMARK_SPEC's 3 m "near" floor, and the old `distance_bin`
  raised on anything below it instead of scoring it. The orchestrating
  session authored the canonical fix directly in
  `episodes/episode.py::distance_bin` (anything <= 10 m now folds into
  `NEAR`; only negative or > 80 m still raises) and copied that file plus
  its updated `tests/navbench/test_episode.py` into this worktree. Verified
  live: the fixed 10-episode run processed exactly that `shortest_path_m
  =2.68` episode (F1-VLA-000006) without crashing, and
  `pytest tests/navbench/test_episode.py tests/navbench/test_goal.py
  tests/navbench/test_eval.py tests/navbench/test_scoring.py
  tests/navbench/test_scripted_expert.py` (39 tests) still passes.
  (This session briefly tried an alternative fix in `scenes/plant_room.py`
  -- forcing every object >=3 m from spawn at placement time -- before
  reverting it in favor of the shared canonical fix, to keep the F1 scene
  generator identical across every sibling worktree's approach rather than
  diverging the benchmark's scene geometry per approach.)
- **PhysX GPU aggregate-pairs warnings grow across the 10 sequential
  episodes** in one process (`foundLostAggregatePairsCapacity` climbing
  1029 -> 1372 -> 1764 -> 2205 across episodes 6-9) -- did not fail this
  run, but is the same root cause as the already-disclosed "multi-episode
  robot reset reuses a new prim path per episode rather than a real reset"
  limitation in `PLAN_BENCHMARK.md`: nothing tears down the previous
  episode's Go2 articulation/physics aggregates, so per-process state keeps
  growing with episode count. Flagging now since it will matter before
  running hundreds/thousands of episodes in one process, not fixed this
  round (out of scope -- the fix is a real stage teardown or tensor-API
  reset between episodes, already tracked in `PLAN_BENCHMARK.md`'s
  remaining work).

## Limitations (disclosed, not yet fixed)

- **0% success rate in both rounds, and why**: 9 of the 10 post-fix
  episodes (and 2 of 3 pre-fix) end `policy_terminate` -- the controller
  (here, its BC-cloned imitation) self-declares `STOP` believing it is
  within the success band, which the scorer's independent geometric check
  rejects. This is expected, not a harness bug: the policy's only
  demonstrator is `ScriptedExpertAgent` itself, so it inherits that
  controller's own convergence weaknesses by construction. The one
  `timeout` episode in each round shows a related but distinct symptom: the
  base position reported by `inspection_env`'s per-tick trace is
  essentially static (e.g. `(1.88, 1.45, 0.13)` repeating from roughly tick
  20 onward in the pre-fix run) rather than diverging into the scripted
  expert's documented "wide loop" on hardware -- i.e. the trained policy's
  closed-loop behavior on the real Go2 settled into a fixed point instead
  of progressing or looping. As the "Lag-model fix" section above found
  directly: a real, physically-plausible actuation lag injected into the
  *demonstration-collection* environment did not change this outcome,
  because behavior cloning only reproduces the expert's instantaneous
  geometric law, never a different anticipatory/damped one. This sim-to-real
  gap between the idealized demonstration environment and the real
  locomotion base remains this slice's main open problem, exactly mirroring
  (and compounding) `PLAN_BENCHMARK.md`'s own disclosed
  `ScriptedExpertAgent` heading-control limitation.
- **The instruction text carries no causal training signal.**
  `ScriptedExpertAgent` never reads the instruction -- it acts purely on the
  ground-truth target pose it's handed, so every category's demonstrations
  are geometrically identical modulo the random target placement. The
  network is genuinely instruction-conditioned architecturally (the text
  embedding is concatenated into the shared body on every forward pass and
  receives gradient from both heads), but with only this one goal-agnostic
  expert as demonstrator, nothing in training teaches it to *use* the text
  differently per category. This is recorded rather than glossed over --
  fixing it needs either a per-category-tuned expert (so categories
  actually behave differently) or a real VLM grounding step, neither in
  scope for this slice.
- Only the category goal type is exercised (the only one `generate_episode`
  produces, per `PLAN_BENCHMARK.md`); tag-goal instruction conditioning
  (where the instance id would actually matter) is untested.
- Demonstration diversity is limited to a single expert, a single proxy
  dynamics model, and three known classes -- no held-out class
  generalization test exists yet.
- Same already-disclosed F1/scoring/energy-budget/collision-detection
  limitations from `PLAN_BENCHMARK.md` apply unchanged; not re-derived here.

## Bugs found and fixed while building this

- The copied-in base `src/navbench/__init__.py` initially carried a stale
  import of a `navbench.core.plugin` module that doesn't exist in this
  slice (the exact same pre-existing bug `PLAN_BENCHMARK.md` already
  documents fixing -- re-encountered here purely because an earlier,
  unpatched copy of that file was what first landed in this worktree, not a
  new bug). Fixed by copying the sibling worktree's already-patched version.
- No bugs found in the new VLA-specific code itself beyond normal
  iteration -- `train_vla_policy.py` and the live smoke test both ran clean
  on first full execution once the shared base was in place.

## Round 3 -- sensor-grounded perception migration (4 Nov 2026)

Per `PLAN_BENCHMARK.md`'s "Sensor-grounded perception" section: every
approach's `act()` contract changed repo-wide from the ground-truth
`act(base_pose, target_pose)` to `act(perception: SensorPerception) ->
HighLevelAction` (camera/LiDAR-grounded, FOV- and occlusion-respecting,
built fresh per episode by `sim.perception.CameraTargetDetector`). This
round migrates the VLA approach to that contract. `agents.scripted_expert.
ScriptedExpertAgent` (this approach's demonstrator) was already migrated
upstream, including its new "turn in place to scan" fallback when the
target isn't visible -- round 3's job was to bring the proxy env, the
network, and the live agent up to the same contract, not to change the
demonstrator itself.

### What changed

- **Proxy env FOV model** (`train_vla_policy.py`): added a `_perceive(
  base_pose, target_pose) -> SensorPerception` helper that computes bearing/
  distance analytically (same geometry as before) but now also checks
  `abs(bearing) <= HALF_FOV_RAD` before reporting the target visible --
  `HALF_FOV_RAD = atan(CAMERA_HORIZONTAL_APERTURE / (2 * CAMERA_FOCAL_LENGTH))
  ≈ 41.2 deg`, using the same two constants `isaac_unitree_starter`'s
  `sensor_manager.py` uses for the real camera, duplicated as literals
  (not imported) so this training script stays Isaac-Sim-free. When not
  visible, `target_bearing_rad`/`target_distance_m` are reported as `0.0`,
  matching `SensorPerception`'s own convention -- no occlusion model (the
  proxy has no obstacles to occlude anything with; a disclosed
  simplification, not a hidden source of privileged information, since a
  target outside the real camera's frame was never visible either way).
  `collect_demonstrations` now calls `expert.act(perception)` instead of
  `expert.act(base_pose, target_pose)`.
- **Demonstrations re-collected** against the FOV-aware proxy + the
  already-migrated `ScriptedExpertAgent`. Real signal, verified live in the
  collection log itself:

  ```
  >>> [train_vla_policy] collected 43946 ticks over 600 episodes (avg 73.2 ticks/episode,
      600/600 terminated before the 300-tick cap, target visible 72.1% of ticks -- the rest
      are 'turn in place to scan' ticks the FOV-respecting proxy now requires)
  ```

  Compare round 2: 35,106 ticks / 600 episodes, avg 58.5 ticks/episode, no
  visibility concept at all (every tick was privileged). Round 3's avg
  episode length grew ~25% (58.5 -> 73.2 ticks) purely from the added
  scanning phase -- expected, not a regression: partial observability makes
  the task strictly harder, and the data now contains real "spin in place
  until the target enters the FOV" behavior for the policy to learn, which
  round 1/2's omniscient demonstrator never produced. **Still 600/600
  converged** within the 300-tick/60 s cap -- the FOV restriction slows
  convergence, it doesn't prevent it, for this proxy + this expert.
- **`VLAPolicyNet`/`VLAPolicyAgent` state features** (`vla_policy.py`):
  replaced `_state_features(base_pose, target_pose)` (privileged geometry)
  with `_state_features_from_perception(perception: SensorPerception)`.
  `STATE_DIM` grew 3 -> 4: `[target_visible, clipped_distance/10m,
  sin(bearing), cos(bearing)]`. The leading visibility flag was added
  deliberately (not just reusing all-zero bearing/distance) -- without it,
  "not visible" and "visible, dead ahead, zero range" would both encode as
  all-zero features, which are genuinely different situations the policy
  needs to tell apart (one means "keep scanning," the other means "the
  target is right in front of you").
  `VLAPolicyAgent.act()`'s signature changed to
  `act(self, perception: SensorPerception) -> HighLevelAction`, matching
  `ScriptedExpertAgent.act()` and the new `sim.inspection_env.run_episode`
  call site exactly -- no interface shim needed on the harness side.
- **Instruction-conditioning design is unchanged** (per this round's
  instructions) -- same bag-of-words text encoder, same
  `render_category_instruction`, same architecture otherwise. Only the
  geometric state channel changed.

### Retraining (actually run)

```
PYTHONPATH=src <isaacsim>/python.sh src/navbench/agents/train_vla_policy.py

>>> [train_vla_policy] collected 43946 ticks over 600 episodes (avg 73.2 ticks/episode,
    600/600 terminated before the 300-tick cap, target visible 72.1% of ticks -- ...)
>>> [train_vla_policy] training on 39652 ticks, validating on 4294
    epoch   0: train_loss=0.19868 val_loss=0.07736 val_terminate_accuracy=0.986
    epoch  10: train_loss=0.01574 val_loss=0.01735 val_terminate_accuracy=0.994
    epoch  20: train_loss=0.00836 val_loss=0.00778 val_terminate_accuracy=0.999
    epoch  30: train_loss=0.00596 val_loss=0.00582 val_terminate_accuracy=0.999
    epoch  40: train_loss=0.00504 val_loss=0.00820 val_terminate_accuracy=0.996
    epoch  50: train_loss=0.00459 val_loss=0.00424 val_terminate_accuracy=0.999
    epoch  59: train_loss=0.00347 val_loss=0.00285 val_terminate_accuracy=1.000
>>> [train_vla_policy] done in 4.6s -- final train_loss=0.00347 val_loss=0.00285
    val_terminate_accuracy=1.000
```

Same architecture/hyperparameters as rounds 1/2 (Adam `lr=1e-3`, batch 256,
60 epochs); only `STATE_DIM` (3 -> 4) and the data distribution changed.
Checkpoint saved to `src/navbench/agents/vla_policy_weights.pt`, overwriting
the round-2 weights (the old checkpoint is incompatible anyway -- different
input dimensionality).

### Live verification (real Isaac Sim)

Command: `PYTHONPATH=src <isaacsim>/python.sh
tests/navbench/manual_smoke/run_vla_smoke.py` (unchanged from round 2 except
that `run_episode` now feeds the agent `SensorPerception` instead of raw
poses -- no changes needed in the smoke-test script itself, since it never
called `agent.act()` directly).

**Success rate: pending -- the coordinator is independently confirming
with a clean rerun; this section will be filled in with the real number.**

What happened on this round's own first live attempt, reported honestly
rather than smoothed over: the run hit the exact known failure signature
`PLAN_BENCHMARK.md` and this file's own "Bugs found" sections already
document from earlier in this session -- `TypeError: object of type
'NoneType' has no len()` inside `Go2FlatTerrainPolicy.initialize()`
(`isaacsim.core.experimental.prims.impl.articulation._query_articulation_
properties`, called from `policy_controller.initialize()` ->
`set_dof_drive_types()` -> `num_dofs`), the same symptom previously traced
to a `CameraTargetDetector`-owned sensor prim wrapper being garbage
collected while something else still depended on it, corrupting Isaac Sim
state in a way that doesn't surface until a *later* episode's Go2 spawn.
Nothing in this round's own changes touches `sim/perception.py` or
`sim/inspection_env.py` (both copied in unmodified, per the worktree
instructions) -- so this is not a regression introduced by this round's
edits, but either a recurrence of a timing-sensitive issue in code this
round didn't touch, or a resource-contention artifact (a sibling
agent's own Isaac Sim process was confirmed running concurrently on the
same machine during this attempt, and the run was ultimately killed
externally rather than left to finish or fail cleanly on its own).

**Mechanism behind the abnormally long runtime -- confirmed, with hard
evidence, from this session's own (accidentally GPU-contended) full-log
rerun.** A single such `TypeError` is caught and logged by `omni.kit.app`'s
own event dispatch, not propagated into `inspection_env.run_episode`'s
Python control flow -- `SimulationManager.on_event`'s callback wrapper
swallows it and returns `None`. A second, full-output (no `tail`-truncation)
rerun of the exact same command, captured to a log file end-to-end,
reproduced this and pinned down the mechanism precisely:

- The failure first appears partway through **episode index 2** (the
  *third* episode, `F1-VLA-000002`, `pressure_gauge` target) -- the exact
  same "breaks by the 3rd episode" pattern `PLAN_BENCHMARK.md` already
  documents for this bug class, with the same causal chain visible in the
  log immediately beforehand: `Failed to find articulation at
  '/World/Go2VlaEpisode2/Geometry/base'` -> `Pattern ... did not match any
  articulations` -> `Unable to create articulation view ... Physics backend
  not found` -> then `Go2FlatTerrainPolicy.initialize()` starts throwing the
  `TypeError` every physics sub-step, forever, for the rest of that episode
  (and, going by the already-documented root cause, likely for every
  episode after it too, since the corruption doesn't clear itself).
- Once triggered, `locomotion.ready` never becomes `True` again for that
  episode, so the robot is frozen at its spawn pose for the rest of it --
  the per-tick trace shows `base_xyz=(0.00,0.00,0.50)` unchanged from tick
  10 all the way to tick 290 (confirmed by grepping every `tick=` line in
  the captured log) -- while `run_episode`'s loop still faithfully executes
  every `render_steps_per_decision` call to `simulation_app.update()` for
  every one of the 300 decision ticks, each call re-entering and re-logging
  the same failing `initialize()`. Line-counting the log between consecutive
  every-10-tick print statements shows **roughly 700-800 log lines (almost
  entirely repeated 19-line `TypeError` tracebacks) per decision tick** once
  the bug is active -- against a log that reached only tick 290 of 300 (one
  single episode, the 3rd of 10) after accumulating **over 600,000 lines**
  and still hadn't finished on its own; it had to be killed externally.
  That -- not a search/scan fallback looping forever (the scorer's own
  time-budget timeout and the 300-tick safety cap both still bound any one
  episode's tick count regardless of how much scanning happens inside it,
  and neither ever got the chance to fire here) -- is what an abnormally
  long wall-clock runtime looks like once this bug triggers: a single early
  trigger turns what should be a ~2-4 minute, 10-episode run into something
  that doesn't visibly terminate within tens of minutes, for one episode
  alone.
- **One confound not yet ruled out**: this confirming rerun executed with
  two sibling worktrees' own Isaac Sim processes (`run_wm_smoke.py`,
  `run_rl_smoke.py`) running concurrently on the same GPU, contending for
  the same physics/rendering resources. Whether that contention is a
  *contributing trigger* for this specific bug (plausible, given the root
  cause already documented upstream is a GC-timing-sensitive prim-wrapper
  lifetime issue) or merely incidental is still open -- the coordinator's
  clean, non-overlapping rerun is the authoritative source for whether this
  recurs in isolation, and at which episode.
- This is pre-existing, shared-base behavior either way: `sim/perception.py`
  and `sim/inspection_env.py` were copied into this worktree unmodified
  (per the worktree instructions) and are not part of this round's edits.

### Visual demo script (this round's deliverable)

Built `tests/navbench/manual_smoke/run_vla_visual.py`, modeled on
`isaac_unitree_starter/main.py`'s non-headless `SimulationApp({"headless":
False})` pattern combined with `run_vla_smoke.py`'s harness-driving logic
(same `SimulationManager`/`RenderingManager` setup, same per-episode unique
`go2_prim_path` discipline). Its own docstring is explicit that imitation
training happens entirely in the fast pure-Python proxy (`train_vla_policy
.py`) -- this script only visualizes the already-trained checkpoint's live
rollout/inference in the real F1 scene, never training-in-progress.
**Live-verified this round**:

```
DISPLAY=:0 timeout 30 <isaacsim>/python.sh tests/navbench/manual_smoke/run_vla_visual.py
```

ran for real (exit code 124 -- killed by the 30 s `timeout`, exactly as the
script's own docstring says to expect, not a crash). The captured log
confirms a real, non-headless viewport window actually opened (kit launch
args include `--/app/window/width=1440`, `--/app/window/height=900`, the
standard windowed-app launch options, absent in any `headless: True` run),
`SimulationManager`/physics-scene setup completed, episode 0 built
(`F1-VLA-VIS-000000`, `fire_extinguisher` goal), the trained
`VLAPolicyAgent` was constructed with no errors, and `run_episode` advanced
cleanly through its settle period and on to tick 20+ (`fell=False`
throughout, base height settling 0.34 -> ~0.22 m as the frozen locomotion
policy stands up) before the external timeout ended it. The only errors in
the log are the two pre-existing, benign extension-load warnings
(`asset_converter_native_bindings`/`omni.kit.tool.asset_importer` missing
`libxml2.so.2`) that appear identically at the top of every Isaac Sim
session in this repo, scripted or not -- not caused by this script. This
run happened while two sibling worktrees' own Isaac Sim processes were
still active on the same GPU, and still completed cleanly, which is a mild
point of evidence (not proof) against GPU contention alone being sufficient
to trigger the sensor-prim-lifetime bug discussed above -- that bug needs a
*second* Go2 spawn in the same process to reproduce (episode index 2+),
and this run never got past episode 0 before being timed out.

### Limitations carried forward

Every limitation disclosed in rounds 1/2 (BC only reproduces the expert's
instantaneous geometric law; the instruction text carries no causal
training signal since the expert is goal-agnostic; category-goal only;
single-expert/single-proxy demonstration diversity; no held-out class
generalization) applies unchanged and is compounded, not fixed, by this
round -- partial observability is a strictly harder version of the same
task, and nothing in this round gave the demonstrator or the network any
new capability beyond perceiving what the real camera would actually see.
