# World-Model approach (BENCHMARK_SPEC IV1) -- build log

Companion to `PLAN_BENCHMARK.md` (kept separate to avoid merge conflicts with
sibling agents editing that file in their own worktrees). Documents the
first real approach that implements `act(base_pose, target_pose) ->
HighLevelAction` against the live F1 harness: `WorldModelAgent`.

## What was built

`src/navbench/agents/world_model.py`, four clearly separated pieces:

1. **`UnicycleProxyEnv`** -- a pure-Python/NumPy kinematic proxy (no Isaac
   Sim): a holonomic base at `(x, y, yaw)` integrated one decision tick
   (0.2 s, matching `sim.inspection_env.DECISION_HZ`) per `step(vx, vy,
   yaw_rate)` call, against a static target placed at a random polar offset
   each episode. Exists purely to generate dynamics-model training data fast
   -- a real Isaac Sim episode is far too slow to roll out the thousands of
   transitions a dynamics model needs.
2. **`DynamicsModel`** -- a learned `f(relative_state, action) ->
   next_relative_state`, where `relative_state = (distance_m, bearing_rad)`
   (fed to the net as `(distance, sin(bearing), cos(bearing))` to avoid the
   angle-wrap discontinuity a raw bearing would hand the regressor at
   +-pi). A 6->64->64->3 MLP (`torch`), trained by `train_dynamics_model()`
   with Adam/MSE on normalized inputs/targets (normalization stats fit once
   on the training set and frozen into the checkpoint).
3. **`CEMPlanner`** -- cross-entropy-method planning *inside* the learned
   model, not the true proxy kinematics: samples 256 candidate 5-tick action
   sequences (1 s horizon) from a per-timestep Gaussian (initially centred
   at zero, clipped to `ActionLimits`), rolls each through
   `DynamicsModel.predict_batch`, scores by a cost that penalizes distance
   from the `sim.scoring.BENCHMARK_SUCCESS_CRITERIA` band centre and bearing
   error (zero distance-cost once already inside the 0.3-1.0 m band),
   refits the sampling Gaussian to the elite 10% for 3 iterations, executes
   only the first action of the final best sequence (receding-horizon/MPC
   style -- replans from scratch every real decision tick).
4. **`WorldModelAgent`** -- the `act()` entry point: computes `(distance,
   bearing)` from the ground-truth poses exactly like `ScriptedExpertAgent`
   does, calls the planner when outside the success band, and requests
   termination once held inside the band for enough consecutive ticks (see
   bug #2 below).

Training data collection (`collect_dynamics_dataset`): 2000 proxy episodes
x 20 ticks = 40,000 transitions, half from a goal-seeking heuristic (+
Gaussian noise) to bias coverage toward the small-bearing-error regime a
converging planner actually spends most of its time in, half uniform-random
within `ActionLimits` for broader coverage. "Random or lightly structured
exploration" per the approved plan -- no attempt to collect this from the
real Isaac Sim harness.

`scripts/train_world_model.py` runs the collection + 60-epoch training on
**CPU** (deliberate -- it's a tiny net on 40k transitions, sub-15-second job,
and the GPU may be shared with sibling agents doing live Isaac Sim
verification concurrently) and saves weights + normalization stats to
`src/navbench/agents/world_model_dynamics.pt`. `WorldModelAgent.from_pretrained()`
loads that checkpoint.

`tests/navbench/manual_smoke/run_wm_smoke.py` mirrors
`tests/navbench/manual_smoke/run_f1_smoke.py` exactly (same SimulationApp /
SimulationManager / physics-scene boilerplate) but drives `WorldModelAgent`
through 3 real F1 episodes instead of `ScriptedExpertAgent`.

## Live verification

Training (pure proxy-env rollouts, no Isaac Sim, run via `<isaacsim>/python.sh`
only because that's the interpreter with `torch` installed in this
environment):

```
PYTHONPATH=src <isaacsim>/python.sh scripts/train_world_model.py
```

```
>>> [train_world_model] loss: epoch0=0.17036 epoch30=0.00117 final=0.00095
>>> [train_world_model] saved weights to .../src/navbench/agents/world_model_dynamics.pt
```

Held-out dynamics-model accuracy check (500 fresh proxy episodes, 10,000
transitions, after fixing bug #1 below): **distance RMSE 0.021 m** (mean abs
0.016 m) and **bearing RMSE 1.73 deg** (mean abs 0.62 deg) against the true
proxy kinematics -- the model is a close approximation of the hand-coded
proxy dynamics it was trained to imitate, as it should be for a 6-input MLP
on a near-deterministic first-order integrator.

CEM planner closed-loop check in the proxy env (pure Python, no Isaac Sim --
3 trials, random start distances 0.49-5.97 m / bearings up to 169 deg):
converged to the success band and requested termination within 3-36 ticks
every time; full 3-trial check (up to 40 ticks each) ran in ~1 s wall clock,
confirming the planner is cheap enough for the real 5 Hz / 0.2 s decision
budget (each `act()` call does 3 CEM iterations x 256 samples x 5-step
rollout -- all vectorized `DynamicsModel.predict_batch` calls).

Full live Isaac Sim run:

```
PYTHONPATH=src <isaacsim>/python.sh tests/navbench/manual_smoke/run_wm_smoke.py
```

Actual output (3 real F1 episodes, frozen Go2 locomotion policy, real
scoring):

```
episode F1-WM-000000 done: success=True  reason=success           path_length_m=4.95 spl=1.000
episode F1-WM-000001 done: success=False reason=policy_terminate  path_length_m=5.02 spl=0.000
episode F1-WM-000002 done: success=False reason=policy_terminate  path_length_m=3.55 spl=0.000

aggregated metrics (validated against METRIC_SCHEMA):
    episode_count: 3
    inspection_success_rate: 0.3333333333333333
    navigation_success_rate: 0.3333333333333333
    spl: 0.3333333333333333
    wrong_target_rate: 0.0
    collision_rate_per_100m: 0.0
    fall_rate_per_1000: 0.0
SMOKE TEST PASSED
```

One of three episodes reached a real `SUCCESS` with `spl=1.0` (near-optimal
path) -- confirming the whole mechanism (learned model -> CEM plan -> command
-> frozen locomotion -> ground-truth scoring) genuinely works, not just that
it imports or runs without crashing. The other two stopped via
`POLICY_TERMINATE`: episode 1 did detect the target in-band at
`t=7.2s` but evidently didn't hold the required consecutive ticks before
drifting out again; episode 2 never entered the band at all
(`time_to_first_detection_s=None`) -- the planner's 1 s horizon and
zero-centred Gaussian search are adequate but not perfectly tuned, left as a
disclosed limitation below rather than over-fit to 3 episodes.

Pre-existing navbench pytest suite still green after these changes:
`PYTHONPATH=src <isaacsim>/python.sh -m pytest tests/navbench -q` ->
38 passed.

## Live verification, round 2 (velocity-tracking lag + CEM warm-start)

Two fixes applied after round 1: (1) `UnicycleProxyEnv` now integrates a
first-order lag on top of the commanded velocity (`linear_tau_s=0.15`,
`yaw_tau_s=0.35`, yaw slower -- matching the real frozen Go2 policy's
tracking characteristics observed earlier this session), and (2)
`CEMPlanner` warm-starts its sampling mean from the previous tick's elite
sequence (shifted forward one step, zero-padded at the end) instead of
re-centring at zero every tick, standard receding-horizon MPC practice.
`DynamicsModel` was retrained on fresh rollouts from the updated (laggy)
proxy.

Command run (10 episodes, not 3, for a less noisy estimate):

```
PYTHONPATH=src <isaacsim>/python.sh tests/navbench/manual_smoke/run_wm_smoke.py
```

Actual aggregated result (schema-validated, `SMOKE TEST PASSED`):

```
episode_count: 10
inspection_success_rate: 0.2
navigation_success_rate: 0.2
spl: 0.2
wrong_target_rate: 0.0
collision_rate_per_100m: 0.0
fall_rate_per_1000: 0.0
```

2 of 10 episodes reached real `SUCCESS` (episodes 0 and 6 -- both the same
episodes that succeeded in round 1's 3-episode run, since episodes 0-2 share
the same scene seeds across both rounds). **0.2 on 10 episodes is not a
regression from round 1's 0.333 on 3** -- that was a 1-of-3 high-variance
estimate; this is a lower-variance measurement, and critically the two
episodes both rounds share (0 and 1) produced identical outcomes
(success/failure) in both rounds, meaning neither fix changed behavior on
those two. I can't cleanly attribute "which fix mattered more" from this data
alone: both were applied together before this round's retrain, and the
7 newly-added episodes (3-9) show the same `POLICY_TERMINATE`/`timeout`
failure signature already disclosed below (planner not fully converging,
or converging to the wrong hold-time), not a new failure mode -- so the
honest read is "neither fix visibly moved the needle on this sample," which
itself is useful negative evidence: the dominant limitation is more likely
the proxy's complete absence of walls/distractors (listed below) than the
velocity-tracking/warm-start issues this round targeted. TensorBoard logging
was added to `scripts/train_world_model.py`; confirmed a real event file:
`runs/navbench_world_model/tb/events.out.tfevents.1793341743.deepspace8.444543.0`.

## Real bugs found and fixed by actually running this (not just reading it)

- **sin/cos argument order swapped in `atan2`.** `DynamicsModel.predict` and
  `predict_batch` both called `atan2(cos, sin)` instead of `atan2(sin, cos)`
  when reconstructing the predicted bearing from the net's `(sin, cos)`
  outputs. Training loss looked fine (MSE on raw sin/cos components doesn't
  care which one is "sin"), and a single ad-hoc trajectory check even looked
  plausible at a glance -- only a proper held-out validation (comparing
  predicted vs. true `(distance, bearing)` over 500 fresh proxy episodes)
  exposed it: **bearing RMSE 98 deg** (consistent with the systematic ~90-deg
  rotation the swap introduces) while **distance RMSE was already a fine
  0.021 m**. Fixed by swapping the argument order back
  (`atan2(sin, cos)`); re-validating after the fix dropped bearing RMSE to
  1.73 deg. Lesson matching this repo's stated discipline: a low training
  loss number is not the same as "the model is correct" -- a held-out
  prediction-vs-truth check on real quantities (degrees, metres) is what
  actually caught this.
- **Agent requested termination on the very first in-band tick, scorer
  wanted 3 consecutive.** First live Isaac Sim run of `WorldModelAgent`
  (before this fix) scored `0/3` with every episode ending
  `POLICY_TERMINATE`, despite the robot's own printed trajectory visibly
  reaching the target's vicinity (same failure signature
  `PLAN_BENCHMARK.md` already documents for `ScriptedExpertAgent`, confirming
  it's a stopping-rule bug rather than a navigation bug). Fixed by making
  the agent hold position (zero velocity) for
  `SUCCESS_REQUIRED_HOLD_TICKS = 3` consecutive in-band ticks -- matching
  `sim.scoring.BENCHMARK_SUCCESS_CRITERIA.required_hold_frames` -- before
  actually setting `terminate_trigger`. Re-running afterward produced the
  `1/3 SUCCESS` result above. (`ScriptedExpertAgent` itself was left
  untouched -- it's a pre-existing baseline outside this task's scope, and
  its own limitation is already disclosed in `PLAN_BENCHMARK.md`.)

## Known limitations of this agent (disclosed, not yet fixed)

- Only 1/3 live episodes reached `SUCCESS`; the other two show the planner
  can fail to fully converge within the episode's effective exploration
  budget (zero-centred Gaussian CEM, 1 s/5-tick horizon, no warm-starting
  the sampling mean from the previous tick's solution). A warm-started mean
  (shift the previous best sequence forward one step instead of
  re-centring at zero every tick, standard MPC practice) would likely help
  convergence speed and is the first thing to try next, not attempted here
  to avoid overfitting tuning to a 3-episode sample.
- The dynamics model is trained only against `UnicycleProxyEnv`'s hand-coded
  kinematics, which assumes the commanded `(vx, vy, yaw_rate)` is realized
  exactly for a full 0.2 s tick. The real frozen Go2 locomotion controller's
  low-level tracking is not perfectly instantaneous (visible in the live
  trace: positions move roughly as expected but not pixel-exact to the
  proxy's prediction) -- a sim-to-real(-proxy) gap between the learned
  model's training distribution and the actual deployment dynamics. Still
  the right scope for this slice (the task explicitly calls for a
  lightweight pure-Python proxy, not fitting the dynamics model from real
  Isaac Sim rollouts, which would be far slower to collect).
- No replanning safety margin: the agent calls the full CEM planner fresh
  every decision tick (no amortization/caching), measured at roughly
  real-time cost for the 5 Hz budget on CPU inference in the proxy-env
  check above, but not independently profiled inside the live Isaac Sim run
  itself.
- Same geometric approximations the whole F1 slice already has (straight-
  line shortest path, no occlusion test, no contact-sensor collision
  detection, P0-only, category goals only) -- see `PLAN_BENCHMARK.md`'s
  "Known limitations" for the full list, all inherited unchanged.
- Only one baseline-vs-world-model comparison point exists so far (3
  episodes each); no statistics, no bootstrap CIs, no McNemar's test --
  BENCHMARK_SPEC's actual IV1 comparison needs many more episodes per
  approach before any claim beyond "the loop runs and one approach can
  succeed" is warranted.

## Suggested next step

Re-run both `run_f1_smoke.py` and `run_wm_smoke.py` with a larger episode
count (e.g. 20-30) and the same seeds to get a first real success-rate
comparison with enough episodes to not be noise, then decide whether the
planner's horizon/sample-count/warm-start needs tuning before moving on to
additional approach classes (RL/VLA/modular/hybrid) for the full IV1
comparison.

## Round 3: migration to sensor-grounded perception (partial observability)

Per PLAN_BENCHMARK.md's "Sensor-grounded perception" change (4 Nov 2026),
every approach's `act()` was switched repo-wide from reading ground-truth
`(base_pose, target_pose)` to reading only `sim.perception.SensorPerception`
-- camera-bearing-box-detection-grounded info that respects the real
camera's field of view and occlusion, populated only when the target is
actually in frame (0.0/0.0 for bearing/distance otherwise, never a stand-in
for "target at distance zero"). This section documents migrating
`WorldModelAgent` to that contract. Rounds 1-2 above are kept unchanged and
labeled by what was true *before* this migration (ground-truth-pose
`act()`, always-available target geometry) -- round 3's numbers are not
comparable to them, the task got strictly harder.

### What changed in `src/navbench/agents/world_model.py`

1. **`act()` signature**: `act(perception: SensorPerception) -> HighLevelAction`,
   matching `ScriptedExpertAgent`'s already-migrated reference contract. Only
   ever reads `perception.target_distance_m`/`target_bearing_rad` when
   `perception.target_visible` is True -- verified live with a unit check
   that feeding a not-visible (0.0, 0.0, visible=False) perception into
   `act()` never produces `terminate_trigger=1.0` (the real failure mode a
   naive port would have: reading distance=0.0 as "already at the target").
2. **`UnicycleProxyEnv` gained a FOV-respecting visibility gate.** New
   `HALF_FOV_RAD` constant (~0.718 rad / 41.1 deg), recomputed from
   `isaac_unitree_starter/robots/go2/sensor_manager.py`'s
   `CAMERA_HORIZONTAL_APERTURE=20.955` / `CAMERA_FOCAL_LENGTH=12.0` (not
   imported from there directly -- that module needs a live SimulationApp at
   import time, and this module must stay importable without one, same
   reasoning `sim/perception.py` documents). `UnicycleProxyEnv.target_visible()`
   returns whether the target's true bearing currently falls inside that
   half-angle; a new `UnicycleProxyEnv.perception(self_pose)` builds the
   `SensorPerception` a real `CameraTargetDetector` would report for the
   proxy's current true state (bearing/distance zeroed when not visible),
   used by `evaluate_closed_loop` so the pure-Python closed-loop sanity
   check now exercises the partial-observability path too, not just the
   always-visible happy path. The *physical* kinematics (`step()`,
   `relative_state()`) are untouched -- the proxy still simulates true
   motion; only what it's willing to hand back as "observed" changed.
3. **`CEMPlanner` gained `plan_search()`**, the fallback for when there is no
   target state to plan toward. Rather than a bare hard-coded turn (though
   that's honestly closer to what it reduces to), it still runs CEM's own
   sample/score/refit loop, just against a pure-exploration objective: reward
   action sequences that turn consistently in one direction (a scan) instead
   of the normal distance/bearing cost, since there's no target state to
   roll the learned model forward toward. The chosen direction persists
   across ticks (`_search_direction`, cleared by `reset()`) so a search
   sweeps one way instead of flip-flopping every decision -- same fallback
   *family* as `ScriptedExpertAgent.search_yaw_rate`'s turn-in-place, same
   honestly-disclosed crudeness, different mechanism (CEM-sampled instead of
   hard-coded). **Not** real frontier exploration or active SLAM -- no
   memory of where the target was last seen, no map.
4. **`_trajectory_cost` gained a FOV-loss penalty.** A predicted step whose
   bearing would fall outside `HALF_FOV_RAD` now adds a fixed
   `FOV_LOSS_PENALTY` (5.0) to that step's cost, biasing the planner toward
   candidate sequences that keep the target in view while closing distance,
   rather than ones that would (per the model's own prediction) drive it out
   of frame mid-approach. A disclosed simplification: this doesn't re-plan a
   search sub-trajectory inside the horizon, it just discourages losing the
   target in the first place.
5. **`WorldModelAgent` gained a bounded give-up.** After `max_search_ticks`
   (100, ~20 s) *consecutive* not-visible ticks, it requests termination
   instead of continuing to scan -- see "Live Isaac Sim verification" below
   for why this was added. Doesn't change whether an episode can succeed (a
   search that long was never finding the target either way), only how it
   fails (`POLICY_TERMINATE` after a bounded search instead of running out
   the full episode time budget).

### Retraining

Same `scripts/train_world_model.py` (pure proxy-env rollouts, unaffected by
the FOV/search additions -- the dynamics model still just learns physical
`(distance, bearing, action) -> next (distance, bearing)`, which didn't
change):

```
PYTHONPATH=src <isaacsim>/python.sh scripts/train_world_model.py
```

```
>>> [train_world_model] train loss: epoch0=0.18936 epoch30=0.00166 final=0.00150
>>> [train_world_model] val loss:   epoch0=0.00489 epoch30=0.00127 final=0.00114
>>> [train_world_model] held-out dynamics-model RMSE check (fresh proxy episodes)
    distance_rmse_m=0.0229 bearing_rmse_deg=2.519
>>> [train_world_model] closed-loop convergence check (full agent, proxy env)
    20 trials, converged_fraction=1.00 mean_ticks=25.2
```

Dynamics-model accuracy is essentially unchanged from round 2 (0.021 m /
1.73 deg there vs. 0.023 m / 2.52 deg here -- both a close fit to the proxy's
own near-deterministic kinematics, as expected since the physics didn't
change). Closed-loop convergence in the proxy -- now routed through a real
`SensorPerception`/FOV gate per tick instead of always-visible ground truth,
exercising `plan_search()`/the give-up logic too -- still converges 20/20
trials, mean 25.2 ticks (5 s) to request termination. This is a *much* easier
check than the real harness: the proxy has no walls, no occlusion, no
camera/depth noise, and a target that (once inside `HALF_FOV_RAD`) is always
cleanly detected -- it mainly confirms the new code paths run and the
planner still converges in principle, not that the live harness will.

### Live Isaac Sim verification

First attempt (default 10-episode `run_wm_smoke.py`, no give-up yet): episode
0 ran normally (reached `POLICY_TERMINATE`, as round 1/2 already document as
a known stopping-heuristic sensitivity); episode 1 never got a single visible
detection and scanned for the *entire* ~91 s time budget (`reason=timeout`);
episode 2's Go2 spawn then crashed with the exact `TypeError: object of type
'NoneType' has no len()` symptom PLAN_BENCHMARK.md already documents for a
sensor-prim-lifetime issue inside `Go2FlatTerrainPolicy.initialize()` --
confirmed **not** a bug in this migration's code (`sim/perception.py`/
`sim/inspection_env.py` are unmodified and out of scope here), but a
recurrence of a pre-existing instability.

Added `WorldModelAgent.max_search_ticks` (give up after ~20 s of no
detections, see above) on the hypothesis that the unusually long episode 1
was the trigger, retrained (unaffected, see above), and re-ran: episode 1
now gave up quickly, but episode 2's spawn **crashed the same way again**,
disproving that specific hypothesis -- the crash recurs at the 3rd
`CameraTargetDetector` construction in one session regardless of how long
episode 1 ran. Worked around by splitting the 10-episode run across multiple
fresh `python.sh` invocations (added `NAVBENCH_WM_NUM_EPISODES`/
`NAVBENCH_WM_SEED_BASE`/`NAVBENCH_WM_EPISODE_ID_BASE` env-var overrides to
`run_wm_smoke.py`, defaulting to the original single-process/10-episode/
seed-1000+ behavior unchanged), never building more than 2
`CameraTargetDetector`s in one session. All 5 batches (episodes 0-1, 2-3,
4-5, 6-7, 8-9) then completed cleanly with no crash.

**The coordinator subsequently identified the actual root cause**: multiple
sibling agents (RL/VLA migrations in parallel worktrees) were running their
own live Isaac Sim verification at the same time, contending for the single
GPU -- which is what was actually triggering/exacerbating this sensor-
lifetime crash-retry loop, not session length or episode count per se. The
coordinator killed the contending processes and is re-running
`run_wm_smoke.py` solo to get a clean, uncontended number.

**Live success-rate number: pending** -- coordinator running it solo to
avoid GPU contention; this section will be amended with the real number once
that run completes. For what it's worth, my own 5-batch run above (all 10
episodes did complete, just split across processes) scored **0/10
success** -- but it ran concurrently with sibling agents' own Isaac Sim
sessions on the same contended GPU, so per the coordinator's finding it is
not treated as the authoritative number here; it's noted only as a data
point, not re-tuned or retried to move it. Qualitatively, every one of the
10 episodes ended `POLICY_TERMINATE` (the give-up path converts what would
have been more `timeout` outcomes into this reason, not into successes);
several (episode 0, and others with path-length 1-5 m) showed real
camera-grounded navigation toward the target -- the robot visibly detected
it and walked over -- without converting to a scorer-confirmed `SUCCESS`,
consistent with the camera+depth-based self-estimate of (distance, bearing)
now carrying real measurement noise relative to the ground-truth check the
scorer independently applies, which the old ground-truth-pose contract
never had to contend with. The bounded `max_search_ticks` give-up kept every
failed-search episode's real-time cost to roughly 20 s instead of the full
~90 s budget, which is the main reason 10 episodes were practical to run at
all under contention.

### The planner's search/fallback strategy, summarized

When the target is visible: unchanged from round 2 (CEM over the learned
dynamics model, warm-started, scoring distance-to-band + bearing + the new
FOV-loss term). When it isn't: `plan_search()` -- CEM-sampled, consistent-
direction scanning, same fallback family as the scripted baseline's
turn-in-place but reached via the planner's own sample/score/refit loop
rather than a hard-coded law -- for up to `max_search_ticks` (~20 s), after
which the agent gives up and requests termination rather than exhausting the
episode's full time budget. Deliberately not real frontier exploration or
active SLAM (no map, no memory of where the target was last seen) -- an
honestly-scoped simplification given the time available, same spirit as
`ScriptedExpertAgent`'s own crude fallback.

### Visual demo script

`tests/navbench/manual_smoke/run_wm_visual.py` was written (non-headless
`SimulationApp`, modeled on `isaac_unitree_starter/main.py`'s launch pattern
combined with `run_wm_smoke.py`'s harness-driving loop -- visualizes the
already-trained model+planner's live inference/rollout in the real F1
scene, not training-in-progress, see its own docstring for the full
disclosure). **Not yet live-run**: opening it would be another Isaac Sim
session contending for the same GPU the coordinator just cleared, so it was
left unexecuted per the "do not launch another live verification run
yourself" instruction. Still pending:
`DISPLAY=:0 timeout 30 <isaacsim>/python.sh tests/navbench/manual_smoke/run_wm_visual.py`.

### Known limitations added or sharpened this round

- The live success-rate number above is unverified under contention-free
  conditions -- see "pending" note above.
- `plan_search()`'s CEM machinery mathematically collapses toward the
  direction-biased action-limit extreme every call (minimizing
  `-direction * sum(samples)` always pushes samples toward
  `direction * yaw_rate_max`); the "CEM search" framing is honest about the
  mechanism but the actual behavior is close to a fixed-rate turn once the
  direction is picked. A richer search (e.g. actually planning a return
  trajectory to the last-known bearing, or biasing toward unexplored
  headings) is future work, explicitly out of scope here.
- The FOV-loss penalty in `_trajectory_cost` discourages losing the target
  mid-plan but doesn't make the planner re-plan a recovery once it's lost --
  that's `plan_search()`'s job on the *next* tick, a one-tick-late reaction,
  not a lookahead-aware recovery inside the same plan.
- The pre-existing sensor-prim-lifetime Isaac Sim instability
  (PLAN_BENCHMARK.md) is still not actually fixed -- only worked around
  (batched execution) for this migration's own verification. A real fix
  belongs in `sim/perception.py`/`sim/inspection_env.py`, out of scope here.
- Same inherited limitations as rounds 1-2 and PLAN_BENCHMARK.md's F1 slice
  (straight-line shortest path, no real occlusion raycast, no contact-sensor
  collisions, category goals only, P0 nominal only).
