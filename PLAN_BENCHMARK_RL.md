# RL approach: PPO navigation policy for navbench

28 Oct 2026 (training) / live-verified same session. New file, kept separate from
`PLAN_BENCHMARK.md` to avoid merge conflicts with sibling agents editing that file
in their own worktrees (per this task's brief) -- same tone/discipline as that
file: a box is only checked once it's been run live, not just read/imported.

## What this adds

A second agent for `sim.inspection_env.run_episode`'s `agent` slot, alongside
the existing `agents.scripted_expert.ScriptedExpertAgent` baseline:

- `src/navbench/agents/rl_proxy_env.py` -- a pure-Python kinematic
  (point/unicycle) training environment. No Isaac Sim import anywhere.
- `src/navbench/agents/rl_policy.py` -- `PolicyNet` (a small MLP
  actor-critic) and `RLPolicyAgent`, which implements the exact same
  `act(base_pose, target_pose) -> HighLevelAction` contract the harness
  requires (see `agents/scripted_expert.py`'s interface).
- `src/navbench/agents/train_rl_policy.py` -- a from-scratch PPO
  implementation (plain PyTorch, no rsl_rl/isaaclab -- those are for Isaac
  Lab `ManagerBasedRLEnv`s, this is a standalone custom env) that trains
  `PolicyNet` entirely against the proxy env and saves a checkpoint.
- `tests/navbench/manual_smoke/run_rl_smoke.py` -- modeled directly on
  `run_f1_smoke.py`, swaps in `RLPolicyAgent` against the real Isaac Sim F1
  harness.

The point: an actual learned policy network decides the action, not a
hand-coded control law like the scripted expert -- while still only ever
emitting the shared `HighLevelAction` the frozen Go2 locomotion base
consumes, so it's a fair, drop-in comparison target for IV1.

## Why a proxy env, and what it approximates

Isaac Sim rollouts (one real episode = spawn a scene, spawn the frozen Go2
policy, step physics for up to 120 s of simulated time) are far too slow to
be PPO's inner-loop environment -- a few thousand episodes of that would take
hours, not the "couple minutes" this slice has budget for. `rl_proxy_env.
ProxyNavEnv` instead models one category-goal episode as a planar
`(x, y, yaw)` base driven *directly* by the agent's commanded
`(cmd_vx_mps, cmd_vy_mps, cmd_yaw_rate_rps)` at the harness's real 5 Hz
decision rate, with **no inertia or acceleration model** -- a commanded
velocity takes effect instantly and for the full 0.2 s tick. This is a
deliberate simplification: it assumes the frozen Go2 locomotion policy
tracks a commanded body-frame velocity closely enough, over one decision
tick, that "command in, straight motion out" is close enough to what the
navigation policy actually needs to learn (when to turn, when to walk
forward, when to stop) -- it does **not** model gait dynamics, slip, the
10-tick settle period, or falling. Robot spawn is always at the origin facing
yaw=0 (matching `scenes/plant_room.py`'s fixed spawn), only the target's
position is randomized uniformly around it (1.5-6.5 m, covering the F1
room's diagonal) -- this mirrors the real harness, where the robot always
starts at the same spawn pose and only which of the 6 registered instances
`sample_category_goal` happens to pick varies.

Crucially, **success/failure in the proxy env is scored by the real
`navbench.sim.scoring.InspectionScorer`** -- the exact same class
`sim.inspection_env.run_episode` uses, reparameterized only on
`max_episode_time_s` (shortened from the real 120 s to 30 s purely so proxy
episodes end fast; the 0.3-1.0 m band, <=45 deg bearing tolerance and 3-frame
hold requirement from `BENCHMARK_SUCCESS_CRITERIA` are untouched). This
matters: the training reward is anchored to the one real definition of
success in this codebase, not a second hand-rolled approximation of it that
could silently drift from `sim/scoring.py`.

Reward shape: dense `(prev_distance - distance) * 5.0` every tick (encourage
closing the gap), a small `-0.02` per-tick time cost, and a terminal bonus/
penalty from the scorer's outcome (`+20` success, `-10` timeout, `-5`
early/wrong stop). Observation (4-D, shared verbatim between training and
evaluation via `OBS_SCALE_M`/`_observation_from_poses`): the target's
position in the robot's own body frame (normalized), the distance
(normalized), and the fraction of the 30 s horizon elapsed.

## Algorithm and training run (actually executed, not just read)

Hand-written clipped-surrogate PPO (Schulman et al. 2017) with GAE(lambda),
plain PyTorch, no external RL library:

- `PolicyNet`: shared 2-layer tanh MLP trunk (64, 64) -> Gaussian actor head
  (state-independent log-std) over 4 action dims `(vx, vy, yaw_rate, stop)`
  + a separate value head. Actions are clipped to `[-1, 1]` (not
  tanh-squashed) before being scaled by the shared `ActionLimits` -- this
  keeps the log-probability exact with no tanh-Jacobian correction needed.
  `inspect_trigger` is left at 0 (the scorer doesn't consume it).
- 64 parallel `ProxyNavEnv` instances stepped in a Python loop each tick
  (cheap -- pure arithmetic), policy forward/backward batched across all of
  them. 128-step rollouts, 8 PPO epochs per update over 4 minibatches,
  gamma=0.99, GAE lambda=0.95, clip=0.2, lr=3e-4.
- Command actually run:
  `PYTHONPATH=src /home/deepspace/Dokumente/dettler/isaacsim/python.sh src/navbench/agents/train_rl_policy.py`
  (the isaacsim interpreter is used here purely because it's the Python in
  this environment with torch/numpy installed -- **no Isaac Sim app starts**
  for training, confirmed by the run producing no Kit/USD log lines at all).
- **150 PPO iterations, 40,727 proxy episodes, 35.1 s wall-clock on CPU**
  (deliberately run on CPU, not the shared RTX 5090, since training needs no
  GPU and sibling agents were doing live GPU verification concurrently).
  Mean per-episode reward rose from about -5 (iteration 0, 0% success) to
  about +32 (iteration 149, proxy success rate 0.93-0.98 over the last ~10
  iterations) -- clear evidence of actual learning, not a no-op. An earlier
  60-iteration run (16.5 s, 25,849 episodes) already reached ~50% proxy
  success; 150 iterations was chosen to push that higher before spending
  real Isaac Sim time on live verification.
- Checkpoint saved to `runs/navbench_rl_policy/checkpoint.pt`.

## Live verification, round 1 (before the lag fix below)

Command run:

```
PYTHONPATH=src /home/deepspace/Dokumente/dettler/isaacsim/python.sh tests/navbench/manual_smoke/run_rl_smoke.py
```

Actually ran (headless, real Isaac Sim, real F1 plant-room layout, real
frozen Go2 `Go2FlatTerrainPolicy`, 3 category-goal episodes, unique
`go2_prim_path` per episode per the harness's known per-process reuse bug):

```
>>> [navbench-rl] episode F1-RL-000000: goal=fire_extinguisher shortest_path_m=5.68 ...
>>> [navbench-rl] episode F1-RL-000000 done: success=True reason=success path_length_m=5.54 spl=1.000 time_to_first_detection_s=12.60
>>> [navbench-rl] episode F1-RL-000001: goal=electrical_cabinet shortest_path_m=5.19 ...
>>> [navbench-rl] episode F1-RL-000001 done: success=True reason=success path_length_m=4.85 spl=1.000 time_to_first_detection_s=6.80
>>> [navbench-rl] episode F1-RL-000002: goal=pressure_gauge shortest_path_m=4.03 ...
>>> [navbench-rl] episode F1-RL-000002 done: success=False reason=policy_terminate path_length_m=4.05 spl=0.000 time_to_first_detection_s=None
>>> [navbench-rl] aggregated metrics (validated against METRIC_SCHEMA):
    episode_count: 3
    inspection_success_rate: 0.6666666666666666
    navigation_success_rate: 0.6666666666666666
    spl: 0.6666666666666666
    wrong_target_rate: 0.0
    collision_rate_per_100m: 0.0
    fall_rate_per_1000: 0.0
>>> [navbench-rl] SMOKE TEST PASSED
```

2 of 3 episodes reached real SUCCESS with a perfect `spl=1.000` each (the
robot drove essentially straight to the target and stopped correctly inside
the band on the first approach, no looping) -- unlike the scripted expert's
own live run in `PLAN_BENCHMARK.md` (which got 0/3 successes due to its
heading-control loop bug), this is the first agent in this repo to actually
clear `SUCCESS` in the live F1 harness. The third episode (pressure_gauge
target) stopped early via `POLICY_TERMINATE`: the robot drove to roughly
`(-2.3, -2.7)` and settled there without the scorer ever registering
`target_found` (`time_to_first_detection_s=None`), i.e. it never got within
the 0.3-1.0 m / 45 deg band for that target at all, then still chose to stop
-- a direct instance of the "learned purely in the kinematic proxy env,
never saw a real settle-period transient or real locomotion lag" gap
described below. `wrong_target_rate`, `collision_rate_per_100m` and
`fall_rate_per_1000` are all `0.0` (no distractors in a category goal here,
collision/contact sensing is still unwired per `PLAN_BENCHMARK.md`, and the
policy never toppled the robot).

## Live verification, round 2 (after the velocity-tracking lag fix)

`ProxyNavEnv` now models a first-order lag on `(vx, vy)` and `yaw_rate`
separately (`LAG_TAU_LINEAR_S` / `LAG_TAU_YAW_S` in `rl_proxy_env.py`, yaw
noticeably slower, discretized via the exact exponential form `alpha = 1 -
exp(-dt/tau)` rather than explicit Euler, since `dt/tau > 1` at this proxy's
5 Hz tick would otherwise make the filter unstable). `PolicyNet` was
retrained from scratch against this updated proxy (same PPO hyperparameters
as round 1).

Command run (10 episodes, not 3, to get a less noisy estimate):

```
PYTHONPATH=src /home/deepspace/Dokumente/dettler/isaacsim/python.sh tests/navbench/manual_smoke/run_rl_smoke.py
```

Actual aggregated result (schema-validated, `SMOKE TEST PASSED`):

```
episode_count: 10
inspection_success_rate: 0.4
navigation_success_rate: 0.4
spl: 0.4
wrong_target_rate: 0.0
collision_rate_per_100m: 0.0
fall_rate_per_1000: 0.0
```

4 of 10 episodes reached real `SUCCESS` (episodes 0, 1, 5, 6; the other six
ended `POLICY_TERMINATE`). **0.4 on 10 episodes is not a regression from
0.667 on 3** — round 1's number was a high-variance 2-of-3 estimate; this is
a lower-variance measurement of what is very plausibly the same underlying
policy quality (both runs used the same scene seeds for episodes 0-2, and
round 2 reproduces round 1's two successes exactly: episodes 0 and 1 both
succeeded in both rounds). The lag model did not visibly change round-1-vs-
round-2 behavior on the episodes they share, which is itself informative: it
suggests the live failure mode (the robot stopping early without ever
entering the target's band, same as round 1's episode 2) is not primarily
caused by the kinematic lag gap this fix targeted, but by something else the
policy hasn't learned — most likely that the proxy still has no walls, no
same-class distractors, and no settle-period transient, all disclosed below.
TensorBoard logging (`torch.utils.tensorboard.SummaryWriter`) was added to
`train_rl_policy.py`; confirmed a real event file was written:
`runs/navbench_rl_policy/tb/events.out.tfevents.1793341704.deepspace8.444198.0`.

## Live verification, round 3 (room walls + same-class distractor in the proxy)

Round 2's own writeup named the next concrete lever: the proxy still had no
walls, no same-class distractor, and no settle-period transient. This round
adds the first two to `ProxyNavEnv` (`rl_proxy_env.py`): targets are now
sampled inside the real F1 room's rectangular bounds (`ROOM_HALF_X=6.0`,
`ROOM_HALF_Y=4.5`, matching `scenes/plant_room.py` exactly, not a circular
radius that could place one outside the real walls), the robot's position is
clamped to those same walls every tick, and every episode now spawns a
second same-class distractor (matching the real room's 2-instances-per-
category layout) — the dense reward and observation now track whichever of
the two is nearer, exactly like a real category goal accepts either.
Retrained from scratch (same PPO hyperparameters; proxy-env success rate
converged to 0.94, comparable to round 2's 0.93-0.98).

Live result (10 episodes, same command as round 2):

```
episode_count: 10
inspection_success_rate: 0.3
navigation_success_rate: 0.3
spl: 0.2927618019682399
wrong_target_rate: 0.0
collision_rate_per_100m: 0.0
fall_rate_per_1000: 0.0
```

3 of 10 reached real `SUCCESS` (episodes 1, 5, 6). **This is not an
improvement over round 2's 0.4** — if anything it reads one episode worse,
though that is well within what a 10-episode sample can produce by chance
alone (one episode flipping success/failure moves this metric by 0.1).
Recorded honestly rather than reframed: adding room structure the proxy was
missing did not demonstrably help on this sample either, same as round 2's
lag-model fix. The settle-period transient (still not modeled) and simply
needing a real sample size instead of 10 episodes remain open — see
`PLAN_BENCHMARK.md`'s "Remaining work" for the next steps, including
whether the same walls+distractor treatment is worth applying to the
World-Model and VLA proxies too before drawing any conclusion from the
comparison between them.

## Round 4 (4 Nov 2026) -- sensor-grounded perception migration

Per `PLAN_BENCHMARK.md`'s "Sensor-grounded perception" section, the shared
agent contract changed repo-wide: `act(base_pose, target_pose)` (ground-truth
pose lookup) is no longer allowed. Every agent now reads only
`sim.perception.SensorPerception` -- real camera-bearing-box detection,
respecting field of view and occlusion, populated only when the target is
actually visible this tick. This round migrates the RL approach to that
contract. The scoring harness itself (`sim/scoring.py`,
`sim/inspection_env.py`) is unchanged and untouched -- still ground truth,
per BENCHMARK_SPEC's own rule that the evaluator may use it, the policy may
not.

### What changed

- **`agents/rl_proxy_env.py` (`ProxyNavEnv`)**: added a FOV-respecting
  visibility model so the proxy's training distribution matches what the
  real camera will give the trained policy at evaluation time.
  `HALF_FOV_RAD` mirrors the real camera's horizontal FOV
  (`isaac_unitree_starter/robots/go2/sensor_manager.py`'s
  `CAMERA_HORIZONTAL_APERTURE=20.955` / `CAMERA_FOCAL_LENGTH=12.0` ->
  `atan(aperture/(2*focal_length))` ~= 41.1 deg half-angle), hardcoded rather
  than imported since that module needs a live Isaac Sim session at import
  time and this proxy must stay pure-Python. A new `ProxyNavEnv._detect()`
  is a kinematic stand-in for `sim.perception.CameraTargetDetector.detect()`:
  of the target/distractor, whichever is nearer *and* within
  `+-HALF_FOV_RAD` of the robot's current heading is "visible"; if neither
  is, nothing is visible and bearing/distance read 0.0, matching
  `SensorPerception`'s own convention. No occlusion is modeled (no geometry
  to occlude with in the proxy). `_observation()` now returns
  `(visible, bearing, distance, time_frac)` built only from `_detect()`'s
  output -- simpler than round 1-3's `(bx, by, distance, time_frac)`
  cartesian encoding, since a real camera gives bearing+distance natively,
  not a body-frame cartesian offset; `rl_policy.py` needs zero pose math as
  a result. The dense "close the distance" reward term is now gated strictly
  on `visible` and computed from the *sensed* distance to whichever
  candidate is currently in view (baseline reward tracking resets to `None`
  on any tick nothing is visible, so becoming visible again later never
  produces a spurious reward spike from distance covered while blind).
  Previously the dense reward used privileged nearest-candidate distance
  unconditionally -- it would have rewarded the policy for closing in on a
  target it had no sensory basis for ever having found, exactly the kind of
  proxy/real mismatch this round exists to remove. No hand-coded "scan"
  reward was substituted for the blind case -- see below.
- **`agents/rl_policy.py` (`RLPolicyAgent.act`)**: signature changed to
  `act(self, perception: SensorPerception) -> HighLevelAction`. The new
  `_observation_from_perception()` reads `target_visible`/
  `target_bearing_rad`/`target_distance_m` straight off `SensorPerception`
  and builds the exact same 4-vector `ProxyNavEnv._observation()` produces --
  no pose math, no privileged lookup, since a real camera already gives
  bearing+distance directly. This observation-construction invariant
  (train/eval must agree byte-for-byte) is the single most important thing
  to keep in sync per this round's own task brief; both functions are kept
  textually side by side in their respective files specifically so a future
  edit to one is easy to spot needing the matching edit in the other.
- **Learned vs. hand-coded search behavior**: the task explicitly asked for
  a *learned* fallback when the target isn't visible (unlike
  `ScriptedExpertAgent`'s hand-coded "turn in place to scan"), accepting a
  hard-coded fallback only if learning one didn't converge in budget. It
  converged: see training results below. **No hand-coded search/scan logic
  exists anywhere in `RLPolicyAgent` or `ProxyNavEnv`** -- whatever the
  trained policy does when `target_visible=False` is whatever PPO/GAE
  discovered purely from the terminal success bonus's credit propagating
  backward through blind-period actions in the proxy.

### Training (actually run, not just read)

`train_rl_policy.py`'s `ITERATIONS` was raised from round 1-3's 150 to **600**
after finding live that 150 plateaus hard under the new partially-observable
proxy: proxy `success_rate` stalled around 0.1-0.25 with entropy still at
~2.3 (policy still near-maximum-exploration, nowhere near converged) -- the
task is genuinely harder now, since the policy also has to learn *when it
can't see anything*, not just how to servo once it can, and that wasn't true
of any prior round's proxy (always-visible privileged lookup). Command run
(same `<isaacsim>/python.sh` purely as the interpreter with torch/numpy
installed -- no Isaac Sim app starts for training, confirmed by no Kit/USD
log lines):

```
PYTHONPATH=src /home/deepspace/Dokumente/dettler/isaacsim/python.sh src/navbench/agents/train_rl_policy.py
```

Actually run twice (identical seed => bit-identical result both times, good
reproducibility): **600 PPO iterations, 56,356 proxy episodes, ~50-200s
wall-clock on CPU** (depending on machine contention at the time). Learning
curve (proxy success_rate / entropy, sampled from the real run log):

| iter | success_rate | entropy |
|---|---|---|
| 0 | 0.00 | 3.68 |
| 20 | 0.07 | 3.35 |
| 100 | 0.19 | 2.61 |
| 150 | 0.20 | 2.27 |
| 250 | 0.53 | 1.71 |
| 400 | 0.74 | 0.91 |
| 500 | 0.84 | 0.47 |
| 599 | 0.88 | 0.10 |

Smooth, essentially monotonic convergence -- clear evidence PPO/GAE learned
a working search-then-approach strategy entirely from reward shaping, not a
hand-coded fallback, closing the "ideally learned" part of this round's own
brief. Checkpoint saved to `runs/navbench_rl_policy/checkpoint.pt`;
TensorBoard event file at `runs/navbench_rl_policy/tb/`.

### Live verification -- status: blocked on a pre-existing harness issue, number pending

**Live success-rate number: pending -- the coordinator is running
`run_rl_smoke.py` solo (alone on the GPU) to avoid the contention that was
stalling multiple concurrent agents' Isaac Sim processes for 1-2.5 hours
each; this doc will be amended with the real number once that run
completes.**

What's already established from two of my own live attempts (both killed
before NUM_EPISODES=10 completed, both reproducing the *same* failure at the
*same* point with the *unmodified* `sim/inspection_env.py`/`sim/perception.py`
copied byte-for-byte from the primary checkout -- confirmed via `diff`,
nothing in this round's own code is the cause):

- Episodes 0 and 1 run cleanly and deterministically both times (seeds
  `1000`/`1001`): both end `TIMEOUT` (`path_length_m=11.77`/`16.02`,
  `time_to_first_detection_s=6.4`/`12.2` -- i.e. the policy *does* find the
  target's bearing/distance at some point via the real camera, then loses
  track or fails to close the final approach before the 90s budget expires).
  This is at least proof the trained network's search-then-approach behavior
  transfers from the proxy into the real sensor-grounded harness at all, just
  not yet proof of a representative success rate.
- Building episode 2's scene then hits exactly the symptom
  `PLAN_BENCHMARK.md`'s "Known pitfalls" section pre-warned about: "a
  `TypeError: ... has no len()` inside the *next* episode's
  `Go2FlatTerrainPolicy.initialize()` means a sensor object's lifetime got
  cut short somewhere." The two already-documented fixes for this (camera+
  lidar-only `SensorManager` construction; keeping the `RtxCamera`/`Lidar`
  prim wrapper alive, not just the sensor reader) are both already present
  in the copied `sim/perception.py` -- this is a *recurrence*, not a
  regression of either fix. Root cause, diagnosed by reading
  `isaacsim.core.simulation_manager`'s source directly (not guessed): every
  episode spawns its Go2 (+ camera + LiDAR) at a *new*, never-reused prim
  path (required -- a reused path carries over PhysX joint state from
  however the previous episode ended, see `run_episode`'s own docstring), but
  nothing ever removes the *previous* episode's Go2/sensors from the stage.
  `run_f1_smoke.py`'s scripted-expert test only ever ran 3 episodes and
  happened to stay under whatever RTX-sensor-resource threshold triggers the
  instability; this round's 10-episode RL test is the first time this
  specific harness path has been exercised past 3 real camera+LiDAR
  episodes in one process, and it reliably breaks at the 3rd robot+sensor
  set (episode index 2) both times.
- **I attempted one fix** (delete the previous episode's Go2 prim via
  `isaacsim.core.experimental.utils.stage.delete_prim` once the next
  episode's path is chosen) in my own `run_rl_smoke.py` -- plain deletion
  made things *worse* (crashed at episode **1** instead of 2): deleting a
  prim a physics tensor-view shape is still using immediately invalidates
  `SimulationManager`'s cached simulation view
  (`"prim ... was deleted while being used by a shape in a tensor view
  class. The physics.tensors simulationView was invalidated."`), and since
  the timeline is already playing continuously across episodes,
  `run_episode`'s own `timeline.play()` call is a no-op state transition
  that never refires the event that would normally rebuild the view -- the
  next episode's robot then spawns into a permanently-broken one
  (`AssertionError: physics tensor entity is not valid`). Reading
  `SimulationManager`'s source further suggests calling
  `SimulationManager.invalidate_physics()` followed by a *direct*
  `SimulationManager.initialize_physics()` call (bypassing the timeline-event
  path entirely) right after the deletion should rebuild a correct view
  before the next episode's robot spawns -- **but this was not live-verified**
  before the coordinator's stop-all-live-runs request landed (to avoid
  further GPU contention while they run the real verification solo), so
  `run_rl_smoke.py` has been **reverted to the byte-identical original**
  (confirmed via `diff` against the primary checkout) rather than ship a
  theory I couldn't test. Whoever runs this live next should try that
  two-line fix (`invalidate_physics()` + `initialize_physics()` right after
  `delete_prim()`, before the next episode's `locomotion.spawn()`) as the
  concrete next step -- or, more robustly, fix this once inside
  `sim/inspection_env.py::run_episode` itself (e.g. tear down the previous
  call's Go2 at the *top* of the next call) so every approach's smoke test
  benefits, not just the RL one's.
- Net effect on this round's number: the harness-level instability caps how
  many of the 10 requested episodes can actually complete in one process
  right now, independent of policy quality -- it is not evidence against (or
  for) this round's trained policy, which is why the success-rate number is
  marked pending rather than reported from a truncated run.

### Visual demo script

`tests/navbench/manual_smoke/run_rl_visual.py` was written (modeled on
`isaac_unitree_starter/main.py`'s non-headless `SimulationApp({"headless":
False})` pattern + `run_rl_smoke.py`'s harness-driving logic, same agent/
checkpoint, 5 queued episodes) but **not yet live-verified** -- it also needs
the GPU, and per the coordinator's request no further live Isaac Sim runs
were launched from this worktree. Its own docstring is explicit that it
shows the *already-trained* policy's live inference in the real scene, not
training in progress (training happens entirely in the fast proxy, see
above). Recommended verification command once the GPU is free:

```
DISPLAY=:0 timeout 30 /home/deepspace/Dokumente/dettler/isaacsim/python.sh tests/navbench/manual_smoke/run_rl_visual.py
```

(forcibly closing it mid-episode via `timeout` is expected, not a bug -- no
interactive exit-key handling is implemented, matching how this session's
other non-headless verifications were done.)

## Known limitations / things found while building this

- The proxy env's "no inertia" kinematic assumption is the single biggest
  sim-to-sim gap: the frozen Go2 locomotion policy actually has a short lag
  between a commanded velocity and the achieved body velocity, plus the
  10-decision-tick settle period at the start of every real episode (during
  which the agent's action is ignored and zero is commanded instead,
  `sim/inspection_env.py::SETTLE_DECISION_TICKS`) that the proxy env has no
  equivalent of. A policy trained purely in the proxy env has never seen
  that startup transient.
- The proxy env has exactly one target per episode (no same-class
  distractors, no walls/collision) -- it cannot teach the policy anything
  about avoiding obstacles or disambiguating between multiple same-class
  instances, both of which are present in the real F1 room. This is fine for
  this slice's category-goal task (any same-class instance counts as a valid
  stop, per `episodes/goal.py::sample_category_goal`) but would need a
  richer proxy (or real rollouts) before trusting it on tag goals or denser
  layouts.
- `stop` is trained as a 4th continuous PPO action dimension thresholded at
  0 (`>= 0` => STOP), not a separate discrete head -- simple to implement
  and it worked, but it means the policy's "decide to stop" signal shares
  the same Gaussian noise schedule as its velocity commands during training,
  which is a slightly unusual choice worth flagging rather than presenting
  as an obviously-correct design.
- `RLPolicyAgent` tracks its own `_elapsed_s` by incrementing
  `1/decision_hz` every `act()` call, since the interface only ever receives
  `(base_pose, target_pose)`, not a clock -- found live while writing
  `run_rl_smoke.py` that, unlike `ScriptedExpertAgent` (which is fully
  stateless), this agent needed an explicit `reset()` called between
  episodes or the `time_frac` observation feature would carry over elapsed
  time from the previous episode into the next one. `run_rl_smoke.py` calls
  `agent.reset()` at the top of every episode loop iteration; this is a trap
  for any future approach that keeps similar per-episode state and reuses
  one agent instance across a batch of episodes (same multi-episode-reuse
  pattern `run_f1_smoke.py` already uses for the scripted expert, which
  happens to need no reset because it has no state).
