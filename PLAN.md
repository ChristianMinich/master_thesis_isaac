# go2-paradigms completion plan

## Parallel work packages

The phases below are numbered by *dependency* order (0→1→2→3→4→5→6), which is correct
for one worker going through them in sequence, but everything from here on splits into
genuinely independent packages a second (or third) agent/session could pick up right
now without stepping on this one. Grouped by file footprint and GPU need, not by phase
number:

| Package | Covers | Files touched | Needs GPU? | Depends on |
|---|---|---|---|---|
| **A** | Finish C0 (World Model) — Phase 3.2-3.4 | `agents/dreamer_agent.py` only (reads `PPOAgent.alg.storage`, doesn't modify `ppo_agent.py`) | Yes (training) | `modules/rssm.py` (done), PPOAgent (done) |
| **B** | A3: PPO + CENet estimator — Phase 6.3 | `modules/cenet.py` (new), `agents/ppo_estimator_agent.py` | Yes (training) | PPOAgent's construction pattern (done, reused not modified) |
| **C** | A4: PPO + symmetry augmentation — Phase 6.4 | A new standalone module (e.g. `modules/symmetry.py`) + a new training script, deliberately NOT edits to `ppo_agent.py`/`train_ppo.py` in place, to avoid colliding with A/B | Yes (training, lightweight) | PPOAgent (done, reused not modified) |
| **D** | Statistical rigor infrastructure — Phase 4.2-4.3 | `analysis/aggregate.py`, `analysis/report.py` | **No** — buildable and testable against synthetic/mock per-seed data now; wire in real multi-seed results once they exist | `eval/schema.py`'s shape only (done) |
| **E** | Environment scaffolding & tooling — Phase 6.1-6.2 | `ENVIRONMENT.lock.md`, `scripts/train.py`, `scripts/run_matrix.py`, `scripts/freeze_env.py` | Mostly no | Nothing blocking — can start immediately |
| **F** | VLA arms — Phase 5 | `agents/vla_agent.py` + a *separate* Isaac Lab 1.1.0 conda env entirely outside this repo's env | Yes, but a different Isaac Sim instance | Nothing in this repo — genuinely isolated, lowest priority per spec's own build order |

**The real constraint isn't files, it's the one GPU.** Packages A, B, C, and F all want
to train something on the same RTX 5090 (already carrying ~8.5GB from an unrelated
process). Two concurrent lightweight training jobs (the scale used in this session —
256-1024 envs) is probably fine; three or more risks OOM or PhysX-instance contention.
**D and E need no GPU at all and can run alongside anything.** Recommended pairing for
two parallel workers right now: one takes **A** (already in progress, has the most
context loaded), the other takes **D** or **E** (zero GPU contention, completely
orthogonal files) rather than B/C/F competing for the same card at the same time.


Tracks what's left to actually compare RL / World Model / VLA on Go2 obstacle
handling, per the readiness audit run against `src/go2_paradigms` (see git history /
session notes for the audit itself). Ordered by dependency, not by arm — you cannot
run statistics before training runs exist, and you cannot train B0/C0 before their
agents exist.

**How to use this file**: each subtask has a checkbox. Check it off when done, add a
one-line note with the evidence (a file path, a test that passes, a run's output dir).
Do not check something off because it was attempted — only when it actually works,
verified the same way the rest of this project has been (run it against the real
installed isaaclab via `<isaacsim>/python.sh`, don't trust it from reading the code).

---

## Phase 0 — Go/No-Go Gate (blocks everything else)

Spec's own build order puts this second, before any other arm is worth building: if
blind ≈ scan on this terrain, the obstacles are too easy and every downstream
comparison is noise.

- [x] 0.1 A0 (scan) trained — 500 iterations, 1 seed. `/tmp/go2_paradigms_train_a0/a0_final.pt`
- [x] 0.2 Train A1 (blind) to the same budget/seed as A0 — generalized `train_a0.py` into `tests/go2_paradigms/manual_smoke/train_ppo.py <arm_id> <obs_group> ...`. `/tmp/go2_paradigms_train_a1/a1_final.pt`
- [x] 0.3 Compared via the real eval harness (Phase 1), `in_distribution` suite, 256 envs × 1000 steps, both pinned to `max_init_terrain_level=0` (the difficulty both actually converged to): `tests/go2_paradigms/manual_smoke/evaluate_ppo.py`
- [x] 0.4 **Decision: GATE PASSES.** A0 (scan) beats A1 (blind) by a wide, meaningful margin on the metrics that matter for this gate:

  | metric | A0 (scan) | A1 (blind) |
  |---|---|---|
  | success_rate | **0.533** | 0.243 |
  | mean_terrain_level | **0.716** | 0.550 |
  | falls_per_km | **68.3** | 148.4 (2.2× worse) |
  | cost_of_transport | 702.6 | **618.0** (A1 more efficient, expected — less capable but cheaper) |

  Note: raw training-time `mean_reward_per_step` looked deceptively similar between the
  two (0.0018 vs 0.0013) — that number blends tracking/regularization/safety into one
  washed-out scalar. The schema-validated success_rate/falls_per_km split is what
  actually surfaces the gap. **Lesson for later phases: don't gate decisions on
  reward-per-step alone, always pull it through the eval harness.** Safe to proceed to
  Phase 2+ without bumping terrain difficulty.

## Phase 1 — Eval Harness Foundation

Nothing after this phase should need another one-off metrics script. Pure Python +
isaaclab reads from the existing env — no new training required, cheapest phase to
finish first.

- [x] 1.1 `src/go2_paradigms/eval/schema.py` — frozen `METRIC_SCHEMA` (20 keys) + `validate()`. Live-tested: accepts a valid dict, rejects missing key, rejects extra key.
- [x] 1.2 `src/go2_paradigms/eval/probes.py` — `SuccessAndTerrainProbe`, `DistanceProbe`, `VelocityTrackingProbe`, `SafetyProbe`, `EfficiencyProbe`, `SmoothnessProbe` (15 of 20 schema keys — the other 5 are agent/training-history properties a probe structurally can't touch, see the module's own docstring). Found and fixed a real per-m vs per-s unit bug in `SafetyProbe` during review (foot_collisions_per_m and falls_per_km were accidentally time-normalized, not distance-normalized) — fixed before it was ever load-bearing.
- [x] 1.3 `src/go2_paradigms/eval/harness.py` — `run_eval(agent, env, raw_env, obs_group, num_steps)`, only touches `Agent` structurally (`.act()`, `.param_count`), times inference latency itself, validates the assembled dict against schema before returning. Live-tested end to end with a zero-action stub agent — all 20 keys present, correctly typed, `validate()` passes.
- [x] 1.4 `src/go2_paradigms/eval/suites.py` — `in_distribution` (TRAIN_TERRAINS, seed 900001) and `held_out_geometry` (EVAL_TERRAINS_HELDOUT, seed 900002). Live-tested: both build with the correct, distinct terrain-generator seeds.
- [x] 1.5 `tests/go2_paradigms/manual_smoke/evaluate_ppo.py` built on the harness, superseding `evaluate_a0.py` for anything obs_group-generic (kept `evaluate_a0.py` as-is as the known-good comparison point, per this task's own instruction). Used for the Phase 0.3 A0-vs-A1 comparison above.
- [x] 1.6 pytest coverage: `tests/go2_paradigms/test_eval_schema.py` (4 pure-python tests) + `test_eval_suites_have_distinct_terrain_seeds` in `test_env_isaaclab.py`. Full suite: 29/29 passing (was 24/24 before this phase).

## Phase 2 — B0: FastTD3 (spec's own "cheapest real integration")

- [x] 2.1 Vendored `younggyoseo/FastTD3` into `third_party/FastTD3` (MIT license confirmed). Pinned commit `229ed59bbf43ea2f7a2d5d90d1076314839944d7` (2026-05-15).
- [x] 2.2 **Decision, not a straight "point at it":** FastTD3's own `IsaacLabEnv` wrapper assumes it owns `AppLauncher` and hardcodes observation dict keys to literal `"policy"`/`"critic"` from a `gym.make(task_name)`-registered task — incompatible with this project's named obs groups and externally-driven Agent contract (same reasoning PPOAgent used to bypass `OnPolicyRunner`). Instead, `agents/fasttd3_agent.py` wraps FastTD3's own `Actor`/`Critic`/`SimpleReplayBuffer` classes directly, reading `policy_scan`/`critic` dims straight off the already-working env — no env-side changes needed at all.
- [x] 2.3 `agents/fasttd3_agent.py` built for real: `act`/`observe_transition`/`update` transcribed from `fast_td3/train.py`'s `update_main`/`update_pol`/`soft_update` (distributional double-Q critic, delayed policy updates, Polyak target) — read directly from the vendored source, not guessed.
- [x] 2.4 Live-tested end to end (`tests/go2_paradigms/manual_smoke/smoke_fasttd3_agent.py`): construct, `assert_deployable`, deterministic + stochastic `act()`, a real 20-step rollout with `update()` producing decreasing `qf_loss` after `learning_starts`, save/load (weights verified to actually change), ONNX export (validated with `onnx.checker`). Found and fixed one real bug (`discount` needed to be a tensor, not a bare float, for `Critic.projection()`). Full pytest suite: 27/27 (net -2 from moving FastTD3Agent out of the now-inapplicable no-arg stub tests into this live smoke test, +0 elsewhere).
- [x] 2.5 Trained B0 for 12,000 env-steps × 256 envs (3.07M total transitions — fewer
  than A0/A1's 12.29M, deliberately: off-policy doesn't need the same env-step budget
  as on-policy, that's the point of the arm). Replay buffer sized to 2000/env (FastTD3's
  own default of 1024×50/env would have allocated several hundred GB at this project's
  682/263-dim observation sizes — noted in `train_fasttd3.py`'s own docstring, not a
  bug). `qf_loss` dropped 9.1 → 1.2 over the run; mean episode length reached ~1000
  steps (full episode survival) by the end. `/tmp/go2_paradigms_train_b0/b0_final.pt`
- [x] 2.6 Evaluated through the Phase 1 harness (`evaluate_fasttd3.py`, same
  `in_distribution` suite, same `max_init_terrain_level=0` pin as A0/A1). **B0 beats
  both PPO arms on every safety/task metric, using fewer total environment samples:**

  | metric | A0 (PPO, scan) | A1 (PPO, blind) | B0 (FastTD3, scan) |
  |---|---|---|---|
  | success_rate | 0.533 | 0.243 | **0.856** |
  | mean_terrain_level | 0.716 | 0.550 | **0.914** |
  | falls_per_km | 68.3 | 148.4 | **17.3** |
  | cost_of_transport | 702.6 | 618.0 | **439.9** |
  | stumbles_per_s | 0.021 | 0.016 | 0.189 (worse — see note) |
  | inference_latency_ms_mean | 0.231 | 0.232 | 0.212 |
  | param_count | 515,480 | 419,736 | 515,468 |

  **Read carefully, not as "B0 wins outright":** B0 stumbles ~9× more often per second
  than either PPO arm, yet still falls far less — its gait appears to *recover* from
  stumbles rather than avoid them, which is a materially different failure mode than
  either PPO arm's, not just "better at everything." This is exactly the kind of
  per-metric texture the frozen schema exists to surface instead of collapsing into one
  ranking number. Also not yet a matched-budget comparison in the sense §8.3 cares
  about (different total env-steps, different wall-clock, no GPU-hours logged either
  side) — Phase 4's statistical rigor pass is where that gets made rigorous, this is a
  first real signal, not the final word.

## Phase 3 — C0: World Model, via spec's own suggested shortcut

Spec §11 explicitly prefers this over a full Dreamer port: "implement the RSSM as a
module inside `rsl_rl` and train it alongside PPO... This is the world-model variant
most likely to actually win, and it avoids all framework bridging."

- [x] 3.1 `src/go2_paradigms/modules/rssm.py` — deterministic GRU(256) + stochastic 32×32 categorical latent (straight-through Gumbel-softmax, DreamerV3 "unimix" floor), decoder/reward(symlog two-hot)/continue heads, per §6. Live-tested pure-python (no isaaclab needed): gradients flow into every submodule, symlog/symexp round-trips, eval-mode (argmax) is deterministic across repeated calls.
- [x] 3.2 `src/go2_paradigms/agents/dreamer_agent.py` — `DreamerAgent(PPOAgent)`, not a bespoke `aux_loss` flag inside `ppo_agent.py` as originally sketched: subclasses `PPOAgent` unmodified and overrides `update()` to first run one RSSM gradient step off `self.alg.storage.observations[wm_obs_group]` (the full multi-group TensorDict rsl_rl's `RolloutStorage` already retains across the whole rollout — confirmed by reading `RolloutStorage.__init__` directly, so zero changes needed to `ppo_agent.py`), then delegate to `super().update()` for PPO's own step. Reconstruction target is `wm_encoder` (P + height_scan, no privileged block, per §0 rule 2). Registered `@AGENTS.register("dreamer")`. Own docstring carries an explicit "Honest scope note": RSSM features do **not** yet feed into the actor's input this pass — genuine auxiliary predictor trained on real rollout data, but closing the loop (routing `[deter,stoch]` into the actor) is separate future work, not done here.
- [x] 3.3 Live-verified end to end (`tests/go2_paradigms/manual_smoke/smoke_dreamer_agent.py`, real installed isaaclab/rsl_rl, 64 envs on GPU): construction (`param_count=515480`, `rssm` param count `2687720`), `assert_deployable` passes (`deployed_input_terms` = the 7 non-privileged P+scan terms, no `base_lin_vel`/forbidden keys). Ran 30 real update() iterations (raised from an initial 6, which was too few gradient steps against a moving target — PPO's own actor changes what the rollout visits every iteration): `wm_reward_loss` 5.56→1.24, `wm_continue_loss` 0.67→0.038, `wm_recon_loss` net-decreased 0.142→0.10 (asserted `wm_recon_loss[-1] < wm_recon_loss[0]`, not eyeballed) despite an initial rise before falling. `wm_kl_loss` pinned at exactly 32.0 (= 32 categoricals × `kl_free_bits=1.0` floor) for most of training — the free-bits clamp is essentially always active at this setting; not a bug, but worth revisiting if it matters once 3.4/an actor-input hookup happens. Save/load round-trip confirmed to actually change RSSM weights (`torch.equal` check, not assumed). `env-steps` logged implicitly via the 24-steps × 30-iters × 64-envs rollout; **wall-clock/GPU-hours not yet logged separately** — deferred to 3.4's real training run, not this smoke-scale verification.
- [x] 3.4 Trained C0 for exactly A0's budget (`tests/go2_paradigms/manual_smoke/train_dreamer.py`: 1024 envs × 500 iterations × 24 steps/env = 12,288,000 env-steps, same seed=42, same `policy_scan` obs group) and logged env-steps/wall-clock/GPU-hours as three separate columns per iteration in `progress.jsonl` (§13 — never collapsed into one number). `/tmp/go2_paradigms_train_c0/c0_final.pt`.

  **Axis 1 — env-steps: identical by construction** (both 12.288M) — matched budget, not a variable being compared here.

  **Axis 2/3 — wall-clock / GPU-hours:** C0's auxiliary RSSM (2.69M params, trained every iteration on the full 24-step rollout sequence) added only **~3% wall-clock overhead** over A0 — 606.8s vs A0's 588.6s (10.1 vs 9.8 min) for the identical env-step budget. Env-stepping/physics dominates wall-clock in this sim; the extra RSSM gradient step is cheap by comparison. GPU-hours scale identically (single-GPU, no parallelism difference between arms).

  **Raw training curve read (misleading on its own — see below):** at the final iteration, C0 actually shows a *better* mean_reward_per_step than A0 (+0.0051 vs +0.0020, 2.5×) despite a shorter mean_episode_length (321 vs 449 steps) — both arms follow the identical curriculum-demotion trajectory (initial terrain_level ~4.95 → demoted to 0.000 by ~iteration 100-200 as neither survives the harder terrain early on, then recovers on the easy level).

  **Real comparison, through the Phase 1 eval harness** (`evaluate_dreamer.py`, same `in_distribution` suite / `max_init_terrain_level=0` pin as A0/A1/B0 — `/tmp/go2_paradigms_eval/c0_in_distribution.json`):

  | metric | A0 (PPO, scan) | C0 (PPO+RSSM aux, scan) |
  |---|---|---|
  | success_rate | **0.533** | 0.283 (worse) |
  | mean_terrain_level | **0.716** | 0.577 |
  | falls_per_km | **68.3** | 144.0 (2.1× worse) |
  | cost_of_transport | 702.6 | **621.3** (better) |
  | stumbles_per_s | 0.021 | **0.007** (better, 3× fewer) |
  | inference_latency_ms_mean | 0.231 | **0.216** |
  | param_count (actor, deployed) | 515,480 | 515,480 (identical — RSSM isn't in the deployed actor this pass) |

  **Read carefully, exactly the Phase 0.4 lesson repeating:** C0's raw training-time reward-per-step looked *better* than A0's, but the schema-validated eval harness shows it actually performs *worse* on success_rate and falls_per_km at matched budget — a single-seed result, not yet Phase 4's statistically rigorous comparison, but a real, honest first signal that the auxiliary world-model objective (as implemented this pass, §14 prediction #2's literal test) did not translate into better task performance here. This is plausibly explained by the module's own documented "honest scope note": the RSSM's `[deter, stoch]` features are trained but never fed into the actor's input — so C0's actor is architecturally identical to A0's, just trained with less of its gradient-update wall-clock budget spent purely on the policy (some of each iteration's compute now also serves the auxiliary RSSM loss, though see above — the overhead was small, ~3%). Closing that loop (routing RSSM features into the actor, the deferred future work flagged in Phase 3.2) is the natural next experiment before drawing a firm conclusion about the world-model paradigm itself — this result characterizes the *specific bolted-on-auxiliary* variant built this pass, not world models as a class.

## Phase 4 — Statistical Rigor

Blocked on Phases 0–3 producing more than one seed of anything.

- [ ] 4.1 **IN PROGRESS as of 2026-08-30 13:59 (restarted clean — do not launch another training job on this GPU until this finishes or is confirmed stopped).** Re-running A0, A1, B0, C0 at 5 seeds each via `scripts/run_matrix.py --arms A0,A1,B0,C0 --seeds 0,1,2,3,4 --num-envs 1024 --num-iterations 2500 --num-env-steps 60000 --out-root /tmp/go2_paradigms_phase4_matrix` (log: `/tmp/go2_paradigms_phase4_matrix_log.txt`, PID tree rooted at the `run_matrix.py` process, launched by this session). **Note on the restart:** an earlier launch (2026-08-29 23:14) was manually stopped mid-run at the user's request (GPU-usage check while debugging non-headless visualization, unrelated to this matrix's own correctness) after completing only A0 seed 0; that partial output directory was deleted and this is a full clean restart of all 20 runs, not a resume.

  **Budget, and why it's not Spec.md §10's literal numbers:** §10's real run-matrix specifies 1.5e9 env-steps for A0/A1/B0 at 4096 (A0/A1) or 1024 (B0) envs — at this session's measured throughput (~21k env-steps/s at 1024 envs), that alone is several hours *per seed*, ×5 seeds, ×3 arms, likely 1-2+ days total and untested at 4096 envs (real OOM/PhysX-instance risk, never tried this session). Decided with the user to use a **deliberately smaller, internally-consistent "practical" budget instead**: 1024 envs for all 4 arms (not 4096), 2500 iterations for the PPO/Dreamer arms (≈61.4M env-steps each, ~49-51 min/seed) and 60,000 env-steps for FastTD3 (≈61.4M transitions at 1024 envs, ~68 min/seed, extrapolated from a 256-env measurement — genuinely less certain than the PPO-side numbers). Matched across arms for a fair comparison, ~121× the original 500-iteration pilot's budget, but still ~24× smaller than Spec.md's literal 1.5e9-step number. **Estimated total: ~18 hours sequential on the one GPU.** Not yet the literal spec budget — flag this honestly in any final write-up, and revisit Phase 4.1 at full spec scale later if the thesis needs it.

  `scripts/train.py` gained a third `--algo dreamer` path (previously only `ppo`/`fasttd3`) to make this possible — mirrors `train_ppo()`'s loop exactly, adds the `wm_*` log fields, and now also writes `num_gradient_updates` into `metadata.json` (previously missing, flagged as needed by Package D's Phase 4.2/4.3 entry above). `run_matrix.py`'s `RUN_MATRIX["C0"]` entry updated to drop its now-stale "blocked" reason (DreamerAgent has been real since Phase 3.2) and match the 1024-env config Phase 3.4 actually validated. Both changes smoke-tested live (`--arm C0 --algo dreamer --num-iterations 2 --num-envs 64`) before launching the real matrix.

  **While the matrix trains (no GPU needed for this part): built the real-data reporting pipeline Package D's Phase 4.2/4.3 entry flagged as still open** ("wiring real `SampleEfficiencyLog` from `progress.jsonl`... and real `ArmTrainingMeta`"). Also retrofitted `train_ppo()`/`train_fasttd3()` in `scripts/train.py` with the same `env_steps_cumulative`/`wall_clock_s_cumulative`/`gpu_hours_cumulative` fields `train_dreamer()` already had, for schema consistency across all 3 loops (safe to edit live — already-running subprocesses keep whatever code they loaded at launch; only *later* arm/seed launches in the sequential matrix pick up the new fields, so exactly one run in this matrix, A0 seed 0, keeps the old schema — handled, not just ignored, see below).
  - `scripts/evaluate_matrix.py` (new): walks a `run_matrix.py` output tree, reads each run's `metadata.json` to reconstruct the right `Agent` subclass + obs_group (never guessed from the directory name), evaluates every checkpoint through the Phase 1 harness (`in_distribution` suite, same `max_init_terrain_level=0` pin as every prior comparison), writes `<arm>_in_distribution_seed<N>.json` — exactly the filename glob `analysis.report.discover_arm_seed_files` already expects. Not run yet (GPU is busy with the matrix) — syntax-checked only; real use is the next step once training finishes.
  - `scripts/aggregate_phase4.py` (new): loads real `metadata.json` -> `ArmTrainingMeta` (asserting seeds of the same arm agree on algo/num_envs/num_gradient_updates, not silently averaging a config mismatch away) and real `progress.jsonl` -> `SampleEfficiencyLog` (score = `mean_reward_per_step`, the one field name every training loop shares), then calls `report.generate_report` unchanged. The `progress.jsonl` loader handles both schemas: reads the new `*_cumulative` fields directly when present, or reconstructs them exactly for ppo/dreamer's old schema (a running cumsum of `iter_time_s` plus `(iteration+1)*num_envs*24` — exact, not approximate) for FastTD3's *old* schema specifically (not exercised by this matrix, since B0 hadn't launched yet when the schema was retrofitted) it falls back to an approximation, flagged as such in the docstring, not asserted as exact.
  - Verified for real, not just written: unit-tested `load_metadata`/`load_sample_efficiency_log` directly against A0 seed 0's live, currently-growing `metadata.json`/`progress.jsonl` (real numbers came back correct — env_steps monotonically increasing in exact `1024*24` steps, wall-clock cumulative and consistent with the run's actual elapsed time). Built a synthetic run-matrix-shaped tree (2 arms x 3 seeds, real directory layout) and ran the full `evaluate_matrix.py`-output -> `aggregate_phase4.py` -> `report.generate_report` pipeline end to end — produced a real metric table, capacity table, and all 6 PNGs (3 performance profiles + 3 independent sample-efficiency axes), each checked non-trivial (>1KB, not blank). New `tests/go2_paradigms/test_aggregate_phase4.py` (6 tests, covering both progress.jsonl schema branches, the metadata-disagreement error path, and the full pipeline) — full analysis suite now 24/24 passing under `.venv-analysis` (18 from Package D's `test_analysis.py` + these 6).
  - **Net effect: once `run_matrix.py` finishes, producing the final report is just `evaluate_matrix.py` then `aggregate_phase4.py` — no further glue code needed.**
- [x] 4.2 `src/go2_paradigms/analysis/aggregate.py` — `rliable` IQM + stratified bootstrap CIs (§13 — explicitly NOT mean±std). `compute_iqm_with_ci(score_dict, ...)` wraps `rliable.library.get_interval_estimates` with `metrics.aggregate_iqm`; `aggregate_all_metrics(arm_runs, ...)` runs it over every flattened `METRIC_SCHEMA` key (`flatten_run` expands the two `[flat, on_obstacle]`-valued keys, `lin_vel_mae`/`ang_vel_mae`, into 4 scalars — 22 metrics total) for every arm in one call, marking a metric `available=False` instead of crashing only when it's NaN across *every* seed of *every* arm (today: `env_steps_to_80pct`/`wall_clock_hours`/`gpu_hours`, not yet backfilled from training metadata) — a *partial* NaN still raises, since that's real missing data, not an unimplemented metric. Also added `compute_performance_profile` (rliable's `create_performance_profile`, with `orient_for_profile` flipping lower-is-better metrics so tau still reads worse→better) and `compute_sample_efficiency_curve` (rliable's per-frame-IQM pattern), both consumed by `report.py`.
- [x] 4.3 `src/go2_paradigms/analysis/report.py` — `build_metric_table` (arms × all 22 flattened schema keys, IQM+CI per cell, markdown+JSON), `compute_three_axis_sample_efficiency`/`plot_sample_efficiency_curves` (env_steps, wall_clock_hours, gpu_hours as three fully independent computations and three separate PNGs — never averaged or combined into one curve, incl. `align_to_common_frames` to interpolate mismatched per-seed checkpoint grids onto a shared axis via `np.interp`), `build_performance_profiles` (PNG + JSON per metric, defaults to success_rate/falls_per_km/cost_of_transport), and `build_capacity_table` (param_count from the schema, cross-seed-consistency-checked; update-to-data ratio from an explicit `ArmTrainingMeta{num_env_steps, num_gradient_updates}` input, since neither field is or should be in the frozen eval schema — §8.1's schema is eval-only, no training internals). `generate_report(suite, arm_runs, out_dir, ...)` orchestrates all of the above per suite.

  **Verification (live, not just imported):** `tests/go2_paradigms/test_analysis.py`, 18 pytest tests, all passing under `.venv-analysis/bin/python3` — `compute_iqm_with_ci` demonstrably separates two clearly-different populations with non-overlapping CIs (the actual point of §13's requirement); `min_seeds`/partial-NaN/schema-violation/param-count-mismatch each verified to raise; `align_to_common_frames` verified against seeds on deliberately *different* checkpoint grids; `generate_report` verified end-to-end (`test_generate_report_writes_every_artifact`) to produce real, non-empty markdown + JSON + PNG files (rliable-rendered figures with legends, checked to be >1KB, not blank canvases). Also ran the full pipeline by hand against this session's 3 real single-seed eval JSONs (`/tmp/go2_paradigms_eval/{a0,a1,b0}_in_distribution.json`) inflated to 5 synthetic seeds each via `tests/go2_paradigms/manual_smoke/gen_synthetic_seeds.py` (±5% Gaussian noise per metric, `.SYNTHETIC.json` suffix, own directory `/tmp/go2_paradigms_eval_synthetic/`, NaN training-history fields deliberately left NaN rather than fabricated) — produced a full metric table + 3 performance-profile PNGs + (with hand-fabricated `SampleEfficiencyLog`/`ArmTrainingMeta` inputs) all 3 sample-efficiency-axis PNGs and a populated capacity table, all internally consistent (e.g. b0's `falls_per_km` performance-profile mass stays at 1.0 out to far higher oriented thresholds than a0/a1, matching Phase 2.6's real finding that B0 falls far less often). **Caveat, stated plainly: every multi-seed number this pass ever printed is synthetic (labeled `.SYNTHETIC.json`, generated, never claimed as a real result anywhere in this repo) — it proves the aggregate.py/report.py code path is correct, not that 5 real seeds of training exist yet. That's Phase 4.1, still open and out of this package's scope.**

  **Two real environment bugs found and fixed, both in `rliable`'s own dependency `arch`, neither obvious from `pip install rliable` alone:**
  1. `arch>=7` calls `pandas.util._decorators.deprecate_kwarg` with the pre-pandas-3 signature — under pandas≥3 this raises `TypeError: deprecate_kwarg() missing 1 required positional argument: 'new_arg_name'` at `from rliable import library`, before any of this package's code runs. Fix: pin `pandas<3`.
  2. `arch>=8` tightened its own bootstrap kwarg type-checking to reject anything that isn't an ndarray/DataFrame/Series — but rliable's `StratifiedBootstrap.__init__` unconditionally forwards `random_state=<None or RandomState>` as a kwarg, so `arch>=8` raises `TypeError: Only NumPy arrays and pandas DataFrames and Series are supported in keyword arguments` on **every** call into `get_interval_estimates`/`create_performance_profile`, regardless of what's passed in. A plain `import rliable` does not surface this — only calling it does. Fix: pin `arch<8` too.

  Both pins are satisfied by this repo's pre-existing `.venv-analysis/` (repo root; python 3.11.15, numpy 2.4.6, pandas 2.3.3, scipy 1.17.1, arch 7.2.0, rliable 1.2.0) — **use `.venv-analysis/bin/python3` for anything in `analysis/`**, not the bare system `python3` (no numpy installed at all) and not `<isaacsim>/python.sh` (isaaclab's own, unrelated dependency set).

  **Flagging, not fixing (out of this package's file scope — shared environment, not a repo file):** `<isaacsim>/python.sh` already has `rliable` installed with `arch==8.0.0` + pandas 3.0.3 — i.e. broken by bug #2 above; confirmed live (`agg.compute_iqm_with_ci` raises the exact predicted `TypeError` there). Separately, and unrelated to rliable/arch entirely, pytest itself currently cannot even collect *any* test file through `<isaacsim>/python.sh` — its `hydra` pytest11 plugin entry point fails at import (`ModuleNotFoundError: No module named 'yaml'` inside `omegaconf._utils`, despite a bare `import yaml` succeeding standalone in the same interpreter — some plugin-loading-path oddity, not investigated further, out of scope). Neither of these was touched, since `<isaacsim>/python.sh` and its packages are shared with concurrent GPU-training agents and out of this package's `analysis/`-only scope — noting them here for whoever owns Phase 6 environment scaffolding next. `tests/go2_paradigms/test_analysis.py` defends against the first issue itself: a module-level probe (`_rliable_bootstrap_actually_works()`, an actual call, not just `import rliable`) skips the whole file with a clear message if rliable's bootstrap doesn't really work in whatever interpreter runs it, so a future "full pytest suite" run under a broken interpreter reports a skip, not a false regression.

## Phase 5 — VLA Arms (last, by design — different axis, different environment)

- [ ] 5.1 D0: separate conda env + Isaac Lab 1.1.0 checkout for NaVILA-Bench (cannot share this project's env at all — do not attempt to unify, per §11)
- [ ] 5.2 D1: vendor `huggingface/lerobot` SmolVLA, assemble a fixed demo set for behavior cloning
- [ ] 5.3 D2: oracle-commands baseline — eval-only, privileged, never goes through `assert_deployable` (it's not meant to be deployable)
- [ ] 5.4 Wire D0/D1/D2 through the Phase 1 harness for instruction-generalization metrics once it exists

## Phase 6 — Scaffolding that doesn't block anything but should exist

- [x] 6.1 Pin Isaac Lab + rsl_rl commit hashes actually in use; generate `ENVIRONMENT.lock.md` (§2) — high value given how many pinned-version API surprises this session found. `scripts/freeze_env.py` (repo-root `scripts/`, per SPEC.md §3's layout and this task's own scope-boundary note — not `src/go2_paradigms/scripts/`) reuses `src/navbench/runtime/provenance.py`'s git-commit + defensive-module-probe pattern; Isaac Sim's version specifically falls back to reading the install root's `VERSION` file, since `isaacsim.core.version.get_version()` requires a booted Kit app and raises a bare `ModuleNotFoundError` under `python.sh -c` otherwise (confirmed empirically). Run live via `PYTHONPATH=src /home/deepspace/Dokumente/dettler/isaacsim/python.sh scripts/freeze_env.py`; generated `ENVIRONMENT.lock.md` at repo root with real values: Isaac Sim `6.0.0-rc.59+release.41464.5f2772bc.gl`, Isaac Lab `6.1.5` (commit `1a88953ca1cd`, clean tree), rsl-rl-lib `5.0.1`, FastTD3 vendor commit `229ed59bbf43`, PyTorch `2.10.0+cu128` / CUDA 12.8, Python `3.12.13` (via python.sh, not system python3), GPU `NVIDIA GeForce RTX 5090`.
- [x] 6.2 `scripts/train.py` / `scripts/run_matrix.py` for the full 12-config × 5-seed matrix, superseding the one-off `tests/go2_paradigms/manual_smoke/train_a0.py`. `scripts/train.py` generalizes `tests/go2_paradigms/manual_smoke/train_ppo.py` and `train_fasttd3.py` (kept read-only, per task scope) into one `--arm/--algo/--obs-group/--num-envs/...` CLI dispatching to the same two live-tested loops (transcribed near-verbatim, including their real found-bugs: PPO's self-tracked `steps_since_reset`, FastTD3's tensor `discount`), plus a lightweight `metadata.json` per run (arm/algo/obs_group/seed/commits, SPEC.md §9). Live-verified twice: `--arm A1 --algo ppo --obs-group policy_blind --num-iterations 3 --num-envs 64` and `--arm B0 --algo fasttd3 --obs-group policy_scan --num-env-steps 30 --num-envs 64 --buffer-size-per-env 200` both ran end to end (`/tmp/go2_paradigms_train_smoketest_a1`, `_b0`), producing the same `<arm>_final.pt` + `progress.jsonl` shape as the manual_smoke originals, B0's `qf_loss` decreasing run-over-run as expected. `scripts/run_matrix.py` holds SPEC.md §10's full run-matrix table and shells out to `train.py` per (arm, seed) sequentially (never concurrently — PLAN.md's own "one GPU" constraint); only A0/A1/A2/B0 are currently dispatchable (real, non-stub `Agent` classes), every other row (A0-real, A3, A4, C0, C1, D0-D2) prints a specific skip reason tied to the blocking PLAN.md phase and is skipped, not crashed on. Live-verified: `--arms all --seeds 0,1 --dry-run` printed the correct 8 launch commands + 8 skips with correct reasons; `--arms A1,B0 --seeds 0 --smoke` actually launched both as real subprocesses end to end, producing `a1_seed0/` and `b0_seed0/` each with checkpoint + metadata + progress files (`/tmp/go2_paradigms_run_matrix_smoketest`).
- [x] 6.3 A3 (PPO + CENet): `modules/cenet.py` (β-VAE, history → latent z(16) + estimated base_lin_vel(3)) and `agents/ppo_estimator_agent.py` built and live-verified end to end — see Package B session log entry below.
- [x] 6.4 A4 (PPO + symmetry augmentation): `src/go2_paradigms/modules/symmetry.py`'s
  `compute_symmetric_states` -- discovered that the installed `rsl_rl`/`isaaclab_rl.rsl_rl`
  already ships a first-class `RslRlSymmetryCfg`/`PPO.symmetry` mechanism (`mittal2024symmetry`,
  the exact paper this run-matrix row is named after), so this needed no bespoke PPO
  variant at all -- just a Go2-specific `data_augmentation_func` (4-way left-right/
  front-back/diagonal augmentation, same structure as Isaac Lab's own shipped ANYmal
  reference implementation) attached to `agent.alg.symmetry` *after* `PPOAgent`
  construction in a new standalone script, `tests/go2_paradigms/manual_smoke/
  train_ppo_symmetry.py` -- zero edits to `ppo_agent.py`/`train_ppo.py`, per this
  package's own no-collision instruction. Joint permutation/sign tables and the
  height-scan grid-flip axes were derived from the live-verified Go2 joint order
  (`FL,FR,RL,RR` per hip/thigh/calf block -- confirmed against the real installed
  `UNITREE_GO2_CFG` and `policy_scan`'s actual term/dim layout, not assumed) and the
  hip left/right sign asymmetry baked into `UNITREE_GO2_CFG.init_state.joint_pos`
  (`.*L_hip_joint: 0.1` vs `.*R_hip_joint: -0.1`). Live-tested end to end against the
  real env (`tests/go2_paradigms/manual_smoke/smoke_symmetry.py`): shape checks,
  left-right/front-back involution, diagonal = front-back(left-right(x)) commutativity,
  non-trivial-transform sanity, and the untouched-critic-key behavior (matches Isaac
  Lab's own ANYmal reference, which also only mirrors the actor's obs group). Then ran
  a real 3-iteration/64-env training smoke (`train_ppo_symmetry.py`) end to end through
  `PPO.update()` -- `symmetry_loss` logged (0.037 -> 0.008 over 3 iterations), checkpoint
  saved to `/tmp/go2_paradigms_train_a4_smoke/a4_final.pt`. A full-budget A4 training
  run (matched to A0's iteration count for a real comparison) is still open.

---

## Session log

- 2026-08-29: Plan created. Phase 0.1 (A0, 500 iters, 1 seed) already done prior to this
  plan existing. Starting Phase 0.2 + Phase 1 next.
- 2026-08-29 (same session, continued): **Phase 0 and Phase 1 complete.**
  - Generalized `train_a0.py` → `train_ppo.py` (arm_id/obs_group args), trained A1
    (blind) to the same 500-iter/1-seed budget as A0.
  - Built the full eval harness: `eval/schema.py`, `eval/probes.py` (6 probe classes,
    15/20 schema keys), `eval/harness.py`, `eval/suites.py` (in_distribution,
    held_out_geometry). All live-tested against the real installed isaaclab, not just
    imported — see `tests/go2_paradigms/manual_smoke/smoke_eval_harness.py`.
  - Ran the actual go/no-go gate through the new harness: **A0 (scan) beats A1
    (blind)** on success_rate (0.533 vs 0.243) and falls_per_km (68.3 vs 148.4, 2.2×
    worse) — gate passes, terrain is discriminating, safe to proceed. Found this gap
    was invisible in raw training-time reward-per-step (0.0018 vs 0.0013, looked
    deceptively close) — logged as a standing lesson in PLAN.md's Phase 0.4 entry.
  - Full pytest suite: 29/29 passing (was 24/24 at start of this session block).
  - Next up: **Phase 2 (B0 FastTD3)**. Confirmed network access works
    (`git ls-remote` against `younggyoseo/FastTD3` succeeded) — no blocker, just a
    fresh, sizeable chunk of new integration work (vendor + wire native Isaac Lab
    support + a real `agents/fasttd3_agent.py`), same shape of effort as this
    session's PPOAgent work. Paused here to report Phase 0/1 completion rather than
    push straight into it in the same sitting.
- 2026-08-29 (continued): **Phase 2 (B0 FastTD3) complete, all 6 subtasks verified live.**
  Vendored FastTD3 into `third_party/FastTD3`, built `agents/fasttd3_agent.py` around
  its actual `Actor`/`Critic`/`SimpleReplayBuffer` classes (not its `IsaacLabEnv`/
  `train.py`, which assume ownership of the env loop — same reasoning as PPOAgent's own
  OnPolicyRunner bypass), trained B0 for real (12,000 env-steps × 256 envs), and ran it
  through the Phase 1 eval harness against A0/A1. **Result: B0 beats both PPO arms on
  success_rate, terrain progress, falls_per_km, and cost_of_transport, while stumbling
  far more often** — a genuinely different failure-mode profile, not a strict "better
  at everything" win; see Phase 2.6's table for the full breakdown and the caveats on
  why this isn't yet a matched-budget comparison. `test_agents.py` updated to move
  FastTD3Agent out of the now-inapplicable no-arg stub tests into its own live smoke
  test, matching PPOAgent's precedent. Found and fixed one real bug along the way
  (`discount` needed to be a tensor, not a float, in `Critic.projection()`).
  Full pytest suite: 27/27 passing throughout.
  - Next up: **Phase 3 (C0 world model)**, via spec's own suggested shortcut — an RSSM
    auxiliary head bolted onto the existing, proven `PPOAgent` plumbing rather than a
    full Dreamer port. This is new-module work (`modules/rssm.py`) plus a design
    decision on exactly how the aux loss threads into `PPOAgent.update()` — likely the
    single most architecturally uncertain phase so far, worth extra care before
    committing to an approach.
- 2026-08-29 (parallel session, Package E): **Phase 6.1 and 6.2 complete.** Worked
  strictly within `ENVIRONMENT.lock.md`, `scripts/*.py` (new repo-root directory, per
  SPEC.md §3's layout — deliberately not `src/go2_paradigms/scripts/` despite this
  task's own prompt text saying that path, since the task's separately-stated scope
  boundary and SPEC.md §3 both put `scripts/` at the repo root and that's the more
  authoritative, load-bearing instruction) and this PLAN.md section, per this task's
  scope boundary — did not touch `agents/*.py`, `modules/*.py`, or `analysis/*.py`,
  which other concurrent packages (A/B/C/D) own.
  - `scripts/freeze_env.py`: confirmed real installed versions rather than guessing —
    Isaac Lab checkout is clean at commit `1a88953ca1cd246feebb9e33b8d381c2c0b4736d`
    (`6.1.5`), rsl-rl-lib `5.0.1`, FastTD3 vendor commit `229ed59bbf43ea2f7a2d5d90d1076314839944d7`
    (matches PLAN.md Phase 2.1's recorded pin), PyTorch `2.10.0+cu128`, Python `3.12.13`
    via `isaacsim/python.sh`, GPU `NVIDIA GeForce RTX 5090`. Isaac Sim's own version
    needed a fallback path: `isaacsim.core.version.get_version()` requires a booted Kit
    app and threw a bare `ModuleNotFoundError` when actually tried cold — read the
    install root's `VERSION` file instead (`6.0.0-rc.59+release.41464.5f2772bc.gl`),
    confirmed working without needing to boot a full Kit app just for a version string.
    Generated `ENVIRONMENT.lock.md` at the repo root and inspected it — real values
    throughout, no placeholders.
  - `scripts/train.py`: consolidated `train_ppo.py` / `train_fasttd3.py` (left
    untouched, as instructed) into one CLI, preserving both scripts' hard-won bug
    fixes verbatim rather than re-deriving them (PPO's self-tracked
    `steps_since_reset`; FastTD3's `discount` needing to be a tensor). Verified live,
    not just read: a 3-iteration/64-env PPO run (arm A1, blind) and a 30-env-step/
    64-env FastTD3 run (arm B0, scan, 200-cap buffer) both completed end to end with
    the same `<arm>_final.pt` + `progress.jsonl` shape the manual_smoke originals
    produce, B0's `qf_loss` visibly decreasing step-over-step.
  - `scripts/run_matrix.py`: encodes all 12 SPEC.md §10 rows, sequential subprocess
    dispatch to `train.py` (never concurrent — respecting the "one GPU" constraint this
    same PLAN.md file's parallel-work table calls out), with a specific, PLAN.md-phase-
    linked skip reason for every row this repo can't run yet (A0-real is eval-only by
    design; A3 blocked on Phase 6.3's `modules/cenet.py`; A4 blocked on Phase 6.4's
    symmetry-augmentation hook; C0/C1 blocked on Phase 3.2-3.4's RSSM wiring /
    nonexistent TD-MPC2 adapter; D0-D2 are Phase 5, explicitly last). Verified live: a
    `--dry-run` over all 12 rows printed exactly 8 correctly-skipped rows with accurate
    reasons and 8 correct launch commands (A0/A1/A2/B0 × 2 seeds); a real (non-dry-run)
    `--smoke` launch of A1+B0 actually ran both as sequential subprocesses end to end,
    each producing a populated output directory (checkpoint + metadata.json +
    progress.jsonl).
  - Did not run the full 12-config × 5-seed matrix at full budget (that's real GPU-time
    Phase 4 work, not this package's job) — only verified the launcher itself is
    correctly wired, per this task's "tiny iteration count" verification scope.
- 2026-08-29 (parallel session, Package B): **Phase 6.3 (A3: PPO + CENet) complete,
  both files built and live-verified.** Scope: `modules/cenet.py` (new) and
  `agents/ppo_estimator_agent.py` only, reusing `ppo_agent.py`'s
  `_ACTOR_TERMS_BY_GROUP`/`_build_runner_cfg_dict` rather than modifying that file.
  - `modules/cenet.py`: `HistoryEncoder` (both `flat` and `gru` modes per §6's MUST —
    `gru` is the default, matching the A3 example config's `history: {type: gru,
    hidden: 256}`) + `CENet`, a beta-VAE (16-dim latent `z` + a separate deterministic
    3-dim `base_lin_vel` head off the same trunk, decoder reconstructing next-step
    proprio `P`). Live-tested pure-python (no isaaclab, via `isaacsim/python.sh` with no
    Kit app): gradients flow into every submodule in both history modes, and a
    `reshape_history_to_sequence` round-trip test confirms the per-term
    time-major-flatten assumption it relies on for GRU mode.
  - `agents/ppo_estimator_agent.py`: the actor's real input is `policy_blind` (495,
    interleaved current+history per term — NOT one contiguous 45+450 block, see
    `_extract_current_and_history`'s docstring) concatenated with CENet's 19-dim
    estimate (514 total), injected into `rsl_rl`'s `PPO.construct_algorithm` under a
    synthetic TensorDict key (`"policy_blind_est"`) that exists only on this agent's
    side — confirmed safe by reading `rsl_rl/models/mlp_model.py` directly: `MLPModel`
    only ever does a plain `obs[group]` dict lookup, so any key present at
    construction/act/update time works, synthetic or not, with zero env changes.
    `deployed_input_terms` stays exactly `policy_blind`'s set (never `base_lin_vel`) —
    an estimate computed from deployable inputs is itself deployable (§7). CENet trains
    via its own separate Adam step inside `observe_transition()` (not threaded into
    `PPOAgent.update()`, keeping that file untouched) — self-supervised next-proprio
    reconstruction plus supervised regression against the critic's ground-truth
    `base_lin_vel` (a training-time-only label, never fed to the actor).
  - Live-verified end to end (`tests/go2_paradigms/manual_smoke/smoke_ppo_estimator_agent.py`,
    real installed isaaclab/rsl_rl, not just imported): construction resolves the actor
    to exactly `Linear(in_features=514, ...)` and critic to `Linear(in_features=263,
    ...)` as expected; `assert_deployable` passes; deterministic + stochastic `act()`;
    a real rollout through `observe_transition()` that visibly moves CENet's own
    weights (asserted, not assumed); `update()` returns both PPO's logs and
    `cenet_recon_loss`/`cenet_vel_loss`/`cenet_kl_loss`; `save`/`load` round-trips
    CENet's state dict exactly (tensor-equal, not just "no crash"); `export_onnx`
    produces a graph that takes the real deployable 495-dim `policy_blind` tensor and
    runs CENet + the actor internally, verified with `onnx.checker.check_model`.
  - `test_agents.py`: moved `PPOEstimatorAgent` out of the no-arg stub-construction
    tests into the live smoke test above, same precedent Phase 2's FastTD3Agent and
    (concurrently, Package A's) DreamerAgent already established — kept in
    `test_all_arms_registered` via import-only. Full pytest suite: 23/23 passing
    throughout (ran after a concurrent Package A edit to the same test file merged in
    cleanly).
  - Not done (out of this package's scope, per PLAN.md's own package table): A4
    (Phase 6.4, symmetry augmentation) and threading a real training run of A3 through
    `scripts/run_matrix.py` (currently still lists A3 as skipped pending this phase —
    Package E's `run_matrix.py` should be able to stop skipping it now that
    `ppo_estimator_agent.py` is real, but flipping that switch wasn't this package's
    file to touch).
- 2026-08-29 (parallel session, Package C): **Phase 6.4 (A4: PPO + symmetry
  augmentation) complete, both files built and live-verified.** Scope: a new
  `modules/symmetry.py` + a new standalone training script only, per this package's own
  no-collision instruction — zero edits to `ppo_agent.py`/`train_ppo.py`.
  - Key discovery before writing anything: the installed `rsl_rl`/`isaaclab_rl.rsl_rl`
    already ships a first-class symmetry-augmentation mechanism
    (`RslRlSymmetryCfg`/`PPO.symmetry`, citing `mittal2024symmetry` — the exact paper
    this run-matrix row is named after) and Isaac Lab ships a working reference
    implementation for ANYmal (`isaaclab_tasks...locomotion.velocity.mdp.symmetry.anymal`).
    This turned A4 from "design a bespoke PPO variant" into "write one Go2-specific
    `data_augmentation_func` and hang it off `agent.alg.symmetry` post-construction" —
    confirmed via `rsl_rl/algorithms/ppo.py` that `PPO.update()` reads `self.symmetry`
    as a plain dict at call time, not something resolved only inside `__init__`.
  - Derived Go2's joint permutation/sign tables from live, not assumed, facts: built the
    real env and printed `robot.data.joint_names` (`FL,FR,RL,RR` repeated per hip/thigh/
    calf block — a different grouping than ANYmal's `LF,LH,RF,RH`, so the index math
    could not be copied verbatim) and `policy_scan`'s actual `active_terms`/
    `group_obs_term_dim` (confirms the exact 682-dim term order/offsets, including that
    history blocks are history-major-flattened). Sign convention for the hip
    (abduction) joints cross-checked against `UNITREE_GO2_CFG.init_state.joint_pos`'s
    real left/right asymmetry (`+0.1` left, `-0.1` right) rather than guessed from
    ANYmal's HAA/HFE/KFE analogy alone.
  - `modules/symmetry.py`: `compute_symmetric_states(env, obs, actions)` — the exact
    rsl_rl contract, 4-way (original/left-right/front-back/diagonal) augmentation,
    offsets computed dynamically from `env.observation_manager` rather than hardcoded so
    a future `P_TERMS`/history-length change can't silently desync it. Deliberately does
    not mirror the `critic` TensorDict key (left as a verbatim `.repeat(4)` tile),
    matching Isaac Lab's own shipped ANYmal reference implementation's scope exactly.
  - Live-tested end to end against the real env
    (`tests/go2_paradigms/manual_smoke/smoke_symmetry.py`, not just imported): shape
    checks, left-right and front-back involution (mirroring twice recovers the input
    exactly), diagonal == front-back(left-right(x)) commutativity, a non-trivial-
    transform sanity check (values actually move), and the untouched-critic-key
    behavior. One real bug found and fixed in the *test* (not the module): a
    swapped-order tuple unpack of `compute_symmetric_states`'s `(obs, actions)` return.
  - `tests/go2_paradigms/manual_smoke/train_ppo_symmetry.py`: builds a plain `PPOAgent`
    (arm_id=A4, obs_group=`policy_scan` — same actor as A0, since A4 is a
    data-augmentation variant of the same architecture per `ppo_agent.py`'s own
    docstring) and attaches the symmetry dict post-construction. Ran a real
    3-iteration/64-env training smoke end to end through `PPO.update()` on GPU —
    `symmetry_loss` logged and dropping (0.037 → 0.008 over 3 iterations), checkpoint
    saved to `/tmp/go2_paradigms_train_a4_smoke/a4_final.pt`.
  - Not done (out of this package's scope / needs more GPU time than a smoke run): a
    full-budget A4 run matched to A0's iteration count for a real success_rate/
    falls_per_km comparison through the Phase 1 eval harness, and wiring A4 into
    `scripts/run_matrix.py` (Package E's file — currently still lists A4 as skipped
    pending this phase, same situation Package B left A3 in).
- 2026-08-29 (parallel session, Package A): **Phase 3.2 and 3.3 (C0 world model
  wiring + verification) complete.** Scope: `agents/dreamer_agent.py` only, per this
  package's file boundary — did not touch `ppo_agent.py` or `modules/rssm.py` (3.1,
  already done).
  - Design decision, not a straight "add an `aux_loss` flag" as Phase 3.2's original
    sketch suggested: `DreamerAgent(PPOAgent)` subclasses `PPOAgent` unmodified instead.
    Enabled by reading `rsl_rl`'s `RolloutStorage.__init__` directly and confirming it
    retains the *full* multi-group observation TensorDict across the whole rollout, not
    just the actor's own obs group — so an auxiliary RSSM training step can read
    `self.alg.storage.observations[wm_obs_group]` inside an overridden `update()` with
    zero changes to the proven PPOAgent plumbing.
  - Live-verified end to end (`tests/go2_paradigms/manual_smoke/smoke_dreamer_agent.py`,
    real installed isaaclab/rsl_rl, 64 envs on GPU, not just imported): construction,
    `assert_deployable`, 30 real `update()` iterations with genuinely decreasing
    world-model losses (`wm_reward_loss` 5.56→1.24, `wm_continue_loss` 0.67→0.038,
    `wm_recon_loss` net 0.142→0.10 after an initial rise — asserted via
    `wm_recon_loss[-1] < wm_recon_loss[0]`, not eyeballed), and a save/load round-trip
    confirmed via `torch.equal` to actually move the RSSM's weights. See Phase 3.3's
    entry above for the full numbers and the `wm_kl_loss` free-bits-clamp observation
    (pinned at 32.0 most of training — noted, not treated as a bug).
  - Resolved a real cross-package conflict in `tests/go2_paradigms/test_agents.py`:
    Package B's concurrent edit still listed `DreamerAgent` in the no-arg stub-test
    parametrize lists (from before this package graduated it to a real implementation).
    Fixed via a surgical `Edit` (not a full rewrite) that removed `DreamerAgent` from
    both stub lists — leaving only `VLAAgent` as a genuine stub — while preserving
    Package B's own `ppo_estimator_agent` import-only line in `test_all_arms_registered`,
    and adding this package's `dreamer_agent` import-only line alongside it. Both
    packages' changes to the same file are now merged cleanly.
  - Not done (Phase 3.4, next): a real full-budget C0 training run matched to A0's
    500-iteration budget, with env-steps/wall-clock/GPU-hours logged as three separate
    axes, then a sample-efficiency comparison against A0 — this is the actual test of
    the spec's prediction #2 (§14). Needs a dedicated GPU-bound run; check concurrent
    package GPU usage (Package D is CPU-only per its own package description, so no
    conflict there) before launching.
- 2026-08-29 (parallel session, Package D): **Phase 4.2 and 4.3 (statistical-rigor
  infrastructure) complete, no GPU used at any point.** Built `src/go2_paradigms/
  analysis/aggregate.py` (rliable IQM + stratified bootstrap CIs, per SPEC.md §13 —
  explicitly not mean±std) and `src/go2_paradigms/analysis/report.py` (metric tables,
  3-independent-axis sample-efficiency curves, performance profiles, param-count /
  update-to-data ratio) — full design rationale and verification detail is in this
  file's Phase 4.2/4.3 entries above, not repeated here. Highlights:
  - Found and fixed two real, non-obvious `rliable`/`arch` version-pin bugs (pandas≥3
    breaks rliable at import time via a `deprecate_kwarg` signature change; arch≥8
    breaks it at every call site via stricter kwarg type-checking) — see the Phase 4.2
    entry for the exact tracebacks and fix (`pandas<3`, `arch<8`).
  - Discovered a pre-existing, already-populated `.venv-analysis/` at the repo root
    (python 3.11.15, correctly pinned numpy/pandas/scipy/matplotlib/rliable) and an
    already-present empty `src/go2_paradigms/analysis/__init__.py` — evidently
    pre-staged sandbox scaffolding for this exact package (created seconds before this
    session's first read of the repo, per file mtimes) rather than another agent's
    in-flight work; used it as this package's designated runtime rather than standing
    up a redundant environment.
  - Verified everything against **synthetic** multi-seed data only (5 fabricated seeds
    per arm, ±5% Gaussian noise on top of this session's 3 real single-seed eval JSONs,
    written with a `.SYNTHETIC.json` suffix to a separate `/tmp` directory, generator
    at `tests/go2_paradigms/manual_smoke/gen_synthetic_seeds.py`) — 18/18 new pytest
    tests passing (`tests/go2_paradigms/test_analysis.py`, run via
    `.venv-analysis/bin/python3 -m pytest`), plus a hand-run of the full
    `generate_report` pipeline producing real markdown/JSON/PNG artifacts. No synthetic
    number is presented anywhere as a real result — every mention above and in Phase
    4.2/4.3 says so explicitly, per this task's own instruction.
  - Touched only `src/go2_paradigms/analysis/*.py`, `tests/go2_paradigms/test_analysis.py`,
    `tests/go2_paradigms/manual_smoke/gen_synthetic_seeds.py`, and this file — no edits
    to `agents/`, `env/`, `eval/`, `scripts/`, or `modules/`, per this package's scope
    boundary. Flagged (not fixed) two unrelated pre-existing issues in the shared
    `<isaacsim>/python.sh` environment discovered while checking cross-interpreter
    behavior — see the Phase 4.2 entry's last paragraph.
  - **What's still needed before this runs on real data:** Phase 4.1 (5 real seeds
    each of A0/A1/B0/C0, full iteration budget) — genuinely out of this package's
    scope (GPU-bound training). Once those exist as `METRIC_SCHEMA`-valid JSON per
    seed, `report.generate_report(suite, arm_runs, out_dir)` runs unchanged — `arm_runs`
    is just `{arm_id: [load_run_file(p) for p in the 5 real seed paths]}`. Also open:
    wiring real `SampleEfficiencyLog` checkpoints (needs a `progress.jsonl`-style
    per-checkpoint log — Package E's `scripts/train.py` already writes `progress.jsonl`
    per Phase 6.2's entry above, worth checking whether its schema can feed this
    directly) and real `ArmTrainingMeta` (needs `num_gradient_updates`, which
    `metadata.json` per §9 doesn't currently record either — a small addition to
    whichever training script owns that file, not to this package).
- 2026-08-29 (parallel session, Package A, continued): **Phase 3.4 complete — C0
  trained at A0's exact matched budget and evaluated through the real harness.** New
  `tests/go2_paradigms/manual_smoke/train_dreamer.py` (1024 envs × 500 iters × 24
  steps/env, seed=42, `policy_scan` — identical to A0's own original run) and
  `evaluate_dreamer.py` (same `in_distribution`/`max_init_terrain_level=0` pin as
  A0/A1/B0's existing comparisons). See Phase 3.4's own entry above for the full table
  and honest read: **C0's raw training curve looked better than A0's (higher final
  reward-per-step) but the schema-validated eval harness shows it actually performs
  worse on success_rate (0.283 vs 0.533) and falls_per_km (144.0 vs 68.3, 2.1× worse)**
  — the same "don't trust reward-per-step alone" lesson from Phase 0.4, now confirmed
  on a second arm. Wall-clock overhead from the auxiliary RSSM was small (~3%,
  606.8s vs 588.6s for the identical 12.288M env-steps) — the aux loss itself isn't
  the expensive part, but it also didn't buy anything on task performance in this
  particular (bolted-on, not actor-input-integrated) implementation. Single-seed
  result, not yet Phase 4's rigorous comparison — flagged as a real first signal, and
  the natural next experiment (closing the loop: feeding `[deter,stoch]` into the
  actor, per `dreamer_agent.py`'s own "honest scope note") is called out as unstarted,
  separate future work, not conflated with this result.
  - **Phase 3 (all of it) is now complete.** Package A's file boundary
    (`agents/dreamer_agent.py` + these two new eval/train scripts) respected
    throughout — no edits to `ppo_agent.py`, `modules/rssm.py` (3.1, already done by
    an earlier session block), or any other package's files.
  - Full pytest suite re-verified after all concurrent packages' work landed: 23/23
    passing in the shared `<isaacsim>/python.sh` env (test_analysis.py self-skips
    there due to a pre-existing broken `rliable`/`arch` install, confirmed as an
    intentional, graceful skip per Package D's own design, not a hidden failure); 18/18
    passing separately under `.venv-analysis` for the real analysis tests.
  - **Next up, not started this session:** Phase 4.1 (5-seed full-budget reruns of
    A0/A1/B0/C0 — the last real blocker before Package D's statistics infra can run on
    genuine data instead of synthetic), and Phase 5 (VLA arms, deliberately last).
