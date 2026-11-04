# Handoff prompt for Claude Code

Paste everything below the line as the first message of a Claude Code session opened in
`master_thesis_isaac` on the workstation (RTX 5090, Isaac Lab installed).

Rewritten 4 Nov 2026: the previous version of this file described a "benchmark kit"
(`docs/IMPLEMENTATION_PLAN.md`, `rl/isaac_lab/objnav/`, `vla/`, TD-MPC2, SmolVLA, a
P0–P10 phase structure) that was never actually present in this repo — it was written
for a kit that was supposed to be copied in separately and never was. This version
describes what is actually built and verified here instead.

---

You are continuing the object-navigation benchmark for my master's thesis. It compares
three learned approaches against a scripted reference on a Unitree Go2 doing
category-goal inspection navigation, in NVIDIA Isaac Sim, using one scene family.

**Read first, in this order:**
1. `BENCHMARK_SPEC.md` — the full academic benchmark design (4 scene families, 9
   perturbations, 5 goal types, metrics DV1–DV20). Only a slice of this is built; treat
   it as the target, not the current state.
2. `PLAN_BENCHMARK.md` — the actual build log and roadmap. This is the source of truth
   for what exists, what's a disclosed simplification, and what's still missing.
3. `PLAN_BENCHMARK_RL.md` / `PLAN_BENCHMARK_WM.md` / `PLAN_BENCHMARK_VLA.md` — one build
   log per approach, each with its own real bugs-found-by-running and limitations.

**What's actually here**

All real code lives under `src/navbench/` (package root `src/`, so run anything with
`PYTHONPATH=src <isaacsim>/python.sh ...`; `<isaacsim>` is
`/home/deepspace/Dokumente/dettler/isaacsim`, and its own `python.sh` has torch/numpy/
pytest/tensorboard installed — no separate conda env is needed or should be created).

- **Environment**: one scene family, F1 "plant room" (`src/navbench/scenes/
  plant_room.py`) — a single rectangular room with 3 target categories (fire
  extinguisher, electrical cabinet, pressure gauge), 2 instances each so every category
  has a same-class distractor. Built with primitive USD geometry + collision (no
  downloaded assets). `src/navbench/sim/inspection_env.py` is the live Isaac Sim loop:
  builds one layout, spawns NVIDIA's pretrained `Go2FlatTerrainPolicy` as the one frozen
  locomotion base every approach shares, drives it from a `HighLevelAction` (vx, vy,
  yaw_rate, inspect_trigger, terminate_trigger — `src/navbench/domain/action.py`) at a
  5 Hz decision rate, scores the result against ground truth
  (`src/navbench/sim/scoring.py`).
- **The four agents** (`src/navbench/agents/`), all implementing the same
  `act(base_pose, target_pose) -> HighLevelAction` interface:
  - **S0 — scripted reference**: `scripted_expert.py`. Ground-truth-assisted
    turn-then-walk control law. 0/10 live (heading control doesn't reliably hold the
    success band — see `PLAN_BENCHMARK.md`'s own limitations section).
  - **R1 — RL**: `rl_policy.py` + `rl_proxy_env.py` + `train_rl_policy.py`. Hand-written
    clipped-surrogate PPO (not rsl_rl/isaaclab — this is a standalone kinematic proxy,
    not an Isaac Lab `ManagerBasedRLEnv`), trained against a pure-Python proxy with a
    first-order velocity-tracking lag model. **0.4 live (4/10), the strongest of the
    three** on the current sample.
  - **W1 — World Model**: `world_model.py` + `scripts/train_world_model.py`. A learned
    dynamics MLP + CEM planner (warm-started receding-horizon search), not TD-MPC2 — no
    TD-MPC2 integration exists in this repo. 0.2 live (2/10).
  - **V1 — VLA**: `vla_policy.py` + `train_vla_policy.py`. An instruction-conditioned
    MLP (bag-of-words text embedding) trained by behavior cloning from S0's own
    demonstrations, not SmolVLA — no SmolVLA/LeRobot integration exists in this repo.
    0.0 live (0/10).
- **Evaluation**: `src/navbench/eval/schema.py` (`METRIC_SCHEMA`, a frozen dict — a
  missing or unexpected key is an error, not a warning) + `eval/harness.py`
  (`run_eval(outcomes) -> dict`). Currently covers the Must-priority metrics only:
  `inspection_success_rate`, `navigation_success_rate`, `spl`, `wrong_target_rate`,
  `collision_rate_per_100m`, `fall_rate_per_1000` (+ `episode_count`). DV5–DV20 are not
  implemented — see `PLAN_BENCHMARK.md`.
- **TensorBoard**: each training script (`train_rl_policy.py`,
  `scripts/train_world_model.py`, `train_vla_policy.py`) writes real scalar logs via
  `torch.utils.tensorboard.SummaryWriter` to `runs/navbench_{rl_policy,world_model,
  vla_policy}/tb/` (confirmed real `events.out.tfevents.*` files exist, not just that the
  API call didn't throw). View with `tensorboard --logdir runs/`.
- **Live verification scripts**: `tests/navbench/manual_smoke/run_{f1,rl,wm,vla}_smoke.py`
  — each builds a real F1 layout, runs its agent through 10 real category-goal episodes
  in actual Isaac Sim, aggregates with `run_eval`, validates against `METRIC_SCHEMA`.
  These are not pytest tests (they need a running `SimulationApp`); run them directly.
  `pytest tests/navbench/` covers everything that doesn't need Isaac Sim (goal sampling,
  episode JSON round-trip, budgets, scoring logic, schema validation) — 38 tests,
  all passing as of this rewrite.

**What this comparison is and isn't, right now**

10 episodes per approach is not a real sample — BENCHMARK_SPEC's own rule of thumb
wants ~250 for a ±5-point estimate on the core comparison. Treat "R1 (0.4) > W1 (0.2) >
VLA (0.0)" as "the harness can tell these three approaches apart and R1 currently leads
on a small sample," not as a settled ranking. A round of fixing each approach's proxy
env to model the real frozen locomotion policy's velocity-tracking lag (yaw slower than
linear) did not move any of the three numbers — recorded as a real, disclosed finding,
not hidden: the likely dominant gap is each proxy's total absence of walls/distractors/
a settle-period transient, not the velocity dynamics that round targeted. Read each
`PLAN_BENCHMARK_<X>.md`'s own "known limitations" before touching that approach further
— the real bugs and dead ends are already catalogued there.

**Rules carried over from the old version of this prompt, still true**

- For every Isaac Lab / Isaac Sim API, actually run it before trusting it — this pinned
  install is a bleeding-edge dev build where the public API frequently differs from
  general knowledge (see `isaac_lab_rl_pipeline` / `go2_paradigms_package` conventions
  elsewhere in this repo's history for concrete examples). Reading installed source
  under `/home/deepspace/Dokumente/dettler/isaacsim/` when something raises is faster
  than guessing.
- Don't rewrite a tested module speculatively. If one looks wrong, write a failing test
  first (pure-Python modules go in `tests/navbench/`), then fix it, then verify live if
  the fix touches anything Isaac-Sim-facing.
- Prefer extending what exists over starting a parallel structure. The scene/harness/
  eval pipeline is shared infrastructure every approach plugs into — don't fork a new
  copy of it per approach.
- Only spawn multiple parallel agents when the work is genuinely independent (e.g. the
  four agents above, or a future 5th approach) — route work through one agent/session
  when it's sequential or touches shared files, to avoid merge conflicts across git
  worktrees re-discovering the same shared baseline independently (this happened twice
  this session; worth avoiding a third time).

**Natural next steps** (see `PLAN_BENCHMARK.md`'s "Remaining work" for the full list)

1. Richer proxies for all three learned approaches (walls, same-class distractors, the
   10-tick settle-period transient) — the concrete next lever now that the lag-model fix
   didn't move the numbers.
2. Scale live evaluation toward BENCHMARK_SPEC's real episode counts before treating any
   ranking as real.
3. A 4th/5th approach (modular detector+planner, and/or hybrid) to round out IV1's
   3–5-approach range.
4. Everything else BENCHMARK_SPEC describes that doesn't exist yet: F2–F4 scene
   families, the 9 perturbations, tag/image/language goals, inspection rounds, DV5–DV20,
   the full E0–E6 experimental protocol and its statistics.
