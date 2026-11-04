"""Live end-to-end smoke test for the navbench World-Model agent.

Not a pytest test (needs a running SimulationApp, same convention as
`tests/navbench/manual_smoke/run_f1_smoke.py`, which this mirrors). Run with:

    PYTHONPATH=src <isaacsim>/python.sh tests/navbench/manual_smoke/run_wm_smoke.py

Requires the dynamics-model weights to already exist (trained offline, no
Isaac Sim needed for that step):

    PYTHONPATH=src <isaacsim>/python.sh scripts/train_world_model.py

Builds one F1 plant-room layout, spawns the frozen Go2 locomotion policy,
runs ``WorldModelAgent`` (learned dynamics model + CEM planner, see
`src/navbench/agents/world_model.py` and `PLAN_BENCHMARK_WM.md`) through 3
category-goal episodes, and validates the aggregated metrics against
``eval.schema.METRIC_SCHEMA``.
"""

from __future__ import annotations

import os
import random
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "isaac_unitree_starter"))

from isaacsim import SimulationApp  # noqa: E402

simulation_app = SimulationApp({"headless": True})

import omni.usd  # noqa: E402
from isaacsim.core.experimental.utils.stage import define_prim  # noqa: E402
from isaacsim.core.rendering_manager import RenderingManager  # noqa: E402
from isaacsim.core.simulation_manager import SimulationManager  # noqa: E402

import app_config as config  # noqa: E402
from navbench.agents.world_model import DEFAULT_WEIGHTS_PATH, WorldModelAgent  # noqa: E402
from navbench.eval.harness import run_eval  # noqa: E402
from navbench.eval.schema import validate  # noqa: E402
from navbench.sim.inspection_env import generate_episode, run_episode  # noqa: E402

NUM_EPISODES = int(os.environ.get("NAVBENCH_WM_NUM_EPISODES", "10"))
SEED_BASE = int(os.environ.get("NAVBENCH_WM_SEED_BASE", "1000"))
EPISODE_ID_BASE = int(os.environ.get("NAVBENCH_WM_EPISODE_ID_BASE", "0"))
"""Overridable via env vars so this script can be split across several fresh
`python.sh` invocations -- found live (round 3 of PLAN_BENCHMARK_WM.md) that
building more than ~2 `CameraTargetDetector`s in one Isaac Sim session
unreliably reproduces the `TypeError: ... has no len()` sensor-lifetime
instability PLAN_BENCHMARK.md already documents, even with that bug's own
fix in place; running fewer episodes per process (a fresh session each time)
sidesteps it without touching `sim/perception.py`/`sim/inspection_env.py`,
which are out of scope for this migration. Defaults reproduce the original
single-process, 10-episode, seed-1000+ behavior unchanged."""


def main() -> None:
    if not Path(DEFAULT_WEIGHTS_PATH).exists():
        raise RuntimeError(
            f"missing dynamics-model weights at {DEFAULT_WEIGHTS_PATH} -- run "
            "`PYTHONPATH=src <isaacsim>/python.sh scripts/train_world_model.py` first"
        )

    print(">>> [navbench-wm] configuring SimulationManager", flush=True)
    SimulationManager.set_backend(config.PHYSICS_BACKEND)
    SimulationManager.set_physics_sim_device(config.PHYSICS_DEVICE)
    SimulationManager.set_physics_dt(config.PHYSICS_DT)
    RenderingManager.set_dt(config.RENDERING_DT)

    print(">>> [navbench-wm] creating physics scene", flush=True)
    define_prim("/World/PhysicsScene", "PhysicsScene")

    print(">>> [navbench-wm] loading dynamics model + building planner", flush=True)
    agent = WorldModelAgent.from_pretrained(DEFAULT_WEIGHTS_PATH)
    rng = random.Random(2026)
    outcomes = []

    for j in range(NUM_EPISODES):
        i = EPISODE_ID_BASE + j
        print(f">>> [navbench-wm] episode {i}: building F1 layout", flush=True)
        episode, build = generate_episode(
            seed=SEED_BASE + i, episode_id=f"F1-WM-{i:06d}", rng=rng
        )
        print(
            f">>> [navbench-wm] episode {episode.episode_id}: goal={episode.goal.to_dict()} "
            f"target={episode.target_instance_name} shortest_path_m={episode.shortest_path_m:.2f} "
            f"distance_bin={episode.distance_bin.value} time_budget_s={episode.time_budget_s:.1f}",
            flush=True,
        )

        omni.usd.get_context().get_selection().clear_selected_prim_paths()
        outcome = run_episode(
            episode,
            build,
            agent,
            simulation_app,
            rendering_dt=config.RENDERING_DT,
            go2_prim_path=f"/World/Go2WmEpisode{i}",
        )
        print(
            f">>> [navbench-wm] episode {episode.episode_id} done: "
            f"success={outcome.episode_success} reason={outcome.termination_reason.value} "
            f"path_length_m={outcome.path_length_m:.2f} spl={outcome.spl:.3f} "
            f"time_to_first_detection_s={outcome.time_to_first_detection_s}",
            flush=True,
        )
        outcomes.append(outcome)

    metrics = run_eval(outcomes)
    validate(metrics)
    print(">>> [navbench-wm] aggregated metrics (validated against METRIC_SCHEMA):", flush=True)
    for key, value in metrics.items():
        print(f"    {key}: {value}", flush=True)

    print(">>> [navbench-wm] SMOKE TEST PASSED", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        import traceback

        traceback.print_exc()
        simulation_app.close()
        sys.exit(1)
    simulation_app.close()
