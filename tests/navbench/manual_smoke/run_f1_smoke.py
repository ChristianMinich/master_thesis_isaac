"""Live end-to-end smoke test for the navbench F1 inspection-ObjectNav slice.

Not a pytest test (needs a running SimulationApp, same convention as
`tests/go2_paradigms/manual_smoke/*.py`). Run with:

    PYTHONPATH=src <isaacsim>/python.sh tests/navbench/manual_smoke/run_f1_smoke.py

Builds one F1 plant-room layout, spawns the frozen Go2 locomotion policy,
runs the ground-truth scripted-expert baseline through a handful of
category-goal episodes, and validates the aggregated metrics against
``eval.schema.METRIC_SCHEMA``. Mirrors `isaac_unitree_starter/main.py`'s
SimulationApp + SimulationManager setup (verified working in this repo).
"""

from __future__ import annotations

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
from navbench.agents.scripted_expert import ScriptedExpertAgent  # noqa: E402
from navbench.eval.harness import run_eval  # noqa: E402
from navbench.eval.schema import validate  # noqa: E402
from navbench.sim.inspection_env import generate_episode, run_episode  # noqa: E402

NUM_EPISODES = 3


def main() -> None:
    print(">>> [navbench] configuring SimulationManager", flush=True)
    SimulationManager.set_backend(config.PHYSICS_BACKEND)
    SimulationManager.set_physics_sim_device(config.PHYSICS_DEVICE)
    SimulationManager.set_physics_dt(config.PHYSICS_DT)
    RenderingManager.set_dt(config.RENDERING_DT)

    print(">>> [navbench] creating physics scene", flush=True)
    define_prim("/World/PhysicsScene", "PhysicsScene")

    agent = ScriptedExpertAgent()
    rng = random.Random(2026)
    outcomes = []

    for i in range(NUM_EPISODES):
        print(f">>> [navbench] episode {i}: building F1 layout", flush=True)
        episode, build = generate_episode(
            seed=1000 + i, episode_id=f"F1-{i:06d}", rng=rng
        )
        print(
            f">>> [navbench] episode {episode.episode_id}: goal={episode.goal.to_dict()} "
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
            go2_prim_path=f"/World/Go2Episode{i}",
        )
        print(
            f">>> [navbench] episode {episode.episode_id} done: "
            f"success={outcome.episode_success} reason={outcome.termination_reason.value} "
            f"path_length_m={outcome.path_length_m:.2f} spl={outcome.spl:.3f} "
            f"time_to_first_detection_s={outcome.time_to_first_detection_s}",
            flush=True,
        )
        outcomes.append(outcome)

    metrics = run_eval(outcomes)
    validate(metrics)
    print(">>> [navbench] aggregated metrics (validated against METRIC_SCHEMA):", flush=True)
    for key, value in metrics.items():
        print(f"    {key}: {value}", flush=True)

    print(">>> [navbench] SMOKE TEST PASSED", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        import traceback

        traceback.print_exc()
        simulation_app.close()
        sys.exit(1)
    simulation_app.close()
