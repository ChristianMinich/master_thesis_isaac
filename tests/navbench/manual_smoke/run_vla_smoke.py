"""Live end-to-end smoke test for the VLA-style imitation-learning agent.

Not a pytest test (needs a running SimulationApp, same convention as
`run_f1_smoke.py`). Run with:

    PYTHONPATH=src <isaacsim>/python.sh tests/navbench/manual_smoke/run_vla_smoke.py

Builds real F1 plant-room layouts, spawns the frozen Go2 locomotion policy,
and runs `agents.vla_policy.VLAPolicyAgent` -- a single learned,
instruction-conditioned imitation-learning policy (trained offline by
`agents/train_vla_policy.py`, see PLAN_BENCHMARK_VLA.md) -- through a handful
of real category-goal episodes, aggregating metrics against
`eval.schema.METRIC_SCHEMA`. Mirrors `run_f1_smoke.py`'s SimulationApp +
SimulationManager setup (verified working in this repo).

The agent is reconstructed once per episode with that episode's instruction
text (built from `episode.goal`), since `run_episode` does not pass the
instruction into `act()` -- VLAPolicyAgent stores it as instance state at
construction, matching the module's documented contract.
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
from navbench.agents.vla_policy import DEFAULT_CHECKPOINT_PATH, VLAPolicyAgent, render_category_instruction  # noqa: E402
from navbench.eval.harness import run_eval  # noqa: E402
from navbench.eval.schema import validate  # noqa: E402
from navbench.sim.inspection_env import generate_episode, run_episode  # noqa: E402

NUM_EPISODES = 10


def main() -> None:
    if not DEFAULT_CHECKPOINT_PATH.exists():
        raise FileNotFoundError(
            f"no trained VLA policy checkpoint at {DEFAULT_CHECKPOINT_PATH} -- run "
            "`PYTHONPATH=src <isaacsim>/python.sh src/navbench/agents/train_vla_policy.py` first"
        )

    print(">>> [navbench-vla] configuring SimulationManager", flush=True)
    SimulationManager.set_backend(config.PHYSICS_BACKEND)
    SimulationManager.set_physics_sim_device(config.PHYSICS_DEVICE)
    SimulationManager.set_physics_dt(config.PHYSICS_DT)
    RenderingManager.set_dt(config.RENDERING_DT)

    print(">>> [navbench-vla] creating physics scene", flush=True)
    define_prim("/World/PhysicsScene", "PhysicsScene")

    rng = random.Random(2026)
    outcomes = []

    for i in range(NUM_EPISODES):
        print(f">>> [navbench-vla] episode {i}: building F1 layout", flush=True)
        episode, build = generate_episode(seed=2000 + i, episode_id=f"F1-VLA-{i:06d}", rng=rng)
        instruction_text, paraphrase_id = render_category_instruction(episode.goal.semantic_class)
        print(
            f">>> [navbench-vla] episode {episode.episode_id}: goal={episode.goal.to_dict()} "
            f"instruction={instruction_text!r} target={episode.target_instance_name} "
            f"shortest_path_m={episode.shortest_path_m:.2f} distance_bin={episode.distance_bin.value} "
            f"time_budget_s={episode.time_budget_s:.1f}",
            flush=True,
        )

        agent = VLAPolicyAgent(instruction_text)

        omni.usd.get_context().get_selection().clear_selected_prim_paths()
        outcome = run_episode(
            episode,
            build,
            agent,
            simulation_app,
            rendering_dt=config.RENDERING_DT,
            go2_prim_path=f"/World/Go2VlaEpisode{i}",
        )
        print(
            f">>> [navbench-vla] episode {episode.episode_id} done: "
            f"success={outcome.episode_success} reason={outcome.termination_reason.value} "
            f"path_length_m={outcome.path_length_m:.2f} spl={outcome.spl:.3f} "
            f"time_to_first_detection_s={outcome.time_to_first_detection_s}",
            flush=True,
        )
        outcomes.append(outcome)

    metrics = run_eval(outcomes)
    validate(metrics)
    print(">>> [navbench-vla] aggregated metrics (validated against METRIC_SCHEMA):", flush=True)
    for key, value in metrics.items():
        print(f"    {key}: {value}", flush=True)

    print(">>> [navbench-vla] SMOKE TEST PASSED", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        import traceback

        traceback.print_exc()
        simulation_app.close()
        sys.exit(1)
    simulation_app.close()
