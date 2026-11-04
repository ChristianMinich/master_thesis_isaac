"""Live end-to-end smoke test for ``RLPolicyAgent`` against the real F1 harness.

Modeled directly on ``run_f1_smoke.py`` (same SimulationApp + SimulationManager
boilerplate, proven working in this repo) but swaps the ground-truth-assisted
``ScriptedExpertAgent`` baseline for the trained PPO MLP
(``agents/rl_policy.RLPolicyAgent``), loaded from the checkpoint
``agents/train_rl_policy.py`` produced in the pure-Python proxy environment.
Run with:

    PYTHONPATH=src <isaacsim>/python.sh tests/navbench/manual_smoke/run_rl_smoke.py

Requires the checkpoint at ``runs/navbench_rl_policy/checkpoint.pt`` to
already exist -- run ``train_rl_policy.py`` first if it does not.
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
from navbench.agents.rl_policy import DEFAULT_CHECKPOINT, RLPolicyAgent  # noqa: E402
from navbench.eval.harness import run_eval  # noqa: E402
from navbench.eval.schema import validate  # noqa: E402
from navbench.sim.inspection_env import generate_episode, run_episode  # noqa: E402

NUM_EPISODES = 10


def main() -> None:
    if not DEFAULT_CHECKPOINT.exists():
        raise FileNotFoundError(
            f"no RL checkpoint at {DEFAULT_CHECKPOINT} -- run "
            "`PYTHONPATH=src <isaacsim>/python.sh src/navbench/agents/train_rl_policy.py` first"
        )

    print(">>> [navbench-rl] configuring SimulationManager", flush=True)
    SimulationManager.set_backend(config.PHYSICS_BACKEND)
    SimulationManager.set_physics_sim_device(config.PHYSICS_DEVICE)
    SimulationManager.set_physics_dt(config.PHYSICS_DT)
    RenderingManager.set_dt(config.RENDERING_DT)

    print(">>> [navbench-rl] creating physics scene", flush=True)
    define_prim("/World/PhysicsScene", "PhysicsScene")

    print(f">>> [navbench-rl] loading RL policy checkpoint from {DEFAULT_CHECKPOINT}", flush=True)
    agent = RLPolicyAgent()
    rng = random.Random(2026)
    outcomes = []

    for i in range(NUM_EPISODES):
        agent.reset()  # fresh elapsed-time estimate for the new episode
        print(f">>> [navbench-rl] episode {i}: building F1 layout", flush=True)
        episode, build = generate_episode(
            seed=1000 + i, episode_id=f"F1-RL-{i:06d}", rng=rng
        )
        print(
            f">>> [navbench-rl] episode {episode.episode_id}: goal={episode.goal.to_dict()} "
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
            go2_prim_path=f"/World/Go2RLEpisode{i}",
        )
        print(
            f">>> [navbench-rl] episode {episode.episode_id} done: "
            f"success={outcome.episode_success} reason={outcome.termination_reason.value} "
            f"path_length_m={outcome.path_length_m:.2f} spl={outcome.spl:.3f} "
            f"time_to_first_detection_s={outcome.time_to_first_detection_s}",
            flush=True,
        )
        outcomes.append(outcome)

    metrics = run_eval(outcomes)
    validate(metrics)
    print(">>> [navbench-rl] aggregated metrics (validated against METRIC_SCHEMA):", flush=True)
    for key, value in metrics.items():
        print(f"    {key}: {value}", flush=True)

    print(">>> [navbench-rl] SMOKE TEST PASSED", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        import traceback

        traceback.print_exc()
        simulation_app.close()
        sys.exit(1)
    simulation_app.close()
