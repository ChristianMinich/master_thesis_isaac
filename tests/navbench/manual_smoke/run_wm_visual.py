"""Visual demo of the trained navbench World-Model agent acting live in F1.

**What this script shows, honestly**: the dynamics model + CEM planner
(`src/navbench/agents/world_model.py`) are trained entirely inside the
fast, pure-Python `UnicycleProxyEnv` proxy (`scripts/train_world_model.py`)
-- training *in* Isaac Sim would be far too slow to be practical (thousands
of proxy transitions per second vs. a handful of real decision ticks per
second). This script does not train anything. It opens a real, non-headless
Isaac Sim viewport and runs the *already-trained* `WorldModelAgent` through
the real F1 plant-room harness (`navbench.sim.inspection_env.run_episode`),
driven by the real `CameraTargetDetector`-grounded `SensorPerception` --
i.e. a live visual rollout/inference demo of the finished model+planner in
the real sensor-grounded contract, not a training-in-progress visualization.

Modeled on `isaac_unitree_starter/main.py`'s non-headless `SimulationApp`
launch pattern combined with `tests/navbench/manual_smoke/run_wm_smoke.py`'s
harness-driving loop (same SimulationManager/physics-scene boilerplate,
same `generate_episode`/`run_episode` calls) -- just with a viewport window
instead of `headless: True`, and no pytest-style schema validation at the
end (this script is for watching the robot move, not for asserting metrics).

Requires the dynamics-model weights to already exist:

    PYTHONPATH=src <isaacsim>/python.sh scripts/train_world_model.py

Run with a real display attached:

    DISPLAY=:0 PYTHONPATH=src <isaacsim>/python.sh tests/navbench/manual_smoke/run_wm_visual.py

There is no interactive exit-key handling here (unlike
`isaac_unitree_starter/main.py`'s keyboard-driven mode) -- this script runs
a fixed number of episodes and then closes on its own; killing it early
(e.g. `timeout 30 ...`) is expected and fine for a quick visual check.
"""

from __future__ import annotations

import random
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "isaac_unitree_starter"))

from isaacsim import SimulationApp  # noqa: E402

simulation_app = SimulationApp({"headless": False})

import omni.usd  # noqa: E402
from isaacsim.core.experimental.utils.stage import define_prim  # noqa: E402
from isaacsim.core.rendering_manager import RenderingManager  # noqa: E402
from isaacsim.core.simulation_manager import SimulationManager  # noqa: E402

import app_config as config  # noqa: E402
from navbench.agents.world_model import DEFAULT_WEIGHTS_PATH, WorldModelAgent  # noqa: E402
from navbench.sim.inspection_env import generate_episode, run_episode  # noqa: E402

NUM_EPISODES = 1  # temporarily reduced for a single clean visual demo


def main() -> None:
    if not Path(DEFAULT_WEIGHTS_PATH).exists():
        raise RuntimeError(
            f"missing dynamics-model weights at {DEFAULT_WEIGHTS_PATH} -- run "
            "`PYTHONPATH=src <isaacsim>/python.sh scripts/train_world_model.py` first"
        )

    print(">>> [navbench-wm-visual] configuring SimulationManager", flush=True)
    SimulationManager.set_backend(config.PHYSICS_BACKEND)
    SimulationManager.set_physics_sim_device(config.PHYSICS_DEVICE)
    SimulationManager.set_physics_dt(config.PHYSICS_DT)
    RenderingManager.set_dt(config.RENDERING_DT)

    print(">>> [navbench-wm-visual] creating physics scene", flush=True)
    define_prim("/World/PhysicsScene", "PhysicsScene")

    print(">>> [navbench-wm-visual] loading dynamics model + building planner", flush=True)
    agent = WorldModelAgent.from_pretrained(DEFAULT_WEIGHTS_PATH)
    rng = random.Random(7)

    for i in range(NUM_EPISODES):
        print(f">>> [navbench-wm-visual] episode {i}: building F1 layout", flush=True)
        episode, build = generate_episode(seed=2000 + i, episode_id=f"F1-WM-VISUAL-{i:06d}", rng=rng)
        print(
            f">>> [navbench-wm-visual] episode {episode.episode_id}: goal={episode.goal.to_dict()} "
            f"target={episode.target_instance_name} shortest_path_m={episode.shortest_path_m:.2f}",
            flush=True,
        )

        omni.usd.get_context().get_selection().clear_selected_prim_paths()
        outcome = run_episode(
            episode,
            build,
            agent,
            simulation_app,
            rendering_dt=config.RENDERING_DT,
            go2_prim_path=f"/World/Go2WmVisualEpisode{i}",
        )
        print(
            f">>> [navbench-wm-visual] episode {episode.episode_id} done: "
            f"success={outcome.episode_success} reason={outcome.termination_reason.value} "
            f"path_length_m={outcome.path_length_m:.2f} spl={outcome.spl:.3f}",
            flush=True,
        )

    print(">>> [navbench-wm-visual] demo finished -- closing", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        import traceback

        traceback.print_exc()
        simulation_app.close()
        sys.exit(1)
    simulation_app.close()
