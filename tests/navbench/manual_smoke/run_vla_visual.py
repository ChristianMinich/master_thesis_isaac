"""Visual (non-headless) demo of the trained VLA policy acting live in Isaac Sim.

Not a pytest test, and NOT a training script -- it loads the already-trained
checkpoint (`agents/vla_policy_weights.pt`, produced by
`agents/train_vla_policy.py`'s fast pure-Python behavior-cloning loop) and
shows that frozen policy's live rollout/inference in the real F1 plant-room
scene, through the real sensor-grounded harness (`sim.inspection_env.
run_episode`, `sim.perception.CameraTargetDetector`). Training itself never
happens here, and never happens inside real Isaac Sim at all in this
project -- training live against full PhysX would be far too slow to be
practical for hundreds of behavior-cloning episodes, which is exactly why
`train_vla_policy.py` collects demonstrations in a lightweight pure-Python
kinematic proxy instead (see that module's docstring). This script is purely
a visualization of the resulting policy's live inference, modeled on
`isaac_unitree_starter/main.py`'s non-headless `SimulationApp` pattern
combined with `run_vla_smoke.py`'s harness-driving logic (same
SimulationManager/RenderingManager setup, same per-episode unique
`go2_prim_path` discipline -- see that script and PLAN_BENCHMARK.md for why).

Run with (needs a display -- confirmed this session that `DISPLAY=:0` has a
real one; no interactive exit key handling is implemented, so running it
under `timeout` and letting that kill the window is expected, not a bug)::

    DISPLAY=:0 timeout 30 <isaacsim>/python.sh tests/navbench/manual_smoke/run_vla_visual.py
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
from navbench.agents.vla_policy import DEFAULT_CHECKPOINT_PATH, VLAPolicyAgent, render_category_instruction  # noqa: E402
from navbench.sim.inspection_env import generate_episode, run_episode  # noqa: E402

NUM_EPISODES = 1  # temporarily reduced for a single clean visual demo
"""Several episodes queued up so a short, externally-timed-out run (see module
docstring) still has something to show on screen rather than finishing before
the window is even visible."""


def main() -> None:
    if not DEFAULT_CHECKPOINT_PATH.exists():
        raise FileNotFoundError(
            f"no trained VLA policy checkpoint at {DEFAULT_CHECKPOINT_PATH} -- run "
            "`PYTHONPATH=src <isaacsim>/python.sh src/navbench/agents/train_vla_policy.py` first"
        )

    print(">>> [navbench-vla-visual] configuring SimulationManager", flush=True)
    SimulationManager.set_backend(config.PHYSICS_BACKEND)
    SimulationManager.set_physics_sim_device(config.PHYSICS_DEVICE)
    SimulationManager.set_physics_dt(config.PHYSICS_DT)
    RenderingManager.set_dt(config.RENDERING_DT)

    print(">>> [navbench-vla-visual] creating physics scene", flush=True)
    define_prim("/World/PhysicsScene", "PhysicsScene")

    rng = random.Random(2026)

    for i in range(NUM_EPISODES):
        print(f">>> [navbench-vla-visual] episode {i}: building F1 layout", flush=True)
        episode, build = generate_episode(seed=3000 + i, episode_id=f"F1-VLA-VIS-{i:06d}", rng=rng)
        instruction_text, _paraphrase_id = render_category_instruction(episode.goal.semantic_class)
        print(
            f">>> [navbench-vla-visual] episode {episode.episode_id}: goal={episode.goal.to_dict()} "
            f"instruction={instruction_text!r} target={episode.target_instance_name}",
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
            go2_prim_path=f"/World/Go2VlaVisualEpisode{i}",
        )
        print(
            f">>> [navbench-vla-visual] episode {episode.episode_id} done: "
            f"success={outcome.episode_success} reason={outcome.termination_reason.value} "
            f"path_length_m={outcome.path_length_m:.2f}",
            flush=True,
        )

    print(">>> [navbench-vla-visual] VISUAL DEMO DONE", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        import traceback

        traceback.print_exc()
        simulation_app.close()
        sys.exit(1)
    simulation_app.close()
