"""Visual rollout of the trained ``RLPolicyAgent`` in the real F1 scene.

**What this script shows, and what it does not**: RL *training* happens
entirely in the fast pure-Python kinematic proxy env
(``agents/rl_proxy_env.ProxyNavEnv``, driven by ``agents/train_rl_policy.py``)
-- training live against Isaac Sim rollouts would be far too slow to be
practical (a few thousand proxy episodes finish in well under a minute on
CPU; a few thousand real Isaac Sim episodes would take hours). This script
does **not** show training in progress. It opens a real (non-headless) Isaac
Sim viewport and runs the *already-trained* policy's live inference/rollout
against the real sensor-grounded harness (``sim.inspection_env.run_episode``,
real F1 plant-room layout, real frozen Go2 ``Go2FlatTerrainPolicy``, real
camera/LiDAR-based ``SensorPerception`` -- see ``sim/perception.py``) so a
human can actually watch one of this round's trained rollouts happen, not
just read an aggregated metrics dict.

Modeled on ``isaac_unitree_starter/main.py``'s non-headless
``SimulationApp({"headless": False})`` pattern combined with
``run_rl_smoke.py``'s harness-driving logic (same boilerplate, same agent,
same ``generate_episode``/``run_episode`` calls -- only ``headless`` and the
episode count differ). Run with:

    DISPLAY=:0 PYTHONPATH=src <isaacsim>/python.sh tests/navbench/manual_smoke/run_rl_visual.py

This opens a window and keeps running until the process is killed/times out
(or ``NUM_EPISODES`` episodes complete) -- there is no interactive exit-key
handling, so a wrapping ``timeout`` (or Ctrl-C) forcibly closing it mid-
episode is expected, not a bug, the same way this session's own non-headless
Isaac Sim verification worked.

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

simulation_app = SimulationApp({"headless": False})

import omni.usd  # noqa: E402
from isaacsim.core.experimental.utils.stage import define_prim  # noqa: E402
from isaacsim.core.rendering_manager import RenderingManager  # noqa: E402
from isaacsim.core.simulation_manager import SimulationManager  # noqa: E402

import app_config as config  # noqa: E402
from navbench.agents.rl_policy import DEFAULT_CHECKPOINT, RLPolicyAgent  # noqa: E402
from navbench.sim.inspection_env import generate_episode, run_episode  # noqa: E402

NUM_EPISODES = 1  # temporarily reduced for a single clean visual demo
"""A visual demo doesn't need a statistically meaningful sample -- just
enough episodes queued up that the window stays busy however long the
wrapping ``timeout`` (or a human) lets it run."""


def main() -> None:
    if not DEFAULT_CHECKPOINT.exists():
        raise FileNotFoundError(
            f"no RL checkpoint at {DEFAULT_CHECKPOINT} -- run "
            "`PYTHONPATH=src <isaacsim>/python.sh src/navbench/agents/train_rl_policy.py` first"
        )

    print(">>> [navbench-rl-visual] configuring SimulationManager", flush=True)
    SimulationManager.set_backend(config.PHYSICS_BACKEND)
    SimulationManager.set_physics_sim_device(config.PHYSICS_DEVICE)
    SimulationManager.set_physics_dt(config.PHYSICS_DT)
    RenderingManager.set_dt(config.RENDERING_DT)

    print(">>> [navbench-rl-visual] creating physics scene", flush=True)
    define_prim("/World/PhysicsScene", "PhysicsScene")

    print(
        f">>> [navbench-rl-visual] loading RL policy checkpoint from {DEFAULT_CHECKPOINT}",
        flush=True,
    )
    agent = RLPolicyAgent()
    rng = random.Random(2026)

    for i in range(NUM_EPISODES):
        agent.reset()  # fresh elapsed-time estimate for the new episode
        print(f">>> [navbench-rl-visual] episode {i}: building F1 layout", flush=True)
        episode, build = generate_episode(seed=2000 + i, episode_id=f"F1-RL-VISUAL-{i:06d}", rng=rng)
        print(
            f">>> [navbench-rl-visual] episode {episode.episode_id}: "
            f"goal={episode.goal.to_dict()} target={episode.target_instance_name} "
            f"shortest_path_m={episode.shortest_path_m:.2f}",
            flush=True,
        )

        omni.usd.get_context().get_selection().clear_selected_prim_paths()
        outcome = run_episode(
            episode,
            build,
            agent,
            simulation_app,
            rendering_dt=config.RENDERING_DT,
            go2_prim_path=f"/World/Go2RLVisualEpisode{i}",
        )
        print(
            f">>> [navbench-rl-visual] episode {episode.episode_id} done: "
            f"success={outcome.episode_success} reason={outcome.termination_reason.value} "
            f"path_length_m={outcome.path_length_m:.2f} spl={outcome.spl:.3f}",
            flush=True,
        )

    print(">>> [navbench-rl-visual] VISUAL DEMO DONE", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        import traceback

        traceback.print_exc()
        simulation_app.close()
        sys.exit(1)
    simulation_app.close()
