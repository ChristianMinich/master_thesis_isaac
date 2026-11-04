"""Non-headless, interactive viewer: load a trained checkpoint and watch it drive
Go2 across the obstacle course in a live Isaac Sim GUI window (not a recorded video).

Launch mechanics, found the hard way this session -- on this machine/display, the two
"obvious" launch paths each break a different half of what's needed:

  - `isaaclab.app.AppLauncher(headless=False, experience=".../isaaclab.python.kit")`
    (this project's usual launcher): GPU physics works fine, but Kit's window is never
    actually registered with the X server (confirmed via `xlsclients` -- the process
    runs and steps normally, just with nothing on screen). Reproduced identically with
    the *other*, already-proven `rl/isaac_lab/evaluate.py` in this repo, so it's an
    environment/Kit-extension issue, not a go2_paradigms bug.
  - Bare `isaacsim.SimulationApp({"headless": False})` (no AppLauncher, no explicit
    experience file -- matches `isaac_unitree_starter/main.py`'s own launch): the
    window *does* appear, but constructing `ManagerBasedRLEnv` with GPU (`cuda:0`)
    physics crashes inside `isaaclab_physx`'s articulation buffer setup with a
    Warp/Fabric type error (`ProxyArray` vs `array(ndim=2, dtype=transformf)`) --
    some Fabric/extension-version skew between this isaacsim install's default
    experience and the isaaclab_physx checkout's warp kernels. Also, with no explicit
    `experience=`, `SimulationApp` defaults to `isaacsim.exp.base.python.kit` -- a
    lightweight "base" profile that opens a real window but renders no scene content
    at all (confirmed: window opens, viewport stays empty -- it lacks the RTX Hydra
    render delegate the "full" profile has).

  Fix: bare `SimulationApp` (for the working window) + explicit
  `experience=".../isaacsim.exp.full.kit"` (Isaac Sim's own full RTX-rendering
  profile -- has actual scene content, unlike the base profile SimulationApp defaults
  to) + `cfg.sim.device = "cpu"` (the Warp/Fabric crash above is specifically in the
  GPU-buffer composition path; CPU physics sidesteps it entirely) + the agent's own
  device set to "cpu" too, so its network/obs-normalizer don't hit a cross-device
  tensor mismatch against CPU-resident observations. Verified end to end
  (`/tmp/test_bare_full_cpu.py`, 4 envs, 20s step loop, zero fatal errors, real window
  titled "Isaac Sim Full 6.0.0" confirmed in `xwininfo`) before folding into this
  script. A handful of asset-importer-tool extensions fail to load (missing system
  `libxml2.so.2`, an unrelated packaging gap) -- harmless, they're USD/FBX import UI,
  not touched by anything RL-related here. CPU physics at num_envs=4 is trivially
  fast -- this script is for watching, not for training.

Run with:
    <isaacsim>/python.sh tests/go2_paradigms/manual_smoke/play_policy_gui.py \\
        --arm B0 --algo fasttd3 --obs-group policy_scan --checkpoint /tmp/go2_paradigms_train_b0/b0_final.pt

Close the Isaac Sim window (or Ctrl+C in this terminal) to stop.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT / "src"))


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--arm", default="B0")
    parser.add_argument("--algo", default="fasttd3", choices=["ppo", "fasttd3", "dreamer"])
    parser.add_argument("--obs-group", default="policy_scan")
    parser.add_argument("--checkpoint", default="/tmp/go2_paradigms_train_b0/b0_final.pt")
    parser.add_argument("--num-envs", type=int, default=4)
    parser.add_argument("--num-steps", type=int, default=100_000, help="Effectively unbounded -- close the window to stop earlier.")
    return parser.parse_args(argv)


def main() -> None:
    args = parse_args(sys.argv[1:])

    from isaacsim import SimulationApp

    simulation_app = SimulationApp(
        {"headless": False},
        experience="/home/deepspace/Dokumente/dettler/isaacsim/apps/isaacsim.exp.full.kit",
    )

    import torch  # noqa: E402
    from isaaclab.envs import ManagerBasedRLEnv  # noqa: E402
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper  # noqa: E402

    from go2_paradigms.agents.dreamer_agent import DreamerAgent  # noqa: E402
    from go2_paradigms.agents.fasttd3_agent import FastTD3Agent  # noqa: E402
    from go2_paradigms.agents.ppo_agent import PPOAgent  # noqa: E402
    from go2_paradigms.core.types import ObsBatch  # noqa: E402
    from go2_paradigms.env.go2_obstacle_env_cfg import Go2ObstacleEnvCfg_PLAY  # noqa: E402

    agent_cls = {"ppo": PPOAgent, "fasttd3": FastTD3Agent, "dreamer": DreamerAgent}[args.algo]

    cfg = Go2ObstacleEnvCfg_PLAY()
    cfg.scene.num_envs = args.num_envs
    cfg.sim.device = "cpu"  # see module docstring -- sidesteps the GPU Warp/Fabric crash
    print(f"[play] building env: num_envs={args.num_envs} device={cfg.sim.device}", flush=True)
    raw_env = ManagerBasedRLEnv(cfg=cfg)
    env = RslRlVecEnvWrapper(raw_env, clip_actions=None)

    # The default viewport camera looks at the world origin, but the terrain generator
    # spawns env 0's robot tens of meters away (e.g. (-28, -75, 0.4) seen this session)
    # -- so even with a fully working render pipeline, the camera was simply pointed at
    # empty space the whole time. Same root cause `record_policy_video.py`'s own
    # "pass 1: discover env 0's real world position" comment already documents for the
    # headless/RecordVideo case; this is the live-viewport equivalent, done after env
    # construction instead of via a throwaway probe env.
    robot_pos = raw_env.scene["robot"].data.root_pos_w.torch[0].tolist()
    print(f"[play] aiming camera at robot 0's real spawn position: {robot_pos}", flush=True)
    from isaacsim.core.utils.viewports import set_camera_view

    rx, ry, rz = robot_pos
    set_camera_view(eye=[rx + 3.0, ry - 3.0, rz + 2.0], target=[rx, ry, rz])

    agent = agent_cls(arm_id=args.arm, obs_group=args.obs_group, critic_group="critic", env=env, device="cpu")
    agent.load(args.checkpoint)
    print(f"[play] loaded {args.arm} ({args.algo}) from {args.checkpoint}, param_count={agent.param_count}", flush=True)

    from omni.kit.viewport.utility import capture_viewport_to_file, get_active_viewport

    # `env.step()` alone drives isaaclab's own physics/sensor-render pipeline but never
    # pumps Kit's own app/UI/viewport-compositor event loop -- confirmed missing by
    # comparing against `isaac_unitree_starter/main.py`'s own proven interactive loop,
    # which explicitly starts the timeline and calls `simulation_app.update()` every
    # single iteration. Without it, the window exists and physics steps correctly, but
    # nothing ever gets (re)composited to the screen.
    import omni.timeline

    omni.timeline.get_timeline_interface().play()
    simulation_app.update()

    obs_batch = ObsBatch(dict(env.get_observations()))
    print("[play] running -- close the Isaac Sim window (or Ctrl+C here) to stop.", flush=True)
    with torch.inference_mode():
        for step in range(args.num_steps):
            if not simulation_app.is_running():
                break
            action_batch = agent.act(obs_batch, deterministic=True)
            next_obs_td, _reward, _dones, _extras = env.step(action_batch.applied())
            obs_batch = ObsBatch(dict(next_obs_td))
            simulation_app.update()
            if step in (50, 100, 150):
                shot_path = f"/tmp/go2_paradigms_viewport_screenshot_step{step}.png"
                capture_viewport_to_file(get_active_viewport(), shot_path)
                print(f"[play] scheduled screenshot -> {shot_path}", flush=True)
            if step % 500 == 0:
                mean_terrain_level = raw_env.scene.terrain.terrain_levels.float().mean().item()
                print(f"[play] step={step} mean_terrain_level={mean_terrain_level:.3f}", flush=True)

    env.close()
    simulation_app.close()


if __name__ == "__main__":
    main()
