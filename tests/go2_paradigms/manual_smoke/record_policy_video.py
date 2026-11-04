"""Record a video of a *loaded checkpoint* driving the robot deterministically (not
random actions like record_video.py) -- the visual half of "did it actually learn
anything." Camera-placement approach is the same two-pass fix as record_video.py.

Run with:
    <isaacsim>/python.sh tests/go2_paradigms/manual_smoke/record_policy_video.py <checkpoint.pt> [out_dir] [max_init_terrain_level] [algo] [obs_group] [arm_id]
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT / "src"))

from isaaclab.app import AppLauncher

app_launcher = AppLauncher(
    headless=True,
    enable_cameras=True,
    experience="/home/deepspace/Dokumente/dettler/IsaacLab/apps/isaaclab.python.headless.rendering.kit",
)
simulation_app = app_launcher.app

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
from isaaclab.envs import ManagerBasedRLEnv  # noqa: E402
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper  # noqa: E402

from go2_paradigms.agents.dreamer_agent import DreamerAgent  # noqa: E402
from go2_paradigms.agents.fasttd3_agent import FastTD3Agent  # noqa: E402
from go2_paradigms.agents.ppo_agent import PPOAgent  # noqa: E402
from go2_paradigms.core.types import ObsBatch  # noqa: E402
from go2_paradigms.env.go2_obstacle_env_cfg import Go2ObstacleEnvCfg_PLAY  # noqa: E402

_AGENT_CLASSES = {"ppo": PPOAgent, "fasttd3": FastTD3Agent, "dreamer": DreamerAgent}

NUM_ENVS = 2
NUM_STEPS = 250  # 5s at 50Hz -- long enough to show a fall if/when it happens


def _build_cfg(max_init_terrain_level: int | None):
    cfg = Go2ObstacleEnvCfg_PLAY()
    cfg.scene.num_envs = NUM_ENVS
    cfg.sim.device = "cuda:0"
    cfg.seed = 42
    if max_init_terrain_level is not None:
        cfg.scene.terrain.max_init_terrain_level = max_init_terrain_level
    return cfg


def main(checkpoint: str, video_dir: str, max_init_terrain_level: int | None, algo: str, obs_group: str, arm_id: str) -> None:
    print("[video] pass 1: discovering env 0's real world position ...", flush=True)
    # MUST wrap the probe env in the exact same RecordVideo+RslRlVecEnvWrapper stack as
    # the real recording pass, not a bare ManagerBasedRLEnv -- those wrappers' own
    # __init__/reset bookkeeping consumes RNG draws before the environment's own
    # reset-time pose randomization runs, so a bare-env probe silently reset to a
    # *different* robot pose than the real (wrapped) pass ends up at, and the camera
    # (aimed at the probe's position) missed the robot for the entire clip -- confirmed
    # by every extracted frame of the first attempt being pixel-identical (a static
    # camera pointed at empty space the whole time, not a rendering bug).
    probe_raw = ManagerBasedRLEnv(cfg=_build_cfg(max_init_terrain_level), render_mode="rgb_array")
    probe_recorded = gym.wrappers.RecordVideo(
        probe_raw, video_folder=f"{video_dir}_probe_discard", step_trigger=lambda step: False, disable_logger=True
    )
    probe_env = RslRlVecEnvWrapper(probe_recorded, clip_actions=None)
    rx, ry, rz = probe_raw.scene["robot"].data.root_pos_w.torch[0].tolist()
    probe_env.close()

    cfg = _build_cfg(max_init_terrain_level)
    cfg.viewer.eye = (rx + 1.4, ry - 1.4, rz + 0.8)
    cfg.viewer.lookat = (rx, ry, rz)
    print(f"[video] pass 2: recording {NUM_STEPS} steps with checkpoint={checkpoint} ...", flush=True)

    raw_env = ManagerBasedRLEnv(cfg=cfg, render_mode="rgb_array")
    # RecordVideo needs a plain gymnasium.Env -- must wrap BEFORE RslRlVecEnvWrapper,
    # which no longer satisfies gym.Env's interface (matches this project's own
    # rl/isaac_lab/train.py ordering: RecordVideo first, then RslRlVecEnvWrapper).
    recorded_env = gym.wrappers.RecordVideo(
        raw_env,
        video_folder=video_dir,
        step_trigger=lambda step: step == 0,
        video_length=NUM_STEPS - 5,
        disable_logger=True,
    )
    env = RslRlVecEnvWrapper(recorded_env, clip_actions=None)
    actual_pos = raw_env.scene["robot"].data.root_pos_w.torch[0].tolist()
    print(f"[video] DEBUG probe pos=({rx:.2f},{ry:.2f},{rz:.2f}) pass2 actual pos={actual_pos}", flush=True)
    agent_cls = _AGENT_CLASSES[algo]
    agent = agent_cls(arm_id=arm_id, obs_group=obs_group, critic_group="critic", env=env, device="cuda:0")
    agent.load(checkpoint)

    obs_batch = ObsBatch(dict(env.get_observations()))

    frame_diffs = []
    last_frame = None
    for i in range(NUM_STEPS):
        action_batch = agent.act(obs_batch, deterministic=True)
        next_obs_td, reward, dones, extras = env.step(action_batch.applied())
        obs_batch = ObsBatch(dict(next_obs_td))
        # Sanity-check frames are not blank/static as they're produced, not just at the
        # end -- the earlier "robot invisible in frames" bug looked fine until someone
        # actually inspected pixel variance, so do that inline this time.
        frame = raw_env.render()
        if frame is not None:
            arr = np.asarray(frame)
            if last_frame is not None:
                frame_diffs.append(float(np.abs(arr.astype(int) - last_frame.astype(int)).mean()))
            last_frame = arr
        if i % 50 == 0:
            print(f"[video] step {i}", flush=True)

    env.close()
    if frame_diffs:
        print(
            f"[video] frame-to-frame pixel diff: mean={sum(frame_diffs)/len(frame_diffs):.4f} "
            f"max={max(frame_diffs):.4f} (near-zero for all frames means a static/blank recording)",
            flush=True,
        )
    print(f"[video] DONE -- see {video_dir}/rl-video-step-0.mp4", flush=True)


if __name__ == "__main__":
    ckpt = sys.argv[1] if len(sys.argv) > 1 else "/tmp/go2_paradigms_train_a0/a0_final.pt"
    out_dir = sys.argv[2] if len(sys.argv) > 2 else "/tmp/go2_paradigms_policy_video"
    init_level = int(sys.argv[3]) if len(sys.argv) > 3 else 0
    algo_arg = sys.argv[4] if len(sys.argv) > 4 else "ppo"
    obs_group_arg = sys.argv[5] if len(sys.argv) > 5 else "policy_scan"
    arm_id_arg = sys.argv[6] if len(sys.argv) > 6 else "A0"
    main(ckpt, out_dir, init_level, algo_arg, obs_group_arg, arm_id_arg)
    simulation_app.close()
