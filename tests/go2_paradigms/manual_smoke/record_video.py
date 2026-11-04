"""Record a short video of the Go2 robot standing on the go2_obstacle_v1 terrain --
headless (no display needed), via Isaac Lab's own RecordVideo path.

Run with: <isaacsim>/python.sh tests/go2_paradigms/manual_smoke/record_video.py [out_dir]

Camera placement note: `cfg.viewer.eye`/`lookat` are copied into
`cfg.video_recorder.eye`/`lookat` as literal WORLD-SPACE coordinates at
`ManagerBasedRLEnv.__init__` (confirmed by reading isaaclab/envs/manager_based_rl_env.py
directly) -- they are NOT relative to any environment origin, even with
`viewer.origin_type = "env"` (that only affects the interactive `ViewportCameraController`,
which isn't constructed at all in headless mode). Since TRAIN_TERRAINS scatters each
env's origin tens of metres apart across its curriculum grid, a camera aimed at
world (0,0,0)-ish sees nothing. This script builds the env once (untracked) to read
env 0's real world position, then rebuilds it with the camera pointed there --
`cfg.seed` is pinned so both builds place env 0 identically.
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
import torch  # noqa: E402
from isaaclab.envs import ManagerBasedRLEnv  # noqa: E402

from go2_paradigms.env.go2_obstacle_env_cfg import Go2ObstacleEnvCfg_PLAY  # noqa: E402

NUM_ENVS = 2
NUM_STEPS = 160


def _build_cfg() -> Go2ObstacleEnvCfg_PLAY:
    cfg = Go2ObstacleEnvCfg_PLAY()
    cfg.scene.num_envs = NUM_ENVS
    cfg.sim.device = "cpu"
    cfg.seed = 42
    return cfg


def main(video_dir: str) -> None:
    print("[video] pass 1: discovering env 0's real world position ...", flush=True)
    probe_env = ManagerBasedRLEnv(cfg=_build_cfg())
    probe_env.reset()
    rx, ry, rz = probe_env.scene["robot"].data.root_pos_w.torch[0].tolist()
    print(f"[video] robot spawn = ({rx:.2f}, {ry:.2f}, {rz:.2f})", flush=True)
    probe_env.close()

    cfg = _build_cfg()
    cfg.viewer.eye = (rx + 1.2, ry - 1.2, rz + 0.7)
    cfg.viewer.lookat = (rx, ry, rz)
    print(f"[video] pass 2: recording to {video_dir} ...", flush=True)

    env = ManagerBasedRLEnv(cfg=cfg, render_mode="rgb_array")
    env = gym.wrappers.RecordVideo(
        env,
        video_folder=video_dir,
        step_trigger=lambda step: step == 0,
        video_length=NUM_STEPS - 10,
        disable_logger=True,
    )
    env.reset()

    num_actions = env.unwrapped.action_manager.total_action_dim
    device = env.unwrapped.device
    for i in range(NUM_STEPS):
        actions = 0.05 * torch.randn(NUM_ENVS, num_actions, device=device)
        env.step(actions)
        if i % 40 == 0:
            print(f"[video] step {i}", flush=True)

    env.close()
    print(f"[video] DONE -- see {video_dir}/rl-video-step-0.mp4", flush=True)


if __name__ == "__main__":
    out_dir = sys.argv[1] if len(sys.argv) > 1 else "/tmp/go2_paradigms_video"
    main(out_dir)
    simulation_app.close()
