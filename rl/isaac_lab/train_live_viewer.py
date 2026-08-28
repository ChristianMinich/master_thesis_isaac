"""Live Kit-UI viewer for the obstacle-course student's actual inputs/outputs during
training -- RGB | depth | LiDAR (16-ray scan) | action (12 joint targets), updated in
place every few env.step() calls so it's visible as training progresses, not just a
one-off snapshot.

Same technique isaac_unitree_starter/live_viewer.py already uses and documents why:
Isaac Sim's bundled OpenCV is a headless build (no GTK/Qt/Cocoa), so cv2.imshow raises
"function not implemented" regardless of a working X display -- draw panels with cv2's
image-processing functions (which don't need a GUI backend), then hand the combined frame
to `omni.ui.ByteImageProvider` for actual display, Kit's native mechanism for a widget
whose pixel data is updated every frame.

Deliberately reads straight from `env.step()`'s own return value (a plain
Dict[str, torch.Tensor] -- see isaaclab.envs.common.VecEnvObs) rather than re-deriving
from the sensors: the "vision"/"actor" observation groups are already exactly what the
student network consumes that step, so this shows *precisely* the training data, not an
approximation of it.
"""

from __future__ import annotations

import cv2
import numpy as np
import omni.ui as ui
import torch

_WINDOW_TITLE = "Obstacle-course student: live inputs/outputs"

PANEL_W = 320
PANEL_H = 240
DEPTH_MAX_METERS = 10.0
LIDAR_MAX_RANGE = 10.0
INFO_BAR_H = 24


def _text_panel(lines: list[str], w: int, h: int) -> np.ndarray:
    panel = np.zeros((h, w, 3), dtype=np.uint8)
    for i, line in enumerate(lines):
        cv2.putText(panel, line, (8, 20 + i * 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    return panel


class TrainingLiveViewer:
    """Owns the Kit UI window; call update() with the raw env.step() obs dict + the
    action tensor that produced it. env_index selects which parallel env to display."""

    def __init__(self, env_index: int = 0) -> None:
        self.env_index = env_index
        combined_w = 4 * PANEL_W
        combined_h = PANEL_H + INFO_BAR_H
        self._combined_w = combined_w
        self._combined_h = combined_h
        self._image_provider = ui.ByteImageProvider()
        self._window = ui.Window(_WINDOW_TITLE, width=combined_w, height=combined_h + 24)
        with self._window.frame:
            with ui.VStack():
                ui.ImageWithProvider(self._image_provider, width=combined_w, height=combined_h)

    def _rgb_panel(self, vision: torch.Tensor) -> np.ndarray:
        rgb = vision[:3].permute(1, 2, 0).detach().cpu().numpy()
        if rgb.dtype != np.uint8:
            scale = 255.0 if rgb.max() <= 1.5 else 1.0
            rgb = np.clip(rgb * scale, 0, 255).astype(np.uint8)
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        return cv2.resize(bgr, (PANEL_W, PANEL_H))

    def _depth_panel(self, vision: torch.Tensor) -> np.ndarray:
        depth = vision[3].detach().cpu().numpy()
        clipped = np.clip(depth, 0.0, DEPTH_MAX_METERS)
        normalized = (clipped / DEPTH_MAX_METERS * 255.0).astype(np.uint8)
        colorized = cv2.applyColorMap(normalized, cv2.COLORMAP_TURBO)
        return cv2.resize(colorized, (PANEL_W, PANEL_H))

    def _lidar_panel(self, ranges: torch.Tensor) -> np.ndarray:
        """16 rays, evenly spaced 360 deg (matches sensors.py's LidarPatternCfg), drawn as
        line segments from center -- length proportional to range, so obstacles read as
        short spokes and open space as long ones."""
        panel = np.zeros((PANEL_H, PANEL_H, 3), dtype=np.uint8)
        center = PANEL_H // 2
        max_px = center - 10
        n = ranges.shape[0]
        ranges_np = ranges.detach().cpu().numpy()
        cv2.circle(panel, (center, center), 4, (0, 0, 255), -1)
        cv2.line(panel, (center, center), (center, center - 15), (0, 0, 255), 1)
        for i in range(n):
            angle = -np.pi + i * (2 * np.pi / n)  # sensor-local, 0 rad = forward (+x)
            frac = float(np.clip(ranges_np[i] / LIDAR_MAX_RANGE, 0.0, 1.0))
            length = frac * max_px
            # forward=+x drawn up-screen, left=+y drawn left-screen (matches LiveViewer's convention)
            x = center - length * np.sin(angle)
            y = center - length * np.cos(angle)
            color = (0, 255, 0) if frac > 0.3 else (0, 165, 255)
            cv2.line(panel, (center, center), (int(x), int(y)), color, 2)
        return cv2.resize(panel, (PANEL_W, PANEL_H))

    def _action_panel(self, action: torch.Tensor) -> np.ndarray:
        panel = np.zeros((PANEL_H, PANEL_W, 3), dtype=np.uint8)
        vals = action.detach().cpu().numpy()
        n = vals.shape[0]
        bar_w = PANEL_W // n
        scale = max(float(np.abs(vals).max()), 0.5)
        mid_y = PANEL_H // 2
        cv2.line(panel, (0, mid_y), (PANEL_W, mid_y), (80, 80, 80), 1)
        for i, v in enumerate(vals):
            bar_h = int(abs(v) / scale * (PANEL_H // 2 - 10))
            x0 = i * bar_w + 2
            x1 = (i + 1) * bar_w - 2
            color = (255, 140, 0) if v >= 0 else (255, 60, 60)
            if v >= 0:
                cv2.rectangle(panel, (x0, mid_y - bar_h), (x1, mid_y), color, -1)
            else:
                cv2.rectangle(panel, (x0, mid_y), (x1, mid_y + bar_h), color, -1)
        cv2.putText(panel, "action (12 joint targets)", (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
        return panel

    def update(self, obs: dict, action: torch.Tensor, info_text: str = "") -> None:
        try:
            vision = obs["vision"][self.env_index]
            actor = obs["actor"][self.env_index]
            lidar_ranges = actor[42:58]  # base_ang_vel(3)+projected_gravity(3)+joint_pos(12)+joint_vel(12)+last_action(12)
            act = action[self.env_index]

            rgb_panel = self._rgb_panel(vision)
            depth_panel = self._depth_panel(vision)
            lidar_panel = self._lidar_panel(lidar_ranges)
            action_panel = self._action_panel(act)

            top_row = np.hstack([rgb_panel, depth_panel, lidar_panel, action_panel])
            info_row = _text_panel([info_text], self._combined_w, INFO_BAR_H)
            combined_bgr = np.vstack([top_row, info_row])
            combined_rgba = cv2.cvtColor(combined_bgr, cv2.COLOR_BGR2RGBA)
            height, width = combined_rgba.shape[:2]
            self._image_provider.set_bytes_data(list(combined_rgba.tobytes()), [width, height])
        except Exception as exc:  # noqa: BLE001 -- never let the viewer crash training
            print(f"[train_live_viewer] update skipped: {exc}", flush=True)

    def close(self) -> None:
        self._window.visible = False
