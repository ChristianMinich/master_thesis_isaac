"""Sensor recordings -> fixed-shape multimodal observations for the world model.

One code path serves both training (sessions written by `isaac_unitree_starter/
data_logger.py`) and live control (the dict `DataLogger.log_step` returns), so the model
never sees differently processed inputs at deployment. No Isaac imports.

A model step is one 10 Hz camera/LiDAR frame plus the 50 Hz proprioception since the last one:

    rgb      3 x 64 x 64   [-0.5, 0.5]
    depth    1 x 64 x 64   metres / MAX_RANGE_M, clipped to 1
    lidar    1 x 16 x 64   range image (elevation x azimuth), same scaling
    proprio  5 x 65        gravity, IMU, joint pos/vel/effort, actuator targets, foot contacts

The goal (cos/sin of bearing, distance / 10) travels alongside but is not a model input: the
model predicts how the robot moves, and progress toward any goal follows from geometry.

`motion` (what the robot actually did between frames) is the main prediction target.
`base_velocity` (body frame) is privileged: a reconstruction target, never an input.
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import cv2
import numpy as np

IMAGE_SIZE = 64
LIDAR_SHAPE = (16, 64)
LIDAR_ELEVATION_DEG = (-15.5, 10.5)  # the Go2's mounted scanner spans -15..10
MAX_RANGE_M = 10.0
PROPRIO_STACK = 5
PROPRIO_DIM = 65
GOAL_DIM = 3
ACTION_DIM = 3
MODEL_HZ = 10.0

FEET = ("FL", "FR", "RL", "RR")
INPUT_KEYS = ("rgb", "depth", "lidar", "proprio")
CACHE_NAME = "model_frames_v2.npz"


def rgb_frame(rgb: np.ndarray) -> np.ndarray:
    small = cv2.resize(rgb[..., :3], (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_AREA)
    return small.transpose(2, 0, 1).astype(np.uint8)


def depth_frame(depth: np.ndarray) -> np.ndarray:
    depth = np.nan_to_num(np.squeeze(depth), nan=MAX_RANGE_M, posinf=MAX_RANGE_M, neginf=0.0)
    small = cv2.resize(depth.astype(np.float32), (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_NEAREST)
    return (np.clip(small, 0.0, MAX_RANGE_M) / MAX_RANGE_M)[None]


def lidar_frame(points: np.ndarray) -> np.ndarray:
    """Nearest return per (elevation, azimuth) cell; 1.0 where nothing was hit."""
    rows, cols = LIDAR_SHAPE
    image = np.ones(LIDAR_SHAPE, dtype=np.float32)
    if len(points):
        distance = np.linalg.norm(points, axis=-1)
        points, distance = points[distance > 1e-3], distance[distance > 1e-3]
        elevation = np.degrees(np.arcsin(np.clip(points[:, 2] / distance, -1.0, 1.0)))
        azimuth = np.arctan2(points[:, 1], points[:, 0])
        low, high = LIDAR_ELEVATION_DEG
        row = np.clip((high - elevation) / (high - low) * rows, 0, rows - 1).astype(int)
        col = ((math.pi - azimuth) / (2 * math.pi) * cols).astype(int) % cols
        np.minimum.at(image, (row, col), np.minimum(distance, MAX_RANGE_M) / MAX_RANGE_M)
    return image[None]


def _body_rotation(row: dict) -> np.ndarray:
    """World-to-body rotation matrix from the logged base quaternion."""
    w, x, y, z = (float(row[f"base_quat_{k}"]) for k in "wxyz")
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y + w * z), 2 * (x * z - w * y)],
            [2 * (x * y - w * z), 1 - 2 * (x * x + z * z), 2 * (y * z + w * x)],
            [2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)],
        ]
    )


def _flag(value) -> float:
    return float(value if isinstance(value, (bool, np.bool_)) else str(value) == "True")


def proprio_vector(row: dict, dof_names: list[str]) -> np.ndarray:
    def joints(kind: str) -> np.ndarray:
        return np.array([float(row[f"joint_{kind}_{name}"]) for name in dof_names])

    values = np.concatenate(
        [
            _body_rotation(row) @ np.array([0.0, 0.0, -1.0]),
            np.array([float(row[f"imu_linacc_{k}"]) for k in "xyz"]) / 9.81,
            np.array([float(row[f"imu_angvel_{k}"]) for k in "xyz"]),
            joints("pos"),
            joints("vel") * 0.05,
            joints("effort") / 23.5,
            np.array([float(row[f"action_{i}"]) for i in range(12)]) * 0.25,
            np.array([_flag(row[f"foot_{foot}_in_contact"]) for foot in FEET]),
            np.array([float(row[f"foot_{foot}_force"]) for foot in FEET]) / 100.0,
        ]
    )
    return np.clip(np.nan_to_num(values), -10.0, 10.0).astype(np.float32)


def base_velocity(row: dict) -> np.ndarray:
    world = np.array([float(row[f"base_linvel_{k}"]) for k in "xyz"])
    return (_body_rotation(row) @ world).astype(np.float32)


def base_xy(row: dict) -> np.ndarray:
    return np.array([float(row["base_pos_x"]), float(row["base_pos_y"])])


def _yaw(row: dict) -> float:
    w, x, y, z = (float(row[f"base_quat_{k}"]) for k in "wxyz")
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def goal_vector(row: dict, goal: list[float] | None) -> np.ndarray:
    if goal is None:
        return np.zeros(GOAL_DIM, dtype=np.float32)
    dx, dy = np.asarray(goal[:2]) - base_xy(row)
    bearing = math.atan2(dy, dx) - _yaw(row)
    return np.array([math.cos(bearing), math.sin(bearing), math.hypot(dx, dy) / 10.0], dtype=np.float32)


def progress_reward(previous: dict, row: dict, goal: list[float] | None) -> float:
    """Speed toward the goal (m/s) since `previous`; body-forward speed if there is no goal."""
    before, after = base_xy(previous), base_xy(row)
    if goal is None:
        yaw = _yaw(previous)
        moved = float((after - before) @ np.array([math.cos(yaw), math.sin(yaw)]))
    else:
        target = np.asarray(goal[:2])
        moved = float(np.linalg.norm(target - before) - np.linalg.norm(target - after))
    return moved * MODEL_HZ


def stack_proprio(history: list[np.ndarray]) -> np.ndarray:
    """Last PROPRIO_STACK vectors, oldest first, repeating the oldest to fill."""
    recent = history[-PROPRIO_STACK:]
    return np.stack([recent[0]] * (PROPRIO_STACK - len(recent)) + recent)


def live_observation(record: dict, history: list[np.ndarray], goal: list[float] | None) -> dict[str, np.ndarray]:
    """Model inputs from a live `DataLogger.log_step` result; `history` ends with this tick's proprio."""
    return {
        "rgb": rgb_frame(record["camera"]["rgb"]),
        "depth": depth_frame(record["camera"]["depth"]),
        "lidar": lidar_frame(record["lidar"].get("points", np.zeros((0, 3)))),
        "proprio": stack_proprio(history),
        "goal": goal_vector(record["row"], goal),
    }


def load_session(session: Path) -> dict[str, np.ndarray]:
    """One recorded episode as time-major arrays (cached next to the recording).

    `action[t]` is the command that was active on the way *to* frame t, matching RSSM's
    `prev_action`; `reward[t]` was earned over that same interval.
    """
    session = Path(session)
    cache = session / CACHE_NAME
    if cache.exists():
        with np.load(cache) as stored:
            return dict(stored)

    metadata = json.loads((session / "session_metadata.json").read_text())
    outcome = json.loads((session / "episode.json").read_text())
    goal, dof_names = outcome["goal_position"], metadata["dof_names"]
    with open(session / "telemetry.csv", newline="") as handle:
        rows = list(csv.DictReader(handle))

    frames: dict[str, list] = {k: [] for k in (*INPUT_KEYS, "goal", "base_velocity", "action", "reward", "xy", "yaw")}
    history: list[np.ndarray] = []
    previous = None
    for row in rows:
        history.append(proprio_vector(row, dof_names))
        if not (row["rgb_file"] and row["depth_file"]):
            continue
        bgr = cv2.imread(str(session / "rgb" / row["rgb_file"]))
        points = np.zeros((0, 3))
        if row["lidar_file"]:
            with np.load(session / "lidar" / row["lidar_file"]) as scan:
                points = scan["points"]
        frames["rgb"].append(rgb_frame(bgr[..., ::-1]))
        frames["depth"].append(depth_frame(np.load(session / "depth" / row["depth_file"])))
        frames["lidar"].append(lidar_frame(points))
        frames["proprio"].append(stack_proprio(history))
        frames["goal"].append(goal_vector(row, goal))
        frames["base_velocity"].append(base_velocity(row))
        frames["action"].append(np.array([float(row[k]) for k in ("cmd_vx", "cmd_vy", "cmd_wz")], dtype=np.float32))
        frames["reward"].append(np.float32(0.0 if previous is None else progress_reward(previous, row, goal)))
        frames["xy"].append(base_xy(row).astype(np.float32))
        frames["yaw"].append(np.float32(_yaw(row)))
        previous = row

    if not frames["rgb"]:
        raise ValueError(f"{session} contains no camera frames")
    arrays = {k: np.stack(v) for k, v in frames.items()}
    arrays["previous_xy"] = np.concatenate([arrays["xy"][:1], arrays["xy"][:-1]])
    arrays["has_goal"] = np.full(len(arrays["reward"]), goal is not None)
    arrays["continue"] = np.ones(len(arrays["reward"]), dtype=np.float32)
    if outcome["outcome"] == "fall":
        arrays["continue"][-1] = 0.0
    np.savez_compressed(cache, **arrays)
    return arrays


def motion_between_frames(xy: np.ndarray, yaw: np.ndarray) -> np.ndarray:
    """(T, 3) forward/left velocity and yaw rate over the interval ending at each frame.

    Same axes and units as the velocity command; expressed in the interval's starting heading.
    """
    step, turn = np.diff(xy, axis=0, prepend=xy[:1]), np.diff(yaw, prepend=yaw[:1])
    turn = (turn + np.pi) % (2 * np.pi) - np.pi
    before = np.concatenate([yaw[:1], yaw[:-1]])
    cos, sin = np.cos(before), np.sin(before)
    forward, left = cos * step[:, 0] + sin * step[:, 1], -sin * step[:, 0] + cos * step[:, 1]
    return (np.stack([forward, left, turn], -1) * MODEL_HZ).astype(np.float32)


def find_sessions(root: Path) -> list[Path]:
    """Completed episodes under `root`; interrupted recordings have no episode.json."""
    return sorted(p.parent for p in Path(root).rglob("episode.json"))
