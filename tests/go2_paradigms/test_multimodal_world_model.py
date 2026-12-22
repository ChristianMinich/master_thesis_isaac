"""Pure-python tests for the multimodal world model and its data path -- no Isaac Sim."""

from __future__ import annotations

import csv
import json
import math

import numpy as np
import pytest
import torch

cv2 = pytest.importorskip("cv2")

from go2_paradigms.data import multimodal as mm
from go2_paradigms.modules.multimodal_world_model import (
    LatentPlanner,
    MultimodalWorldModel,
    integrate_motion,
    load_world_model,
    to_model_inputs,
)
from go2_paradigms.modules.jepa_world_model import EMBED_DIM, JepaWorldModel, sigreg

DOFS = [f"{leg}_{joint}_joint" for joint in ("hip", "thigh", "calf") for leg in mm.FEET]


def _row(x: float = 0.0, y: float = 0.0, yaw: float = 0.0, **extra) -> dict:
    row = {f"base_pos_{k}": v for k, v in zip("xyz", (x, y, 0.35))}
    row |= {"base_quat_w": math.cos(yaw / 2), "base_quat_x": 0.0, "base_quat_y": 0.0, "base_quat_z": math.sin(yaw / 2)}
    row |= {f"base_linvel_{k}": 0.0 for k in "xyz"} | {f"imu_linacc_{k}": 0.0 for k in "xyz"}
    row |= {f"imu_angvel_{k}": 0.0 for k in "xyz"} | {f"action_{i}": 0.0 for i in range(12)}
    row |= {f"joint_{kind}_{n}": 0.0 for kind in ("pos", "vel", "effort") for n in DOFS}
    row |= {f"foot_{f}_in_contact": True for f in mm.FEET} | {f"foot_{f}_force": 40.0 for f in mm.FEET}
    row |= {"cmd_vx": 0.5, "cmd_vy": 0.0, "cmd_wz": 0.0}
    return row | extra


def _batch(T: int, B: int) -> dict[str, torch.Tensor]:
    return to_model_inputs(
        {
            "rgb": torch.randint(0, 255, (T, B, 3, 64, 64), dtype=torch.uint8),
            "depth": torch.rand(T, B, 1, 64, 64),
            "lidar": torch.rand(T, B, 1, *mm.LIDAR_SHAPE),
            "proprio": torch.randn(T, B, mm.PROPRIO_STACK, mm.PROPRIO_DIM),
            "base_velocity": torch.randn(T, B, 3),
            "action": torch.randn(T, B, mm.ACTION_DIM),
            "motion": torch.randn(T, B, 3),
            "continue": torch.ones(T, B),
        }
    )


def test_lidar_frame_places_points_by_direction_and_keeps_nearest():
    image = mm.lidar_frame(np.array([[2.0, 0.0, 0.0], [5.0, 0.0, 0.0], [0.0, 3.0, 0.0]]))[0]
    cols = mm.LIDAR_SHAPE[1]
    assert image[:, cols // 2].min() == pytest.approx(0.2)  # straight ahead: nearest of 2 m / 5 m
    assert image[:, cols // 4].min() == pytest.approx(0.3)  # left is +y, a quarter turn earlier
    assert (image < 1.0).sum() == 2


def test_proprio_has_declared_size_and_upright_gravity():
    vector = mm.proprio_vector(_row(), DOFS)
    assert vector.shape == (mm.PROPRIO_DIM,)
    np.testing.assert_allclose(vector[:3], [0, 0, -1], atol=1e-6)


def test_base_velocity_is_in_body_frame():
    row = _row(yaw=math.pi / 2, base_linvel_y=1.0)
    np.testing.assert_allclose(mm.base_velocity(row), [1, 0, 0], atol=1e-6)


def test_goal_and_reward_with_and_without_goal():
    np.testing.assert_allclose(mm.goal_vector(_row(yaw=math.pi / 2), [0.0, 5.0, 0.0]), [1, 0, 0.5], atol=1e-6)
    assert not mm.goal_vector(_row(), None).any()
    assert mm.progress_reward(_row(0.0), _row(0.1), [5.0, 0.0]) == pytest.approx(1.0)
    assert mm.progress_reward(_row(0.0), _row(0.1), [-5.0, 0.0]) == pytest.approx(-1.0)
    assert mm.progress_reward(_row(0.0), _row(0.1), None) == pytest.approx(1.0)


def _write_session(path, frames: int, outcome: str) -> None:
    for sub in ("rgb", "depth", "lidar"):
        (path / sub).mkdir(parents=True)
    rows = []
    for tick in range(frames * 5):
        files = {"rgb_file": "", "depth_file": "", "lidar_file": ""}
        if tick % 5 == 0:
            files = {"rgb_file": f"{tick}.png", "depth_file": f"{tick}.npy", "lidar_file": f"{tick}.npz"}
            cv2.imwrite(str(path / "rgb" / files["rgb_file"]), np.full((48, 64, 3), (0, 0, 255), np.uint8))  # BGR red
            np.save(path / "depth" / files["depth_file"], np.full((48, 64, 1), 5.0, np.float32))
            np.savez(path / "lidar" / files["lidar_file"], points=np.array([[2.0, 0.0, 0.0]]))
        rows.append(_row(x=tick * 0.02, **files))
    with open(path / "telemetry.csv", "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (path / "session_metadata.json").write_text(json.dumps({"dof_names": DOFS}))
    (path / "episode.json").write_text(json.dumps({"outcome": outcome, "goal_position": [9.0, 0.0, 0.0]}))


@pytest.mark.parametrize("outcome,last_continue", [("fall", 0.0), ("goal", 1.0)])
def test_load_session_round_trip(tmp_path, outcome, last_continue):
    _write_session(tmp_path / "s", frames=4, outcome=outcome)
    assert mm.find_sessions(tmp_path) == [tmp_path / "s"]
    data = mm.load_session(tmp_path / "s")
    assert data["rgb"].shape == (4, 3, 64, 64) and data["proprio"].shape == (4, mm.PROPRIO_STACK, mm.PROPRIO_DIM)
    assert data["rgb"][0, 0].min() == 255 and data["rgb"][0, 2].max() == 0  # stays RGB, not BGR
    np.testing.assert_allclose(data["depth"], 0.5)
    np.testing.assert_allclose(data["reward"], [0, 1, 1, 1], atol=1e-5)
    assert data["continue"][-1] == last_continue
    cached = mm.load_session(tmp_path / "s")
    assert all(np.array_equal(data[k], cached[k]) for k in data)


@pytest.mark.parametrize("kind", [MultimodalWorldModel, JepaWorldModel])
def test_loss_is_finite_and_reaches_every_parameter_in_use(kind):
    torch.manual_seed(0)
    model = kind()
    loss, logs = model.loss(_batch(4, 2))
    loss.backward()
    assert torch.isfinite(loss) and {"motion", "imagined_motion", "continue"} <= set(logs)
    assert not [n for n, p in model.named_parameters() if p.grad is None]


@pytest.mark.parametrize("kind", [MultimodalWorldModel, JepaWorldModel])
def test_model_overfits_a_tiny_batch(kind):
    torch.manual_seed(0)
    model, batch = kind(), _batch(4, 2)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    losses = []
    for _ in range(25):
        loss, _ = model.loss(batch)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    assert losses[-1] < 0.6 * losses[0]


@pytest.mark.parametrize("kind", [MultimodalWorldModel, JepaWorldModel])
def test_imagination_depends_on_actions(kind):
    torch.manual_seed(0)
    model = kind().eval()
    state = model.initial_state(1, "cpu")
    a = model.imagine(state, torch.zeros(5, 1, 3))
    b = model.imagine(state, torch.ones(5, 1, 3))
    assert a.shape == (5, 1, model.features(state).shape[-1]) and not torch.allclose(a, b)


def _planner_that_moves_as_commanded(kind=MultimodalWorldModel):
    torch.manual_seed(0)
    model = kind()  # the motion residual starts at zero
    model.continue_prob = lambda features: torch.ones(features.shape[:-1])
    return LatentPlanner(model), {k: v[0, 0].numpy() for k, v in _batch(1, 1).items() if k in mm.INPUT_KEYS}


@pytest.mark.parametrize("bearing,sign", [(0.0, 0), (1.2, 1), (-1.2, -1), (2.9, 1), (-2.9, -1)])
def test_planner_steers_to_the_goal_and_respects_limits(bearing, sign):
    planner, observation = _planner_that_moves_as_commanded()
    observation["goal"] = np.array([math.cos(bearing), math.sin(bearing), 0.4])
    vx, vy, wz = planner.act(observation).tolist()
    assert 0.0 <= vx <= 1.0 and abs(vy) <= 0.3 + 1e-6 and abs(wz) <= 0.8 + 1e-6
    if sign:
        assert wz * sign > 0.4  # turns toward it, also when it is behind
    else:
        assert vx > 0.75 and abs(wz) < 0.4


def test_planner_avoids_commands_the_model_says_are_blocked():
    """Same goal straight ahead, but the model has learned that walking forward goes nowhere."""
    planner, observation = _planner_that_moves_as_commanded()
    observation["goal"] = np.array([1.0, 0.0, 0.4])
    planner.model.motion = lambda features, actions: actions * torch.tensor([0.0, 1.0, 1.0])
    free = torch.tensor([[1.0, 0.0, 0.0]]).repeat(15, 1, 1)
    features = torch.zeros(15, 1, 1)
    goal = torch.tensor([4.0, 0.0])
    blocked = planner._value(planner.model.motion(features, free), features, goal)
    assert float(planner._value(free, features, goal) - blocked) > 0.9


@pytest.mark.parametrize("kind", [MultimodalWorldModel, JepaWorldModel])
def test_checkpoint_round_trip(tmp_path, kind):
    model = kind()
    model.save(tmp_path / "m.pt", step=7, scenes=["terrain_course"])
    loaded, extra = load_world_model(tmp_path / "m.pt")
    assert type(loaded) is kind
    assert extra == {"step": 7, "scenes": ["terrain_course"]}
    assert all(torch.equal(a, b) for a, b in zip(model.state_dict().values(), loaded.state_dict().values()))


def test_motion_matches_the_command_convention_and_integrates_back_to_the_path():
    rng = np.random.default_rng(0)
    xy, yaw = np.cumsum(rng.normal(size=(8, 2)) * 0.1, axis=0), np.cumsum(rng.uniform(-2, 2, 8))
    motion = mm.motion_between_frames(xy, (yaw + np.pi) % (2 * np.pi) - np.pi)
    positions, heading = integrate_motion(torch.tensor(motion[1:, None], dtype=torch.float64))
    rotation = np.array([[math.cos(yaw[0]), -math.sin(yaw[0])], [math.sin(yaw[0]), math.cos(yaw[0])]])
    np.testing.assert_allclose(xy[0] + positions[:, 0].numpy() @ rotation.T, xy[1:], atol=1e-5)
    np.testing.assert_allclose(heading[:, 0].numpy(), yaw[1:] - yaw[0], atol=1e-5)
    # walking along +y while facing +y is forward motion; drifting to -x is then "left"
    facing_y = mm.motion_between_frames(np.array([[0, 0], [-0.02, 0.1]]), np.full(2, math.pi / 2))
    np.testing.assert_allclose(facing_y[1], [1.0, 0.2, 0.0], atol=1e-6)


def test_jepa_drives_the_same_planner():
    planner, observation = _planner_that_moves_as_commanded(JepaWorldModel)
    observation["goal"] = np.array([math.cos(1.2), math.sin(1.2), 0.4])
    assert planner.act(observation)[2] > 0.4
    assert planner.predicted_path.shape == (15, 2)


def test_sigreg_prefers_a_gaussian_to_collapse():
    torch.manual_seed(0)
    gaussian = torch.randn(1024, EMBED_DIM)
    scores = {
        "gaussian": sigreg(gaussian), "collapsed": sigreg(gaussian * 0.01), "too wide": sigreg(gaussian * 3),
        "one direction": sigreg(gaussian[:, :1].expand(-1, EMBED_DIM)),
    }
    assert all(scores["gaussian"] < 0.2 * v for k, v in scores.items() if k != "gaussian"), scores
