"""World-model approach: a learned dynamics model + a planner that searches
inside it.

Deliberately a *different* decision-making mechanism from
``agents.scripted_expert.ScriptedExpertAgent`` -- that one is a hand-written
control law (``yaw_rate = yaw_gain * bearing``, etc). This module instead

1. learns ``f(relative_state, action) -> next_relative_state`` from rollouts
   collected in a lightweight proxy kinematic environment (pure Python/NumPy,
   no Isaac Sim -- :class:`UnicycleProxyEnv`), and
2. at every real decision tick, plans by sampling candidate action sequences,
   rolling each forward through the *learned* model (never the true proxy
   kinematics -- the planner only ever sees its own possibly-imperfect model
   of the world), and scoring them against
   ``navbench.sim.scoring.BENCHMARK_SUCCESS_CRITERIA``'s success band.

The model and the planner are kept as separate classes/functions on purpose
(:class:`DynamicsModel` / :func:`plan_action`) so neither can be mistaken for
a monolithic end-to-end policy -- that's the defining property of the
"world model" approach class in ``BENCHMARK_SPEC.md`` (predictive dynamics +
planning) as opposed to the RL or VLA approach classes.

Relative-state representation (used by both the proxy env and the model):
``(distance_m, sin(bearing_rad), cos(bearing_rad))`` -- sin/cos avoids the
angle-wrap discontinuity a raw bearing value would otherwise hand the
regressor at +-pi.

**Round 3 migration (partial observability).** ``act()`` used to read the
target's ground-truth pose directly; it now reads only
``sim.perception.SensorPerception``, same contract change every approach in
this repo went through (see PLAN_BENCHMARK.md's "Sensor-grounded
perception" section). Three things changed to match:
``UnicycleProxyEnv`` now exposes a FOV-respecting ``target_visible()``
(matching the real camera's ``HALF_FOV_RAD``, see that constant) so proxy
training/eval sees the same visible/not-visible distinction the real
harness does; ``CEMPlanner`` gained ``plan_search()``, a scan fallback for
when there is no target state to plan toward; and ``_trajectory_cost`` now
penalizes predicted steps that would drift the target out of FOV. See
PLAN_BENCHMARK_WM.md's "round 3" section for what was and wasn't attempted.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

import numpy as np

from navbench.domain.action import ActionLimits, HighLevelAction
from navbench.domain.types import Pose, wrap_angle
from navbench.sim.perception import SensorPerception

DEFAULT_LIMITS = ActionLimits()
DECISION_DT_S = 1.0 / 5.0  # matches sim.inspection_env.DECISION_HZ
DEFAULT_WEIGHTS_PATH = Path(__file__).with_name("world_model_dynamics.pt")

# Keep in sync with sim.scoring.BENCHMARK_SUCCESS_CRITERIA (duplicated as
# plain floats here so this module has no Isaac-free-but-still-navbench.sim
# import cycle risk and so the planner's cost function is self-contained).
SUCCESS_MIN_DISTANCE_M = 0.3
SUCCESS_MAX_DISTANCE_M = 1.0
SUCCESS_MAX_ANGLE_ERROR_RAD = math.radians(45.0)
_SUCCESS_TARGET_DISTANCE_M = 0.5 * (SUCCESS_MIN_DISTANCE_M + SUCCESS_MAX_DISTANCE_M)

# Real camera half-FOV, matching `isaac_unitree_starter/robots/go2/
# sensor_manager.py`'s CAMERA_HORIZONTAL_APERTURE=20.955 /
# CAMERA_FOCAL_LENGTH=12.0. Recomputed from those same two numbers here
# rather than imported from that module directly -- `sensor_manager.py`
# calls `enable_extension(...)` at its own import time, which needs a
# running SimulationApp, and this module must stay importable without one
# (same "defer the Isaac-only import" reasoning `sim/perception.py`'s module
# docstring documents). A change to the real camera config is now a visible
# diff here too rather than a silent drift between the two constants.
_CAMERA_HORIZONTAL_APERTURE_MM = 20.955
_CAMERA_FOCAL_LENGTH_MM = 12.0
HALF_FOV_RAD = math.atan(_CAMERA_HORIZONTAL_APERTURE_MM / (2.0 * _CAMERA_FOCAL_LENGTH_MM))
"""~0.718 rad (~41.1 deg) -- a target is only "visible" when
``abs(bearing) <= HALF_FOV_RAD``, matching `sim.perception.CameraTargetDetector`
(bearing computed from the same pinhole-camera geometry, see that module)."""


# --------------------------------------------------------------------------
# 1. Proxy kinematic environment (pure Python -- no Isaac Sim)
# --------------------------------------------------------------------------


@dataclass
class UnicycleProxyEnv:
    """Minimal holonomic-base kinematic proxy of the real harness.

    Not a physics simulator -- a first-order-lagged integration of a
    base-frame velocity command ``(vx, vy, yaw_rate)`` over one decision tick
    (``DECISION_DT_S``). This is intentionally much cheaper than driving a
    real Isaac Sim episode, which is why training data is collected here and
    not in the real harness (see module docstring / PLAN_BENCHMARK_WM.md).

    **Tracking-lag model** (added after live verification showed the real
    frozen Go2 policy does not realize a commanded velocity instantly): the
    *actual* velocity applied to the integrator chases the *commanded*
    velocity via a first-order lag, ``actual += (commanded - actual) * (dt /
    tau)``, with a separate (larger) time constant for yaw rate than for
    linear velocity -- this session's own scripted-expert tuning observed
    the real Go2's yaw-rate tracking lags more than its linear-velocity
    tracking. Lag state (``actual_vx``/``actual_vy``/``actual_yaw_rate``)
    persists across ``step()`` calls within one episode and is cleared by
    ``reset()``, matching how the real locomotion controller carries momentum
    from one decision tick into the next.

    Target is static for the lifetime of one proxy episode, placed at a
    random polar offset from the robot's start pose at ``reset()``.
    """

    rng: random.Random
    max_distance_m: float = 8.0
    linear_tau_s: float = 0.15
    yaw_tau_s: float = 0.35

    def __post_init__(self) -> None:
        self.robot_x = 0.0
        self.robot_y = 0.0
        self.robot_yaw = 0.0
        self.target_x = 0.0
        self.target_y = 0.0
        self.actual_vx = 0.0
        self.actual_vy = 0.0
        self.actual_yaw_rate = 0.0

    def reset(self) -> tuple[float, float]:
        """Place the robot at the origin and the target at a random offset.

        Also clears the lag filter's internal "actual velocity" state (a
        fresh episode's robot starts at rest, not carrying over whatever
        velocity the previous episode ended at).

        Returns the initial ``(distance_m, bearing_rad)`` relative state.
        """
        self.robot_x = 0.0
        self.robot_y = 0.0
        self.robot_yaw = self.rng.uniform(-math.pi, math.pi)
        distance = self.rng.uniform(0.3, self.max_distance_m)
        bearing_world = self.rng.uniform(-math.pi, math.pi)
        self.target_x = distance * math.cos(bearing_world)
        self.target_y = distance * math.sin(bearing_world)
        self.actual_vx = 0.0
        self.actual_vy = 0.0
        self.actual_yaw_rate = 0.0
        return self.relative_state()

    def relative_state(self) -> tuple[float, float]:
        """Return ``(distance_m, bearing_rad)`` of the target in the robot frame."""
        dx = self.target_x - self.robot_x
        dy = self.target_y - self.robot_y
        distance = math.hypot(dx, dy)
        bearing = wrap_angle(math.atan2(dy, dx) - self.robot_yaw)
        return distance, bearing

    def target_visible(self) -> bool:
        """Whether the target's true current bearing falls inside the real
        camera's horizontal FOV (``HALF_FOV_RAD``).

        This proxy previously handed its caller the true ``(distance,
        bearing)`` unconditionally -- privileged, ground-truth geometry no
        real camera ever provides. The real harness only reveals bearing/
        distance when `sim.perception.CameraTargetDetector` actually sees
        the target in its rendered frame (respecting FOV and occlusion);
        this method is the training-side equivalent of that FOV gate (no
        occlusion model here -- the proxy has no obstacles to occlude
        anything, see PLAN_BENCHMARK_WM.md's disclosed limitations)."""
        _, bearing = self.relative_state()
        return abs(bearing) <= HALF_FOV_RAD

    def perception(self, self_pose: Pose) -> SensorPerception:
        """Build the `SensorPerception` a real `CameraTargetDetector` would
        report for this proxy's *current* true state -- distance/bearing
        populated only when :meth:`target_visible` is True, zeroed
        otherwise (never fabricated), matching the real contract exactly.
        Used by :func:`evaluate_closed_loop` so the pure-Python closed-loop
        check exercises the same partial-observability contract the live
        Isaac Sim harness does, not privileged geometry."""
        distance, bearing = self.relative_state()
        visible = self.target_visible()
        return SensorPerception(
            self_pose=self_pose,
            target_visible=visible,
            target_bearing_rad=bearing if visible else 0.0,
            target_distance_m=distance if visible else 0.0,
            nearest_obstacle_m=math.inf,  # no obstacles in this proxy
        )

    def step(self, vx: float, vy: float, yaw_rate: float) -> tuple[float, float]:
        """Integrate one decision tick, return the new relative state.

        ``(vx, vy, yaw_rate)`` is the *commanded* velocity; the actual
        velocity integrated into the pose chases it with a first-order lag
        (see class docstring) rather than being realized instantly.
        """
        linear_alpha = min(1.0, DECISION_DT_S / self.linear_tau_s)
        yaw_alpha = min(1.0, DECISION_DT_S / self.yaw_tau_s)
        self.actual_vx += (vx - self.actual_vx) * linear_alpha
        self.actual_vy += (vy - self.actual_vy) * linear_alpha
        self.actual_yaw_rate += (yaw_rate - self.actual_yaw_rate) * yaw_alpha

        cos_yaw, sin_yaw = math.cos(self.robot_yaw), math.sin(self.robot_yaw)
        world_vx = self.actual_vx * cos_yaw - self.actual_vy * sin_yaw
        world_vy = self.actual_vx * sin_yaw + self.actual_vy * cos_yaw
        self.robot_x += world_vx * DECISION_DT_S
        self.robot_y += world_vy * DECISION_DT_S
        self.robot_yaw = wrap_angle(self.robot_yaw + self.actual_yaw_rate * DECISION_DT_S)
        return self.relative_state()


def _heuristic_action(
    distance: float, bearing: float, rng: random.Random, limits: ActionLimits
) -> tuple[float, float, float]:
    """A crude goal-seeking action (same shape of law as the scripted expert)
    used for *half* of training rollouts so the dataset isn't exclusively
    uniform-random noise -- it needs to cover the near-converged, small
    bearing-error regime the planner will actually operate in at deployment,
    which pure random exploration visits rarely by chance."""
    vx = np.clip(0.5 * distance, limits.vx_min, limits.vx_max)
    yaw_rate = np.clip(1.0 * bearing, limits.yaw_rate_min, limits.yaw_rate_max)
    vx += rng.gauss(0.0, 0.15)
    yaw_rate += rng.gauss(0.0, 0.2)
    vy = rng.gauss(0.0, 0.1)
    return (
        float(np.clip(vx, limits.vx_min, limits.vx_max)),
        float(np.clip(vy, limits.vy_min, limits.vy_max)),
        float(np.clip(yaw_rate, limits.yaw_rate_min, limits.yaw_rate_max)),
    )


def _random_action(rng: random.Random, limits: ActionLimits) -> tuple[float, float, float]:
    return (
        rng.uniform(limits.vx_min, limits.vx_max),
        rng.uniform(limits.vy_min, limits.vy_max),
        rng.uniform(limits.yaw_rate_min, limits.yaw_rate_max),
    )


def collect_dynamics_dataset(
    num_episodes: int = 2000,
    episode_length: int = 20,
    seed: int = 0,
    limits: ActionLimits = DEFAULT_LIMITS,
) -> tuple[np.ndarray, np.ndarray]:
    """Roll out :class:`UnicycleProxyEnv` with mixed random/heuristic actions.

    Returns ``(inputs, targets)`` float32 arrays:

    * ``inputs``: ``[distance, sin(bearing), cos(bearing), vx, vy, yaw_rate]``
    * ``targets``: ``[next_distance, sin(next_bearing), cos(next_bearing)]``

    Half the episodes use the goal-seeking heuristic (+ noise) to bias
    coverage toward the small-bearing-error regime a converging planner will
    actually spend most of its time in; the other half is uniform-random
    exploration for broader state/action coverage. "Random or lightly
    structured exploration rollouts are fine" per the approved plan -- no
    attempt is made to collect this from the real Isaac Sim harness, which
    would be far too slow for the thousands of transitions a dynamics model
    needs.
    """
    rng = random.Random(seed)
    inputs: list[list[float]] = []
    targets: list[list[float]] = []
    for ep in range(num_episodes):
        env = UnicycleProxyEnv(rng=rng)
        distance, bearing = env.reset()
        use_heuristic = ep % 2 == 0
        for _ in range(episode_length):
            if use_heuristic:
                vx, vy, yaw_rate = _heuristic_action(distance, bearing, rng, limits)
            else:
                vx, vy, yaw_rate = _random_action(rng, limits)
            inputs.append([distance, math.sin(bearing), math.cos(bearing), vx, vy, yaw_rate])
            distance, bearing = env.step(vx, vy, yaw_rate)
            targets.append([distance, math.sin(bearing), math.cos(bearing)])
    return (
        np.asarray(inputs, dtype=np.float32),
        np.asarray(targets, dtype=np.float32),
    )


# --------------------------------------------------------------------------
# 2. The learned dynamics model
# --------------------------------------------------------------------------


def _build_mlp(input_dim: int, output_dim: int, hidden: int = 64):
    """Build the dynamics-model MLP. Imports torch lazily so this module can
    still be imported (e.g. for ``UnicycleProxyEnv`` unit tests) in an
    environment without torch installed."""
    import torch.nn as nn

    return nn.Sequential(
        nn.Linear(input_dim, hidden),
        nn.ReLU(),
        nn.Linear(hidden, hidden),
        nn.ReLU(),
        nn.Linear(hidden, output_dim),
    )


@dataclass
class DynamicsModel:
    """Learned ``f(relative_state, action) -> next_relative_state``.

    Wraps a small torch MLP plus the input/output normalization stats it was
    trained with (normalization is fit once on the training dataset and
    frozen into the checkpoint, so inference-time scaling always matches
    training-time scaling).
    """

    net: object  # torch.nn.Module, typed loosely to keep torch import lazy
    input_mean: np.ndarray
    input_std: np.ndarray
    target_mean: np.ndarray
    target_std: np.ndarray

    def predict(self, distance: float, bearing: float, action: tuple[float, float, float]):
        """Return the model's predicted ``(distance, bearing)`` after one tick."""
        import torch

        vx, vy, yaw_rate = action
        raw = np.array(
            [distance, math.sin(bearing), math.cos(bearing), vx, vy, yaw_rate],
            dtype=np.float32,
        )
        normed = (raw - self.input_mean) / self.input_std
        with torch.no_grad():
            out = self.net(torch.from_numpy(normed).unsqueeze(0)).squeeze(0).numpy()
        out = out * self.target_std + self.target_mean
        next_distance = max(0.0, float(out[0]))
        next_bearing = math.atan2(float(out[1]), float(out[2]))  # atan2(sin, cos)
        return next_distance, next_bearing

    def predict_batch(self, states: np.ndarray, actions: np.ndarray) -> np.ndarray:
        """Vectorized predict for the planner's many candidate sequences.

        Args:
            states: ``(N, 2)`` array of ``(distance, bearing)``.
            actions: ``(N, 3)`` array of ``(vx, vy, yaw_rate)``.

        Returns:
            ``(N, 2)`` array of predicted ``(next_distance, next_bearing)``.
        """
        import torch

        distance = states[:, 0]
        bearing = states[:, 1]
        raw = np.stack(
            [
                distance,
                np.sin(bearing),
                np.cos(bearing),
                actions[:, 0],
                actions[:, 1],
                actions[:, 2],
            ],
            axis=1,
        ).astype(np.float32)
        normed = (raw - self.input_mean) / self.input_std
        with torch.no_grad():
            out = self.net(torch.from_numpy(normed)).numpy()
        out = out * self.target_std + self.target_mean
        next_distance = np.clip(out[:, 0], 0.0, None)
        next_bearing = np.arctan2(out[:, 1], out[:, 2])
        return np.stack([next_distance, next_bearing], axis=1)

    def save(self, path: Path) -> None:
        import torch

        torch.save(
            {
                "state_dict": self.net.state_dict(),
                "input_mean": self.input_mean,
                "input_std": self.input_std,
                "target_mean": self.target_mean,
                "target_std": self.target_std,
            },
            path,
        )

    @staticmethod
    def load(path: Path) -> "DynamicsModel":
        import torch

        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        net = _build_mlp(6, 3)
        net.load_state_dict(checkpoint["state_dict"])
        net.eval()
        return DynamicsModel(
            net=net,
            input_mean=checkpoint["input_mean"],
            input_std=checkpoint["input_std"],
            target_mean=checkpoint["target_mean"],
            target_std=checkpoint["target_std"],
        )


def train_dynamics_model(
    num_episodes: int = 2000,
    episode_length: int = 20,
    epochs: int = 60,
    batch_size: int = 256,
    learning_rate: float = 1e-3,
    seed: int = 0,
    val_fraction: float = 0.1,
) -> tuple[DynamicsModel, list[float], list[float]]:
    """Collect proxy-env rollouts and train the dynamics-model MLP on CPU.

    Runs on CPU deliberately -- this is a tiny net on a few thousand
    transitions (sub-minute on CPU) and the GPU may be shared with sibling
    agents doing live Isaac Sim verification concurrently.

    Holds out ``val_fraction`` of the collected transitions as a validation
    split (normalization stats are fit on the *training* subset only, to
    avoid leaking validation-set statistics into the inputs the model
    trains against).

    Returns the trained :class:`DynamicsModel` and the per-epoch
    ``(train_losses, val_losses)`` curves (for the write-up / TensorBoard
    logging / sanity-checking convergence and overfitting).
    """
    import torch
    import torch.nn as nn

    torch.manual_seed(seed)
    inputs, targets = collect_dynamics_dataset(
        num_episodes=num_episodes, episode_length=episode_length, seed=seed
    )

    split_rng = np.random.default_rng(seed)
    num_total = inputs.shape[0]
    perm = split_rng.permutation(num_total)
    num_val = max(1, int(round(num_total * val_fraction)))
    val_idx, train_idx = perm[:num_val], perm[num_val:]

    train_inputs, train_targets = inputs[train_idx], targets[train_idx]
    val_inputs, val_targets = inputs[val_idx], targets[val_idx]

    input_mean = train_inputs.mean(axis=0)
    input_std = train_inputs.std(axis=0) + 1e-6
    target_mean = train_targets.mean(axis=0)
    target_std = train_targets.std(axis=0) + 1e-6

    x = torch.from_numpy((train_inputs - input_mean) / input_std)
    y = torch.from_numpy((train_targets - target_mean) / target_std)
    x_val = torch.from_numpy((val_inputs - input_mean) / input_std)
    y_val = torch.from_numpy((val_targets - target_mean) / target_std)

    net = _build_mlp(6, 3)
    optimizer = torch.optim.Adam(net.parameters(), lr=learning_rate)
    loss_fn = nn.MSELoss()

    num_samples = x.shape[0]
    train_losses: list[float] = []
    val_losses: list[float] = []
    generator = torch.Generator().manual_seed(seed)
    for epoch in range(epochs):
        perm_t = torch.randperm(num_samples, generator=generator)
        epoch_loss = 0.0
        num_batches = 0
        for start in range(0, num_samples, batch_size):
            idx = perm_t[start : start + batch_size]
            optimizer.zero_grad()
            pred = net(x[idx])
            loss = loss_fn(pred, y[idx])
            loss.backward()
            optimizer.step()
            epoch_loss += float(loss.item())
            num_batches += 1
        train_losses.append(epoch_loss / max(1, num_batches))

        net.eval()
        with torch.no_grad():
            val_loss = float(loss_fn(net(x_val), y_val).item())
        val_losses.append(val_loss)
        net.train()

    net.eval()
    model = DynamicsModel(
        net=net,
        input_mean=input_mean,
        input_std=input_std,
        target_mean=target_mean,
        target_std=target_std,
    )
    return model, train_losses, val_losses


def evaluate_dynamics_model(
    model: DynamicsModel, num_episodes: int = 500, episode_length: int = 20, seed: int = 12345
) -> tuple[float, float]:
    """Return ``(distance_rmse_m, bearing_rmse_deg)`` of ``model`` against a
    *fresh* batch of proxy-env transitions (not the training set -- a
    different ``seed`` from ``train_dynamics_model``'s default).

    This is the check that actually caught the sin/cos-argument-order bug
    documented in PLAN_BENCHMARK_WM.md: training loss alone did not expose
    it, but comparing predicted vs. true ``(distance, bearing)`` in real
    units did.
    """
    inputs, targets = collect_dynamics_dataset(
        num_episodes=num_episodes, episode_length=episode_length, seed=seed
    )
    states = np.stack([inputs[:, 0], np.arctan2(inputs[:, 1], inputs[:, 2])], axis=1)
    actions = inputs[:, 3:6]
    preds = model.predict_batch(states, actions)

    true_distance = targets[:, 0]
    true_bearing = np.arctan2(targets[:, 1], targets[:, 2])
    distance_err = preds[:, 0] - true_distance
    bearing_err = np.array(
        [wrap_angle(p - t) for p, t in zip(preds[:, 1], true_bearing)]
    )
    distance_rmse = float(np.sqrt(np.mean(distance_err**2)))
    bearing_rmse_deg = float(np.degrees(np.sqrt(np.mean(bearing_err**2))))
    return distance_rmse, bearing_rmse_deg


# --------------------------------------------------------------------------
# 3. The planner: random-shooting refined by CEM, searching inside the model
# --------------------------------------------------------------------------


FOV_LOSS_PENALTY = 5.0
"""Added to a predicted step's cost whenever that step's predicted bearing
falls outside ``HALF_FOV_RAD``. The planner only ever gets to call
`plan()` from a state it currently has (the target is visible *now*, by
construction -- see `WorldModelAgent.act`), but a candidate action sequence
can still predict the target drifting out of frame partway through the
horizon. The real contract would then lose its live distance/bearing
estimate (`SensorPerception.target_visible` goes False), so a plan that
does this is working against the next tick's own sensing -- this penalty
biases CEM toward sequences that keep the target in view while closing
distance, rather than literally modeling "then I'd have zero information"
(a disclosed simplification: it does not re-plan a search sub-trajectory
inside the horizon, it just discourages losing the target in the first
place)."""


def _trajectory_cost(distances: np.ndarray, bearings: np.ndarray) -> np.ndarray:
    """Per-candidate scalar cost of a predicted ``(horizon,)`` trajectory.

    Lower is better. Penalizes distance-from-the-success-band-centre and
    heading error at every step along the horizon, weighted so the *final*
    step matters most (that's the state the episode actually gets scored
    from if the agent stops there), with lighter weight on earlier steps so
    the planner still prefers trajectories that approach the band
    monotonically over ones that overshoot and come back. Also penalizes any
    step whose predicted bearing would fall outside the real camera's FOV
    (see ``FOV_LOSS_PENALTY``) -- a plan is only as good as the live
    information it keeps available to the *next* real decision tick, and a
    trajectory that drives the target out of frame is a trajectory the real
    sensor-grounded contract cannot actually follow all the way through.
    """
    horizon = distances.shape[1]
    step_weights = np.linspace(0.3, 1.0, horizon)
    distance_error = np.abs(distances - _SUCCESS_TARGET_DISTANCE_M)
    # Flatten the cost to ~0 once inside the actual success band instead of
    # only at the band's exact midpoint -- otherwise the planner would keep
    # pushing distance to 0.65 m even when 0.3-1.0 m already scores.
    in_band = (distances >= SUCCESS_MIN_DISTANCE_M) & (distances <= SUCCESS_MAX_DISTANCE_M)
    distance_cost = np.where(in_band, 0.0, distance_error)
    bearing_cost = bearings**2
    out_of_fov = np.abs(bearings) > HALF_FOV_RAD
    fov_cost = np.where(out_of_fov, FOV_LOSS_PENALTY, 0.0)
    per_step = distance_cost + 0.3 * bearing_cost + fov_cost
    return (per_step * step_weights).sum(axis=1)


@dataclass
class CEMPlanner:
    """Cross-entropy-method planner over the learned :class:`DynamicsModel`.

    Samples ``num_samples`` candidate action sequences of length
    ``horizon`` from a Gaussian per-timestep action distribution, scores
    each by rolling it forward through the *learned* model and evaluating
    :func:`_trajectory_cost`, keeps the elite fraction, refits the sampling
    distribution to them, and repeats for ``iterations`` rounds -- then
    returns only the first action of the best final-round sequence (standard
    receding-horizon / MPC-style execution: replan from scratch every real
    decision tick with the fresh observation).

    **Warm-starting**: the initial sampling mean for ``plan()`` is not
    re-centred at zero every call. Instead, after planning, the final elite
    mean sequence is shifted one step forward (drop the action already
    executed, append one zero-mean step at the end) and kept as
    ``_warm_start_mean`` for the *next* ``plan()`` call -- standard MPC
    practice, and the fix for a live-observed failure mode: re-centring at
    zero every tick meant the planner had to re-discover roughly the same
    "walk toward target" sequence from scratch each decision, which is part
    of why the previous version sometimes detected the target but drifted
    back out of the success band before holding the required consecutive
    ticks. The sampling *std*, in contrast, is still reset to the full
    action-range spread at the start of every ``plan()`` call -- only the
    mean is warm-started, so CEM still explores broadly around the
    carried-forward guess rather than collapsing prematurely.
    """

    model: DynamicsModel
    limits: ActionLimits = DEFAULT_LIMITS
    horizon: int = 5
    num_samples: int = 256
    iterations: int = 3
    elite_frac: float = 0.1
    search_yaw_rate: float = 0.5
    """rad/s the search fallback converges toward (see :meth:`plan_search`)
    -- matches the spirit of `ScriptedExpertAgent.search_yaw_rate`'s
    turn-in-place scan rate, same fallback family, different mechanism."""
    rng: np.random.Generator = field(default_factory=lambda: np.random.default_rng(0))
    _warm_start_mean: np.ndarray | None = field(default=None, init=False, repr=False)
    _search_direction: float | None = field(default=None, init=False, repr=False)

    def reset(self) -> None:
        """Clear the warm-started sampling mean and the search direction
        (call at episode boundaries so one episode's final approach
        sequence / scan direction doesn't bias the next episode's very
        first plan, which starts from an unrelated pose)."""
        self._warm_start_mean = None
        self._search_direction = None

    def plan(self, distance: float, bearing: float) -> tuple[float, float, float]:
        """Return the best first-tick action ``(vx, vy, yaw_rate)``."""
        action_dim = 3
        low = np.array([self.limits.vx_min, self.limits.vy_min, self.limits.yaw_rate_min])
        high = np.array([self.limits.vx_max, self.limits.vy_max, self.limits.yaw_rate_max])
        if self._warm_start_mean is not None and self._warm_start_mean.shape == (
            self.horizon,
            action_dim,
        ):
            mean = self._warm_start_mean
        else:
            mean = np.zeros((self.horizon, action_dim))
        std = (high - low) / 2.0 * np.ones((self.horizon, action_dim))
        num_elite = max(1, int(round(self.num_samples * self.elite_frac)))

        best_first_action = (0.0, 0.0, 0.0)
        for _ in range(self.iterations):
            samples = self.rng.normal(
                loc=mean, scale=std, size=(self.num_samples, self.horizon, action_dim)
            )
            samples = np.clip(samples, low, high)

            states = np.tile(np.array([distance, bearing], dtype=np.float64), (self.num_samples, 1))
            trajectory_distances = np.zeros((self.num_samples, self.horizon))
            trajectory_bearings = np.zeros((self.num_samples, self.horizon))
            for t in range(self.horizon):
                next_states = self.model.predict_batch(states, samples[:, t, :])
                states = next_states
                trajectory_distances[:, t] = next_states[:, 0]
                trajectory_bearings[:, t] = next_states[:, 1]

            costs = _trajectory_cost(trajectory_distances, trajectory_bearings)
            elite_idx = np.argsort(costs)[:num_elite]
            elites = samples[elite_idx]
            mean = elites.mean(axis=0)
            std = elites.std(axis=0) + 1e-3
            best_first_action = tuple(float(v) for v in elites[0, 0, :])

        # Shift the final elite mean one step forward for next tick's warm
        # start: drop the action we're about to execute, append a fresh
        # zero-mean step at the horizon's far end.
        shifted = np.concatenate([mean[1:], np.zeros((1, action_dim))], axis=0)
        self._warm_start_mean = shifted

        return best_first_action  # type: ignore[return-value]

    def plan_search(self) -> tuple[float, float, float]:
        """Fallback plan for when the target isn't currently visible.

        `plan()`'s cost function needs a real ``(distance, bearing)`` state
        to roll the learned model forward from -- and when
        ``SensorPerception.target_visible`` is False there isn't one (the
        real contract reports 0.0 for both, which must never be treated as
        "target already reached at distance 0"). Rather than silently
        running `plan()` against that fabricated zero state (or just
        hard-coding a turn-in-place command the way
        `ScriptedExpertAgent.search_yaw_rate` does), this still uses CEM's
        own sample / score / refit loop -- just against a pure-exploration
        objective (reward sequences that turn consistently in one direction,
        i.e. a scan) instead of the normal distance/bearing cost, since
        there is no target state to optimize distance-to. The chosen
        direction is held in ``_search_direction`` across ticks (and cleared
        by :meth:`reset`) so a multi-tick search sweeps one way instead of
        flip-flopping every decision. This is still a disclosed
        simplification, not real frontier exploration or active SLAM --
        same honest scope as the scripted baseline's crude fallback, see
        PLAN_BENCHMARK_WM.md.
        """
        if self._search_direction is None:
            self._search_direction = 1.0 if self.rng.integers(0, 2) == 0 else -1.0
        direction = self._search_direction

        mean = np.full(self.horizon, direction * self.search_yaw_rate)
        std = np.full(
            self.horizon, (self.limits.yaw_rate_max - self.limits.yaw_rate_min) / 4.0
        )
        num_elite = max(1, int(round(self.num_samples * self.elite_frac)))
        for _ in range(self.iterations):
            samples = self.rng.normal(loc=mean, scale=std, size=(self.num_samples, self.horizon))
            samples = np.clip(samples, self.limits.yaw_rate_min, self.limits.yaw_rate_max)
            # Reward sequences that turn consistently in `direction` -- a
            # pure scan objective, no model rollout (no target state exists
            # to roll the dynamics model forward toward).
            costs = -direction * samples.sum(axis=1)
            elite_idx = np.argsort(costs)[:num_elite]
            elites = samples[elite_idx]
            mean = elites.mean(axis=0)
            std = elites.std(axis=0) + 1e-3

        yaw_rate = float(np.clip(mean[0], self.limits.yaw_rate_min, self.limits.yaw_rate_max))
        return (0.0, 0.0, yaw_rate)


# --------------------------------------------------------------------------
# 4. The agent: the act() interface the real harness calls
# --------------------------------------------------------------------------


SUCCESS_REQUIRED_HOLD_TICKS = 3
"""Must match ``sim.scoring.BENCHMARK_SUCCESS_CRITERIA.required_hold_frames``.

Found live: an earlier version of this agent (and, per PLAN_BENCHMARK.md,
the pre-existing ``ScriptedExpertAgent`` too) declared ``terminate_trigger``
the instant a single tick's ``(distance, bearing)`` fell inside the success
band. The scorer's own independent geometry check requires
``required_hold_frames`` *consecutive* in-band ticks before it will count a
stop as ``SUCCESS`` -- a one-tick-and-stop agent reliably scored
``POLICY_TERMINATE`` instead, confirmed by a live 3-episode run where every
episode ended that way despite the robot visibly reaching the target. Fixed
by holding position (zero velocity command) for ``SUCCESS_REQUIRED_HOLD_TICKS``
consecutive in-band ticks before actually requesting termination.
"""


@dataclass
class WorldModelAgent:
    """``act(perception: SensorPerception) -> HighLevelAction``, backed by a
    learned dynamics model + CEM planner instead of a hand-written control
    law.

    Mirrors ``ScriptedExpertAgent``'s stopping *intent* (stop once inside the
    success band) so the two baselines are judged on navigation quality, not
    on different stopping heuristics -- the interesting difference between
    the two is entirely in how the forward motion command is produced
    (closed-form law vs. learned-model + search). Unlike that baseline, this
    agent holds position for ``SUCCESS_REQUIRED_HOLD_TICKS`` in-band ticks
    before requesting termination (see that constant's docstring for why).

    Only ever reads ``perception.target_distance_m``/``target_bearing_rad``
    when ``perception.target_visible`` is True -- when it isn't, there is no
    target state to plan toward (the real contract reports 0.0 for both,
    which must never be read as "target at distance zero"), so `act()` falls
    back to ``self.planner.plan_search()`` instead (see that method's
    docstring).

    Gives up searching after ``max_search_ticks`` consecutive not-visible
    ticks and requests termination rather than scanning for the rest of the
    episode's time budget -- found live that a target the crude fixed-
    direction scan never happens to sweep across (this is not real frontier
    exploration, see `CEMPlanner.plan_search`) otherwise burns the full
    ~90 s episode budget doing nothing, which is both an honest waste for a
    fallback this crude and, found live, long enough to reliably trigger a
    pre-existing Isaac Sim sensor-lifetime instability in the *next*
    episode's Go2 spawn (the same `TypeError: ... has no len()` symptom
    PLAN_BENCHMARK.md already documents) -- shortening hopeless searches
    sidesteps that without touching `sim/perception.py`/`sim/inspection_env.py`,
    which are out of scope for this migration. Does not change whether an
    episode can succeed (a search this long was never going to find the
    target either way) -- only how it fails: ``POLICY_TERMINATE`` instead of
    ``timeout``, after a bounded search instead of the full time budget.
    """

    model: DynamicsModel
    limits: ActionLimits = DEFAULT_LIMITS
    success_distance_m: float = SUCCESS_MAX_DISTANCE_M
    success_bearing_rad: float = SUCCESS_MAX_ANGLE_ERROR_RAD
    max_search_ticks: int = 100
    """Consecutive not-visible decision ticks (at 5 Hz, so ~20 s) before
    giving up the search and requesting termination -- see class docstring."""
    planner: CEMPlanner = field(init=False, repr=False)
    _in_band_ticks: int = field(default=0, init=False, repr=False)
    _not_visible_ticks: int = field(default=0, init=False, repr=False)

    def __post_init__(self) -> None:
        self.planner = CEMPlanner(model=self.model, limits=self.limits)

    @staticmethod
    def from_pretrained(path: Path | str = DEFAULT_WEIGHTS_PATH) -> "WorldModelAgent":
        """Load the dynamics model trained by :func:`train_dynamics_model`
        from ``path`` and wrap it in a ready-to-use agent."""
        model = DynamicsModel.load(Path(path))
        return WorldModelAgent(model=model)

    def act(self, perception: SensorPerception) -> HighLevelAction:
        if not perception.target_visible:
            # Nothing to servo toward or plan a landing distance against --
            # scan for it instead (see CEMPlanner.plan_search). Also reset
            # the in-band hold counter: losing sight of the target mid-hold
            # means it's no longer confirmed in-band.
            self._in_band_ticks = 0
            self._not_visible_ticks += 1
            if self._not_visible_ticks >= self.max_search_ticks:
                # Give up -- see max_search_ticks' docstring for why.
                self._not_visible_ticks = 0
                self.planner.reset()
                return HighLevelAction(
                    cmd_vx_mps=0.0,
                    cmd_vy_mps=0.0,
                    cmd_yaw_rate_rps=0.0,
                    terminate_trigger=1.0,
                )
            vx, vy, yaw_rate = self.planner.plan_search()
            action = HighLevelAction(cmd_vx_mps=vx, cmd_vy_mps=vy, cmd_yaw_rate_rps=yaw_rate)
            return action.clipped(self.limits)

        self._not_visible_ticks = 0
        distance = perception.target_distance_m
        bearing = perception.target_bearing_rad

        in_band = distance <= self.success_distance_m and abs(bearing) <= self.success_bearing_rad
        if in_band:
            self._in_band_ticks += 1
            if self._in_band_ticks >= SUCCESS_REQUIRED_HOLD_TICKS:
                self._in_band_ticks = 0
                # This episode is about to end from the harness's
                # perspective -- clear the planner's warm-started mean so
                # the *next* episode's first plan() doesn't start from a
                # sequence tuned for a completely unrelated pose.
                self.planner.reset()
                return HighLevelAction(
                    cmd_vx_mps=0.0,
                    cmd_vy_mps=0.0,
                    cmd_yaw_rate_rps=0.0,
                    terminate_trigger=1.0,
                )
            # Hold still while accumulating the required consecutive in-band
            # ticks, rather than letting the planner keep adjusting and
            # risking drifting back out of band before the hold completes.
            return HighLevelAction.zero()

        self._in_band_ticks = 0
        vx, vy, yaw_rate = self.planner.plan(distance, bearing)
        action = HighLevelAction(cmd_vx_mps=vx, cmd_vy_mps=vy, cmd_yaw_rate_rps=yaw_rate)
        return action.clipped(self.limits)


# --------------------------------------------------------------------------
# 5. Closed-loop convergence check (proxy env, pure Python/no Isaac Sim)
# --------------------------------------------------------------------------


def evaluate_closed_loop(
    model: DynamicsModel,
    num_trials: int = 20,
    max_ticks: int = 60,
    seed: int = 42,
) -> list[int]:
    """Run ``WorldModelAgent`` (full agent, including the CEM planner and the
    hold-then-terminate stopping rule) against ``num_trials`` fresh
    :class:`UnicycleProxyEnv` episodes.

    Returns the tick count at which each trial requested termination, or
    ``max_ticks`` for a trial that never did -- a cheap (pure Python, no
    Isaac Sim) proxy signal for "is the planner actually converging", used
    by ``scripts/train_world_model.py`` to log a closed-loop sanity check
    to TensorBoard alongside the open-loop dynamics-model RMSE.

    Builds a `SensorPerception` from the proxy's *true* state every tick via
    :meth:`UnicycleProxyEnv.perception`, gated by the same FOV check the real
    camera-grounded harness applies -- so this closed-loop check exercises
    `WorldModelAgent.act`'s partial-observability path (``plan_search`` when
    not visible) too, not just the always-visible happy path.
    """
    agent = WorldModelAgent(model=model)
    rng = random.Random(seed)
    convergence_ticks: list[int] = []
    for _ in range(num_trials):
        agent.planner.reset()
        agent._in_band_ticks = 0
        agent._not_visible_ticks = 0
        env = UnicycleProxyEnv(rng=rng)
        env.reset()
        converged_at = max_ticks
        for tick in range(max_ticks):
            base_pose = Pose.from_xy_yaw(env.robot_x, env.robot_y, env.robot_yaw)
            perception = env.perception(base_pose)
            action = agent.act(perception)
            if action.wants_termination:
                converged_at = tick
                break
            env.step(action.cmd_vx_mps, action.cmd_vy_mps, action.cmd_yaw_rate_rps)
        convergence_ticks.append(converged_at)
    return convergence_ticks
