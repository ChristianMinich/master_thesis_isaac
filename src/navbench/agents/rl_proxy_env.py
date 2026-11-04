"""Pure-Python kinematic proxy environment for training the RL navigation policy.

Isaac Sim rollouts are far too slow to serve as PPO's inner training loop
(see PLAN_BENCHMARK_RL.md), so this module approximates one F1 category-goal
episode with a planar (x, y, yaw) point/unicycle model driven by the same
``HighLevelAction`` fields (``cmd_vx_mps``, ``cmd_vy_mps``,
``cmd_yaw_rate_rps``) at the harness's real 5 Hz decision rate.

A commanded velocity does **not** take effect instantly -- a first-order lag
filter (``LAG_TAU_LINEAR_S``/``LAG_TAU_YAW_S`` below) tracks it toward the
commanded value each tick, with yaw tracking noticeably slower than linear
velocity tracking. This was added after the first live verification round:
the real frozen Go2 ``Go2FlatTerrainPolicy`` has real tracking lag, and
yaw-rate tracking in particular lags more than linear-velocity tracking (
observed independently while tuning ``ScriptedExpertAgent``). **This fix was
verified live and did not move the live success rate at all** (see
PLAN_BENCHMARK_RL.md's round-2 section) -- recorded honestly rather than
re-tuned to force a different number. Round 3 (this version) instead adds
the two pieces of F1 room structure the proxy was still missing entirely:
room walls (``ROOM_HALF_X``/``ROOM_HALF_Y``, matching ``scenes/
plant_room.py`` exactly) that clamp the robot's position, and a same-class
distractor per episode (any of the two counts as a valid category-goal
stop, exactly like the real room's 2-instances-per-category layout) --
targets are now also sampled inside the rectangular room, not a circular
radius that could place one outside the real walls. The proxy still does not
model gait dynamics, slip, or the settle-period transient -- see
PLAN_BENCHMARK_RL.md's limitations section for what is still a known gap.

Success/failure is scored by the *exact* ``navbench.sim.scoring.
InspectionScorer`` the live Isaac Sim harness uses (only the episode-length
cap is shortened, to keep proxy rollouts fast) -- so the training reward is
anchored to BENCHMARK_SPEC's real success criteria (0.3-1.0 m band, <=45 deg
bearing, 3-frame hold) rather than a hand-rolled approximation that could
silently drift from ``sim/scoring.py``.

**Round 4 (4 Nov 2026) -- sensor-grounded perception migration.** The agent
contract repo-wide changed from privileged ``act(base_pose, target_pose)`` to
``act(perception: SensorPerception)`` (see ``sim/perception.py``): an agent
only learns about the target when a simulated camera's field of view would
actually contain it, never from omniscient pose lookup. This proxy env is
updated to match that training distribution to the real evaluation
distribution:

- ``HALF_FOV_RAD`` mirrors the real camera's horizontal field of view
  (``isaac_unitree_starter/robots/go2/sensor_manager.py``'s
  ``CAMERA_HORIZONTAL_APERTURE=20.955`` / ``CAMERA_FOCAL_LENGTH=12.0``,
  ``half_fov = atan(aperture / (2*focal_length))`` ~= 41.1 deg) -- hardcoded
  here rather than imported, because that module calls ``enable_extension``
  at import time and needs a live Isaac Sim session; this proxy must stay
  pure-Python/import-safe (see ``sim/perception.py``'s own docstring for the
  same constraint).
- ``ProxyNavEnv._detect()`` is a kinematic stand-in for
  ``sim.perception.CameraTargetDetector.detect()``: of the target +
  distractor, whichever is within ``+-HALF_FOV_RAD`` of the robot's current
  heading *and* nearer is "visible"; if neither is within the FOV, nothing is
  visible -- exactly ``SensorPerception``'s own convention (bearing/distance
  are 0.0, not fabricated, when not visible). No occlusion is modeled (the
  proxy has no geometry to occlude with, same scope as its existing
  wall-clamp-only, not raycast, obstacle model).
- ``_observation()`` now returns ``(visible, bearing, distance, time_frac)``
  built *only* from ``_detect()``'s output, not from privileged
  nearest-candidate geometry -- when nothing is visible, ``bearing``/
  ``distance`` are 0.0, matching what a real ``SensorPerception`` would give
  ``RLPolicyAgent.act()``. This is also simpler than round 1-3's cartesian
  ``(bx, by)`` encoding: a real camera gives bearing+distance, not a body-
  frame cartesian offset, so the observation now matches the sensor's own
  native output with zero pose math needed downstream in ``rl_policy.py``.
- The dense "close the distance" reward term is now computed from
  ``_detect()``'s *sensed* distance, gated strictly on ``visible`` -- it is
  the change in sensed distance to *whichever* candidate is currently in
  view, compared against the previous tick's sensed distance to a candidate
  that was *also* visible then (the baseline is dropped, not carried over
  stale, across any tick where nothing was visible). Previously the dense
  reward used privileged nearest-candidate distance unconditionally, which
  would have rewarded the policy for closing in on a target it had no sensory
  basis for ever having found -- exactly the kind of proxy/real mismatch this
  round exists to remove. No reward is substituted while blind (no
  hand-coded "scan" bonus) -- any search behavior is left for PPO/GAE to
  discover from the terminal success bonus's credit propagating backward
  through blind-period actions, per this round's explicit goal of learning
  search rather than hard-coding it.
"""

from __future__ import annotations

import dataclasses
import math
import random
from dataclasses import dataclass

import numpy as np

from navbench.domain.action import ActionLimits
from navbench.domain.semantics import EvidenceKind, SemanticInstance
from navbench.domain.task import TerminationReason
from navbench.domain.types import AABB, Pose, wrap_angle
from navbench.episodes.goal import Goal, GoalType
from navbench.sim.scoring import BENCHMARK_SUCCESS_CRITERIA, InspectionScorer, ScoringConfig

DECISION_HZ = 5.0
"""Matches ``navbench.sim.inspection_env.DECISION_HZ`` -- the real harness's
fixed decision rate; the proxy env steps at the same rate so a trained policy
sees the same control frequency at evaluation time."""
DECISION_DT_S = 1.0 / DECISION_HZ

ROOM_HALF_X = 6.0
ROOM_HALF_Y = 4.5
"""Must match ``scenes/plant_room.py``'s ``ROOM_HALF_X``/``ROOM_HALF_Y``
exactly -- the whole point of this round's fix is that the proxy's walls are
the real room's walls, not an approximation of them."""
WALL_MARGIN_M = 0.5
"""Keep sampled targets this far from a wall, matching plant_room.py's own
object-placement margin in spirit (its own margin is 0.8 m but also accounts
for object footprints the proxy doesn't model)."""
MIN_TARGET_DISTANCE_M = 1.5
PROXY_MAX_EPISODE_TIME_S = 30.0
"""Shortened from BENCHMARK_SUCCESS_CRITERIA's real 120 s cap purely so proxy
rollouts terminate fast during training; the distance/bearing/hold-frame
thresholds that actually define success are left untouched."""
OBS_SCALE_M = 6.0
"""Normalizes body-frame target offsets/distance into roughly unit scale for
the MLP -- shared between training (this module) and evaluation
(``agents/rl_policy.py`` imports this constant) so the two never disagree."""

CAMERA_HORIZONTAL_APERTURE_MM = 20.955
CAMERA_FOCAL_LENGTH_MM = 12.0
"""Mirrors ``isaac_unitree_starter/robots/go2/sensor_manager.py``'s
``CAMERA_HORIZONTAL_APERTURE``/``CAMERA_FOCAL_LENGTH`` exactly -- hardcoded
rather than imported since that module requires a live Isaac Sim session at
import time (see module docstring)."""
HALF_FOV_RAD = math.atan(CAMERA_HORIZONTAL_APERTURE_MM / (2.0 * CAMERA_FOCAL_LENGTH_MM))
"""~0.718 rad (~41.1 deg) -- half of the real camera's horizontal FOV. A
candidate is "visible" iff its bearing from the robot's current heading is
within +-HALF_FOV_RAD, matching ``SensorPerception``'s real-camera-grounded
convention."""

LAG_TAU_LINEAR_S = 0.15
"""First-order time constant for (vx, vy) tracking lag."""
LAG_TAU_YAW_S = 0.35
"""First-order time constant for yaw-rate tracking lag -- noticeably larger
than the linear time constant, matching the real frozen Go2 policy's slower
turning response (see module docstring)."""


def _lag_alpha(dt_s: float, tau_s: float) -> float:
    """Return this tick's first-order filter gain for time constant ``tau_s``.

    Uses the exact discrete-time solution of ``d(actual)/dt = (commanded -
    actual) / tau`` -- ``alpha = 1 - exp(-dt/tau)`` -- rather than the
    explicit-Euler approximation ``dt/tau`` directly: with ``dt=0.2 s``
    (5 Hz) and ``tau=0.15 s`` as suggested, ``dt/tau ~= 1.33 > 1`` would make
    the explicit-Euler update overshoot and oscillate every tick (each step
    would overcorrect past the commanded value and flip sign). The
    exponential form stays in ``(0, 1)`` for any positive ``tau`` and reduces
    to ``dt/tau`` in the small-step limit, so it keeps the intended "first-
    order lag, yaw slower than linear" behavior without the instability.
    """
    return 1.0 - math.exp(-dt_s / tau_s)


DEFAULT_LIMITS = ActionLimits()

DENSE_REWARD_SCALE = 5.0
STEP_PENALTY = 0.02
SUCCESS_BONUS = 20.0
TIMEOUT_PENALTY = 10.0
EARLY_STOP_PENALTY = 5.0


def _sample_room_position(rng: random.Random, min_distance_m: float) -> tuple[float, float]:
    """Sample a point inside the real F1 room's rectangular walls, at least
    ``min_distance_m`` from the spawn origin -- rejection sampling, same
    pattern ``scenes/plant_room.py::_sample_positions`` already uses."""
    for _ in range(200):
        x = rng.uniform(-ROOM_HALF_X + WALL_MARGIN_M, ROOM_HALF_X - WALL_MARGIN_M)
        y = rng.uniform(-ROOM_HALF_Y + WALL_MARGIN_M, ROOM_HALF_Y - WALL_MARGIN_M)
        if math.hypot(x, y) >= min_distance_m:
            return x, y
    return (ROOM_HALF_X - WALL_MARGIN_M, 0.0)  # fallback: should not be reached in practice


def _make_instance(uid: int, position: tuple[float, float]) -> SemanticInstance:
    pose = Pose.from_xy_yaw(position[0], position[1], 0.0)
    return SemanticInstance(
        instance_uid=uid,
        instance_id=str(uid),
        semantic_class="proxy_target",
        instance_name=f"proxy_target_{uid}",
        prim_path=f"/World/proxy_target_{uid}",
        pose=pose,
        bbox=AABB.from_points([pose.position]),
        inspectable=True,
        evidence=(EvidenceKind.LABEL_PLATE,),
    )


def _make_target_and_distractor(
    rng: random.Random,
) -> tuple[SemanticInstance, SemanticInstance]:
    """Sample a target plus one same-class distractor, both inside the real
    F1 room's walls -- matching ``scenes/plant_room.py``'s "2 instances per
    category" layout (any same-class instance is a valid category-goal stop).

    Robot spawn always sits at the origin facing yaw=0 (matching
    ``scenes/plant_room.py``'s fixed ``SPAWN_POSITION``/identity orientation,
    which every real F1 episode also starts from).
    """
    target_pos = _sample_room_position(rng, MIN_TARGET_DISTANCE_M)
    distractor_pos = _sample_room_position(rng, MIN_TARGET_DISTANCE_M)
    return _make_instance(0, target_pos), _make_instance(1, distractor_pos)


@dataclass
class StepResult:
    observation: np.ndarray
    reward: float
    done: bool
    success: bool
    info: dict


class ProxyNavEnv:
    """One proxy episode: kinematic base + the real ``InspectionScorer``.

    Action convention (matches ``agents/rl_policy.py``'s ``PolicyNet``
    output): a 4-vector already clipped to ``[-1, 1]`` per element --
    ``(vx, vy, yaw_rate, stop)`` -- scaled here by ``ActionLimits`` into
    physical units; ``stop >= 0`` (i.e. >= the distribution's median at 0)
    maps to ``stop_requested=True``.
    """

    def __init__(
        self, seed: int | None = None, max_episode_time_s: float = PROXY_MAX_EPISODE_TIME_S
    ) -> None:
        self._rng = random.Random(seed)
        self._criteria = dataclasses.replace(
            BENCHMARK_SUCCESS_CRITERIA, max_episode_time_s=max_episode_time_s
        )
        self._max_episode_time_s = max_episode_time_s
        self._target: SemanticInstance | None = None
        self._candidates: tuple[SemanticInstance, ...] = ()
        self._scorer: InspectionScorer | None = None
        self._pose = Pose.from_xy_yaw(0.0, 0.0, 0.0)
        self._prev_visible_distance: float | None = None
        self._elapsed_s = 0.0
        self._actual_vx = 0.0
        self._actual_vy = 0.0
        self._actual_yaw_rate = 0.0
        self._alpha_linear = _lag_alpha(DECISION_DT_S, LAG_TAU_LINEAR_S)
        self._alpha_yaw = _lag_alpha(DECISION_DT_S, LAG_TAU_YAW_S)

    def reset(self) -> np.ndarray:
        """Start a new episode: fresh random target + same-class distractor
        (matching the real room's 2-instances-per-category layout), robot
        back at the origin and at rest (zero actual velocity, not just zero
        commanded velocity -- the lag filter starts from rest every episode,
        same as a real robot standing still after the settle period)."""
        self._target, distractor = _make_target_and_distractor(self._rng)
        self._candidates = (self._target, distractor)
        goal = Goal(GoalType.CATEGORY, self._target.semantic_class, self._target.semantic_class)
        self._scorer = InspectionScorer(
            ScoringConfig(
                goal=goal,
                target=self._target,
                same_class_candidates=self._candidates,
                geodesic_reference_m=self._target.pose.distance_to(Pose.from_xy_yaw(0.0, 0.0, 0.0)),
                criteria=self._criteria,
            )
        )
        self._pose = Pose.from_xy_yaw(0.0, 0.0, 0.0)
        self._prev_visible_distance: float | None = None
        self._elapsed_s = 0.0
        self._actual_vx = 0.0
        self._actual_vy = 0.0
        self._actual_yaw_rate = 0.0
        return self._observation()

    def _detect(self) -> tuple[bool, float, float]:
        """Kinematic stand-in for ``sim.perception.CameraTargetDetector.detect()``:
        of the target/distractor, return the nearer one's ``(True, bearing,
        distance)`` if its bearing from the robot's current heading is within
        ``+-HALF_FOV_RAD``, else ``(False, 0.0, 0.0)`` -- no privileged
        nearest-candidate lookup, no occlusion modeled (see module docstring).
        """
        best_distance = math.inf
        best_bearing = 0.0
        visible = False
        for candidate in self._candidates:
            dx = candidate.pose.x - self._pose.x
            dy = candidate.pose.y - self._pose.y
            distance = math.hypot(dx, dy)
            bearing = wrap_angle(math.atan2(dy, dx) - self._pose.yaw)
            if abs(bearing) > HALF_FOV_RAD:
                continue
            if distance < best_distance:
                best_distance = distance
                best_bearing = bearing
                visible = True
        if not visible:
            return False, 0.0, 0.0
        return True, best_bearing, best_distance

    def _observation(self) -> np.ndarray:
        visible, bearing, distance = self._detect()
        time_frac = min(1.0, self._elapsed_s / self._max_episode_time_s)
        return np.array(
            [
                1.0 if visible else 0.0,
                bearing / math.pi,
                distance / OBS_SCALE_M,
                time_frac,
            ],
            dtype=np.float32,
        )

    def step(self, clipped_action: np.ndarray) -> StepResult:
        """Advance one 5 Hz decision tick given a ``[-1, 1]``-clipped 4-vector."""
        assert self._scorer is not None and self._target is not None, "call reset() first"
        vx_cmd = float(clipped_action[0]) * DEFAULT_LIMITS.vx_max
        vy_cmd = float(clipped_action[1]) * DEFAULT_LIMITS.vy_max
        yaw_rate_cmd = float(clipped_action[2]) * DEFAULT_LIMITS.yaw_rate_max
        stop_requested = float(clipped_action[3]) >= 0.0

        # First-order lag: the *actual* velocity this tick chases the
        # commanded one rather than snapping to it -- yaw tracks more slowly
        # than linear velocity (see module docstring / LAG_TAU_YAW_S).
        self._actual_vx += (vx_cmd - self._actual_vx) * self._alpha_linear
        self._actual_vy += (vy_cmd - self._actual_vy) * self._alpha_linear
        self._actual_yaw_rate += (yaw_rate_cmd - self._actual_yaw_rate) * self._alpha_yaw

        yaw = self._pose.yaw
        x = self._pose.x + (
            self._actual_vx * math.cos(yaw) - self._actual_vy * math.sin(yaw)
        ) * DECISION_DT_S
        y = self._pose.y + (
            self._actual_vx * math.sin(yaw) + self._actual_vy * math.cos(yaw)
        ) * DECISION_DT_S
        new_yaw = wrap_angle(yaw + self._actual_yaw_rate * DECISION_DT_S)
        # Clamp to the real F1 room's walls (scenes/plant_room.py's exact
        # half-extents) -- a real episode can never drive through a wall;
        # a proxy that could would let the policy learn paths the real room
        # forbids. Simple inelastic clamp (slide along the wall), not a
        # bounce -- matches a robot stopped by contact, not deflected by it.
        x = max(-ROOM_HALF_X, min(ROOM_HALF_X, x))
        y = max(-ROOM_HALF_Y, min(ROOM_HALF_Y, y))
        self._pose = Pose.from_xy_yaw(x, y, new_yaw)
        self._elapsed_s += DECISION_DT_S

        # Dense "close the distance" reward only applies while the policy can
        # actually sense a candidate -- gated on `visible`, computed from the
        # *sensed* distance to whichever candidate is currently in view, not
        # privileged nearest-candidate geometry. The baseline resets (to None)
        # on any tick where nothing is visible, so becoming visible again
        # later (possibly of a different candidate, at an unrelated distance)
        # never produces a spurious reward spike from distance covered while
        # blind. See module docstring for why this changed from round 3.
        # `_detect()` is cheap (two candidates, pure arithmetic) so calling it
        # again in `_observation()` below rather than threading its result
        # through is a deliberate, negligible-cost simplicity trade-off.
        visible, _bearing, sensed_distance = self._detect()
        dense_reward = 0.0
        if visible:
            if self._prev_visible_distance is not None:
                dense_reward = (self._prev_visible_distance - sensed_distance) * DENSE_REWARD_SCALE
            self._prev_visible_distance = sensed_distance
        else:
            self._prev_visible_distance = None

        outcome = self._scorer.step(
            self._pose,
            dt_s=DECISION_DT_S,
            collided=False,
            fell=False,
            stop_requested=stop_requested,
        )

        reward = dense_reward - STEP_PENALTY
        done = False
        success = False
        info: dict = {}
        if outcome is not None:
            done = True
            success = bool(outcome.episode_success)
            info["termination_reason"] = outcome.termination_reason.value
            if success:
                reward += SUCCESS_BONUS
            elif outcome.termination_reason == TerminationReason.TIMEOUT:
                reward -= TIMEOUT_PENALTY
            else:  # POLICY_TERMINATE / WRONG_TARGET: stopped too early or out of band
                reward -= EARLY_STOP_PENALTY

        return StepResult(self._observation(), reward, done, success, info)
