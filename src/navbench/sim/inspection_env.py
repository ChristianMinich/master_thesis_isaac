"""Live Isaac Sim loop: build one F1 layout, drive the frozen locomotion base
from an agent's ``HighLevelAction`` at the 5 Hz decision rate, score it.

Plain-Isaac-Sim app, not an Isaac Lab ``ManagerBasedRLEnv`` -- mirrors
``isaac_unitree_starter/main.py``'s proven ``SimulationApp`` +
``SimulationManager`` physics-callback pattern. Isaac Lab's manager-based
machinery (Observation/Action/Event managers) isn't needed: the frozen
locomotion policy already is the "shared base" BENCHMARK_SPEC asks for, and
this env's only job is driving it and scoring the result.

Precondition (same as ``isaac_unitree_starter/main.py``): called from inside
a running ``SimulationApp``, after the ``/World/PhysicsScene`` prim has
already been created and ``SimulationManager``'s physics dt/device/backend
configured by the caller. Requires ``<isaacsim>/python.sh``.
"""

from __future__ import annotations

import dataclasses
import random

from navbench.domain.action import HighLevelAction
from navbench.domain.task import EpisodeOutcome
from navbench.domain.types import Pose
from navbench.episodes.budgets import energy_budget_j, time_budget_s
from navbench.episodes.episode import Episode
from navbench.episodes.goal import sample_category_goal
from navbench.scenes.plant_room import PlantRoomBuild, build_plant_room
from navbench.sim.locomotion import FrozenGo2Locomotion
from navbench.sim.perception import CameraTargetDetector, SensorPerception
from navbench.sim.scoring import BENCHMARK_SUCCESS_CRITERIA, InspectionScorer, ScoringConfig

DECISION_HZ = 5.0
SETTLE_DECISION_TICKS = 10
"""Decision ticks (at DECISION_HZ) to hold a zero command after spawn, giving
the frozen policy time to finish standing before the agent's commands start."""
FALL_HEIGHT_M = 0.08
"""Base height below which the robot is considered to have toppled. A crude
proxy -- no contact sensor exists yet to detect a real fall more directly.
Calibrated live against `isaac_unitree_starter/main.py --test` (known-good):
the frozen policy's normal trotting gait dips the base to ~0.12-0.13 m, well
above this threshold, while standing idle settles around ~0.22-0.29 m -- an
earlier 0.15 m threshold sat inside the normal walking range and produced
false-positive "instability" terminations during ordinary forward walking."""


def generate_episode(
    seed: int, episode_id: str, rng: random.Random
) -> tuple[Episode, PlantRoomBuild]:
    """Build one F1 layout and sample a category-goal episode from it.

    Builds the scene exactly once (the caller then passes ``build`` straight
    into :func:`run_episode` instead of it rebuilding internally). The
    shortest-path distance is approximated as the straight-line spawn-to-
    target distance -- F1's single open room has no obstacles between spawn
    and any target in this slice, so that's a reasonable stand-in for a real
    geodesic path length, which needs a navmesh/graph search once a scene has
    obstacles (see PLAN_BENCHMARK.md).
    """
    build = build_plant_room(seed)
    goal, target = sample_category_goal(build.registry, rng)
    spawn = Pose(build.spawn_position)
    shortest_path_m = spawn.distance_to(target.pose)
    episode = Episode(
        episode_id=episode_id,
        scene_family="F1",
        layout_seed=seed,
        start_pose=spawn,
        goal=goal,
        target_instance_name=target.instance_name,
        shortest_path_m=shortest_path_m,
        time_budget_s=time_budget_s(shortest_path_m),
        energy_budget_j=energy_budget_j(shortest_path_m),
    )
    return episode, build


def run_episode(
    episode: Episode,
    build: PlantRoomBuild,
    agent,
    simulation_app,
    *,
    rendering_dt: float = 1.0 / 50.0,
    max_decision_steps: int = 4000,
    go2_prim_path: str | None = None,
) -> EpisodeOutcome:
    """Run ``agent`` through ``episode`` against its already-built ``build``,
    return the ground-truth outcome.

    ``agent`` must expose ``act(perception: SensorPerception) ->
    HighLevelAction`` (``agents.scripted_expert.ScriptedExpertAgent``'s
    interface). The agent receives **only sensor-grounded information** --
    ``sim/perception.py``'s ``CameraTargetDetector``, mounted on this
    episode's own Go2, decides whether the target is visible this tick
    (respecting the camera's real field of view and occlusion) and supplies
    its bearing/distance only when it is. The evaluator (this function and
    ``scorer``) still uses ground truth to score the episode -- that's
    BENCHMARK_SPEC's own rule ("the evaluator uses ground truth... and never
    feeds back into the policy"); only the agent's *input* is now
    sensor-limited. ``simulation_app`` is the caller's running
    ``SimulationApp`` -- physics only actually advances
    inside ``simulation_app.update()`` (mirrors ``isaac_unitree_starter/main.py``'s
    callback + update-loop pattern; a bare ``on_physics_step`` call with no
    ``update()`` driving it does not step PhysX at all). Collision detection
    is not wired up yet (no contact sensor on the Go2 in this scene, see
    PLAN_BENCHMARK.md) -- every episode runs with ``collided=False``.
    ``go2_prim_path`` MUST be unique per episode when running several episodes
    in one process: reusing a prim path reuses the *same* underlying
    articulation, which carries over joint positions/velocities from however
    the previous episode ended (e.g. a collapsed fall) even though the base
    transform is reset -- repositioning the Xform does not reset PhysX's
    internal rigid-body/joint state. Proper multi-episode reset (teardown or a
    real reset API) is deferred, see PLAN_BENCHMARK.md.

    Raises:
        RuntimeError: if neither a terminal outcome nor the decision-step
            safety cap is reached (should not happen: the scorer's own
            ``max_episode_time_s`` check fires well before this cap).
    """
    import omni.timeline
    from isaacsim.core.simulation_manager import SimulationManager
    from isaacsim.core.simulation_manager.impl.isaac_events import IsaacEvents

    target = build.registry.by_name(episode.target_instance_name)
    candidates = tuple(
        inst for inst in build.registry.instances if inst.semantic_class == target.semantic_class
    )
    criteria = dataclasses.replace(
        BENCHMARK_SUCCESS_CRITERIA, max_episode_time_s=episode.time_budget_s
    )
    scorer = InspectionScorer(
        ScoringConfig(
            goal=episode.goal,
            target=target,
            same_class_candidates=candidates,
            geodesic_reference_m=episode.shortest_path_m,
            criteria=criteria,
        )
    )

    locomotion_kwargs = {"position": list(episode.start_pose.position)}
    if go2_prim_path is not None:
        locomotion_kwargs["prim_path"] = go2_prim_path
    locomotion = FrozenGo2Locomotion(**locomotion_kwargs)
    locomotion.spawn()
    detector = CameraTargetDetector(locomotion.base_link_path)

    current_action = HighLevelAction.zero()

    def _on_physics_step(dt: float, _context) -> None:
        locomotion.on_physics_step(dt, current_action)

    callback_uid = SimulationManager.register_callback(
        _on_physics_step, IsaacEvents.POST_PHYSICS_STEP
    )
    try:
        omni.timeline.get_timeline_interface().play()
        simulation_app.update()

        render_steps_per_decision = max(1, round((1.0 / DECISION_HZ) / rendering_dt))
        for tick in range(max_decision_steps):
            for _ in range(render_steps_per_decision):
                simulation_app.update()
            if not locomotion.ready:
                continue

            base_pose = locomotion.base_pose()
            fell = base_pose.z < FALL_HEIGHT_M
            if tick < 10 or tick % 10 == 0:
                print(
                    f"    [inspection_env] tick={tick} base_xyz="
                    f"({base_pose.x:.2f},{base_pose.y:.2f},{base_pose.z:.2f}) fell={fell}",
                    flush=True,
                )
            if tick < SETTLE_DECISION_TICKS:
                # Let the frozen policy finish standing up before handing it a
                # command -- an instant full-speed command from a cold
                # initialize() reliably trips the policy (found live: it fell
                # within 4 ticks without this settle period).
                current_action = HighLevelAction.zero()
                continue
            visible, bearing, distance = detector.detect(episode.goal.semantic_class)
            perception = SensorPerception(
                self_pose=base_pose,
                target_visible=visible,
                target_bearing_rad=bearing,
                target_distance_m=distance,
                nearest_obstacle_m=detector.nearest_obstacle_m(),
            )
            current_action = agent.act(perception)
            outcome = scorer.step(
                base_pose,
                dt_s=1.0 / DECISION_HZ,
                collided=False,
                fell=fell,
                stop_requested=current_action.wants_termination,
            )
            if outcome is not None:
                return outcome
    finally:
        SimulationManager.deregister_callback(callback_uid)

    raise RuntimeError(
        f"run_episode hit its {max_decision_steps}-step safety cap without the scorer's own "
        "time-budget timeout firing first -- investigate before trusting this result"
    )
