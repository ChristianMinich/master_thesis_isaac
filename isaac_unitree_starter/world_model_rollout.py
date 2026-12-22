"""Run the Go2 through any registered scene, recording every sensor, for the world model.

Collect training data (every episode becomes one DataLogger session):

    python isaac_unitree_starter/world_model_rollout.py --scene terrain_course --headless

Let the trained world model drive, with a window:

    python isaac_unitree_starter/world_model_rollout.py --scene terrain_course --driver world_model

Drivers: `explore` (goal-seeking plus random commands; random walk if the scene has no goal),
`seek` (straight to the goal, the scripted baseline), `random_walk`, `world_model`, and `vla`
(a fine-tuned SmolVLA that sees only the camera, the robot's tilt and the prompt text).
Any name in scenes/registry.py works for --scene. Goals come from the scene, --goal X Y,
--random-goals (a new free spot each time, for bounded flat scenes), or plain text:

    ... --scene room --driver world_model --prompt "go to the chair" --prompt "now the red box"
    ... --scene room --driver world_model --interactive      # type prompts in the terminal

    ... --scene vr_lab --driver seek --random-prompts train --perturb        # demonstrations for the VLA
    ... --scene vr_lab --driver vla --random-prompts test                    # same starts for every driver

Prompts run one after another without resetting the robot. Add --video FILE.mp4 for a demo
video with the prompt, a scene view, the Go2 camera, a floor plan and metrics.
"""

from __future__ import annotations

import argparse
import json
import math
import queue
import random
import shutil
import sys
import threading
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO_ROOT / "src"), str(REPO_ROOT / "isaac_unitree_starter")]

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--scene", default="terrain_course")
parser.add_argument("--driver", choices=("explore", "seek", "random_walk", "world_model", "vla"), default="explore")
parser.add_argument("--episodes", type=int, default=1)
parser.add_argument("--minutes", type=float, default=None, help="stop starting episodes after this much wall time")
parser.add_argument("--max-episode-s", type=float, default=45.0, help="simulated seconds before an episode times out")
parser.add_argument("--goal", type=float, nargs=2, default=None, metavar=("X", "Y"))
parser.add_argument("--random-goals", action="store_true", help="random free goals and spawns (bounded flat scenes)")
parser.add_argument("--prompt", action="append", default=[], help="text goal, repeatable; see text_goals.py")
parser.add_argument("--random-prompts", choices=("train", "test"), help="random spawn and object per episode; test uses unseen wording")
parser.add_argument("--perturb", action="store_true", help="push the driver off course now and then; its own commands are kept as labels")
parser.add_argument("--interactive", action="store_true", help="read text goals from the terminal")
parser.add_argument("--no-route", action="store_true", help="head straight for the goal instead of around furniture")
parser.add_argument("--goal-radius", type=float, default=0.5, help="metres from the goal that count as arrived")
parser.add_argument("--discard", action="store_true", help="delete each recording afterwards (~20 MB per second)")
parser.add_argument("--spawn-along-course", action="store_true", help="start each episode at a random point before the goal")
parser.add_argument("--locomotion", choices=("rough", "flat"), default="rough")
parser.add_argument("--checkpoint", type=Path, default=None, help="default: runs/multimodal_world_model/<scene>/model.pt")
parser.add_argument("--data-dir", type=Path, default=REPO_ROOT / "data" / "episodes" / "world_model")
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--video", type=Path, default=None, help="also write a demo video (needs --locomotion rough)")
parser.add_argument("--headless", action="store_true")
args, _ = parser.parse_known_args()

from isaacsim import SimulationApp  # noqa: E402

simulation_app = SimulationApp({"headless": args.headless})

import numpy as np  # noqa: E402
import omni.timeline  # noqa: E402
import torch  # noqa: E402
from isaacsim.core.rendering_manager import RenderingManager  # noqa: E402
from isaacsim.core.simulation_manager import SimulationManager  # noqa: E402
from isaacsim.core.simulation_manager.impl.isaac_events import IsaacEvents  # noqa: E402

import app_config as config  # noqa: E402
from clearance_map import ClearanceMap  # noqa: E402
from controllers.goal_explorer_controller import GoalExplorerController  # noqa: E402
from controllers.random_walk_controller import RandomWalkController  # noqa: E402
from go2_paradigms.data.multimodal import live_observation, proprio_vector  # noqa: E402
from robots.go2.go2_controller import DEFAULT_PRIM_PATH  # noqa: E402
from robots.go2.height_scan import HeightScanner  # noqa: E402
from robots.go2.go2_robot import Go2Robot  # noqa: E402
from scenes.registry import get_scene  # noqa: E402
from text_goals import PromptError, SceneObject, random_prompt, resolve, scene_objects  # noqa: E402

# CPU physics: with one robot it is not slower, and PhysX's GPU pipeline reports zero foot
# contact force (see robots/go2/sensor_manager.py), which would silently blank that input.
PHYSICS_DEVICE = "cpu"
TICKS_PER_FRAME = 5  # 50 Hz proprioception, 10 Hz camera/LiDAR/decisions
SETTLE_TICKS = 40
HOLD_FRAMES = 10  # stand still this long at the goal before it counts
HOLD_TOLERANCE_M = 0.25
ROAM_GOAL_S = 9.0
ROAM_CLEARANCE_M = 0.45
MIN_GOAL_DISTANCE_M = 1.5  # a closer random goal would be a free success
ROAM_PATH_CLEARANCE_M = 0.3
BLOCKED_FRAMES, BLOCKED_DISTANCE_M = 15, 0.08  # roaming: this little movement means "back out"
BACK_OUT_FRAMES = 12
FALL_UPRIGHTNESS = 0.4
STUCK_WINDOW_S, STUCK_DISTANCE_M = 6.0, 0.25
ROAM_STUCK_WINDOW_S = 15.0  # roaming backs out and turns on the spot, which is not being stuck
SPAWN_CLEARANCE_M = 0.42
LIDAR_STRIDE = 13  # ~33k points per scan; coprime to the 32 channels, so all of them stay covered


def _pose(go2: Go2Robot) -> tuple[float, float, float, float, float]:
    """(x, y, z, yaw, uprightness) of the base."""
    position, orientation = go2.controller.policy.robot.get_world_poses()
    x, y, z = (float(v) for v in position.numpy()[0])
    w, a, b, c = (float(v) for v in orientation.numpy()[0])
    return x, y, z, math.atan2(2 * (w * c + a * b), 1 - 2 * (b * b + c * c)), 1 - 2 * (a * a + b * b)


_planner = None
_model_name = ""
_demo = None  # DemoRecorder, with --video


def _update(go2: Go2Robot, command, walking: bool = False) -> None:
    """One simulation tick, filmed if there is a demo video."""
    simulation_app.update()
    if _demo is not None:
        x, y, _, yaw, _ = _pose(go2)
        _demo.tick(go2, (x, y, yaw), command, walking, config.RENDERING_DT)


def _linger(go2: Go2Robot, command, seconds: float) -> None:
    """Keep filming a robot that stands still, so the result can be read."""
    if _demo is not None:
        command[:] = 0.0
        for _ in range(round(seconds / config.RENDERING_DT)):
            _update(go2, command)


def _load_planner() -> None:
    global _planner, _model_name
    from go2_paradigms.modules.multimodal_world_model import LatentPlanner, load_world_model

    path = args.checkpoint or REPO_ROOT / "runs" / "multimodal_world_model" / args.scene / "model.pt"
    if not path.exists():
        raise FileNotFoundError(f"no trained world model at {path} -- run scripts/train_multimodal_world_model.py")
    model, extra = load_world_model(path, "cuda" if torch.cuda.is_available() else "cpu")
    _planner = LatentPlanner(model, extra["action_low"], extra["action_high"])
    _model_name = model.describe(extra)


def _load_vla() -> None:
    global _planner, _model_name
    from vla_client import VlaClient

    _planner = VlaClient(args.checkpoint or REPO_ROOT / "runs" / "vla" / args.scene)
    _model_name = _planner.name


def _perturbation(seed: int):
    """fn(command) -> command, replaced by a random one for short spells (about a fifth of the time)."""
    rng = random.Random(seed)
    left, push = 0, [0.0, 0.0, 0.0]

    def apply(command):
        nonlocal left, push
        if left > 0:
            left -= 1
            return push
        if rng.random() < 0.03:
            left, push = rng.randint(4, 10), [rng.uniform(0.0, 0.8), rng.uniform(-0.3, 0.3), rng.uniform(-0.8, 0.8)]
        return command

    return apply


def _build_driver(go2: Go2Robot, goal, bounds, clearance: ClearanceMap | None, seed: int, prompt: str = ""):
    """Returns fn(dt, observation, heading_for) -> [vx, vy, wz]."""
    if args.driver == "vla":
        if not prompt:
            raise ValueError("--driver vla needs text: --prompt, --random-prompts or --interactive")
        _planner.reset(prompt)
        return lambda dt, observation, heading_for: _planner.act(*observation)
    if args.driver == "world_model":
        if goal is None:
            raise ValueError("--driver world_model needs a goal: --goal, --random-goals, --prompt or --interactive")
        _planner.reset()
        return lambda dt, observation, heading_for: _planner.act(observation).tolist()
    if args.driver == "explore" and args.random_goals:
        return _roam(go2, clearance, seed)
    if args.driver == "random_walk" or goal is None:
        if args.driver == "seek":
            raise ValueError(f"--driver seek needs a goal; scene {args.scene!r} has none, pass --goal X Y")
        walker = RandomWalkController("cpu", go2.controller, bounds_half_extent=bounds, seed=seed)
        return lambda dt, observation, heading_for: walker.update(dt).tolist()
    seeker = GoalExplorerController(goal, explore=args.driver == "explore", seed=seed)

    def drive(dt, observation, heading_for):
        x, y, _, yaw, _ = _pose(go2)
        seeker.set_goal(heading_for)
        return seeker.command(dt, x, y, yaw)

    return drive


def _roam(go2: Go2Robot, clearance: ClearanceMap, seed: int):
    """Explore toward one random free spot after another, for the whole episode."""
    rng = random.Random(seed)
    seeker = GoalExplorerController(clearance.sample(rng, ROAM_CLEARANCE_M), seed=seed)
    target, left, backing = None, 0.0, 0
    back_out = [0.0, 0.0, 0.0]
    track: list[tuple[float, float]] = []

    def next_target(here):
        """A free spot the robot can walk straight to, if a few tries find one."""
        for _ in range(30):
            spot = clearance.sample(rng, ROAM_CLEARANCE_M)
            if math.dist(spot, here) > 1.0 and clearance.line_clearance(here, spot) >= ROAM_PATH_CLEARANCE_M:
                break
        return spot

    def drive(dt, observation, heading_for):
        nonlocal target, left, backing, back_out
        x, y, _, yaw, _ = _pose(go2)
        left -= dt
        track.append((x, y))
        if backing > 0:
            backing -= 1
            if backing == 0:
                track.clear()
                target = None
            return back_out
        if len(track) > BLOCKED_FRAMES and math.dist(track[-1], track[-BLOCKED_FRAMES]) < BLOCKED_DISTANCE_M:
            backing = BACK_OUT_FRAMES
            back_out = [rng.uniform(-0.4, -0.25), rng.uniform(-0.2, 0.2), rng.choice((-1, 1)) * rng.uniform(0.3, 0.8)]
            return back_out
        if target is None or left <= 0.0 or math.dist(target, (x, y)) < args.goal_radius:
            target, left = next_target((x, y)), ROAM_GOAL_S
            seeker.set_goal(target)
        return seeker.command(dt, x, y, yaw)

    return drive


def _spawn_pose(go2: Go2Robot, default: list[float], goal, clearance, rng: random.Random) -> tuple[list[float], float]:
    if args.random_goals or args.random_prompts:
        x, y = clearance.sample(rng, ROAM_CLEARANCE_M)
        ground = go2.controller.policy.height_scanner.highest_ground((x, y), default[2] + 0.5)
        return [x, y, min(ground, 0.05) + SPAWN_CLEARANCE_M], rng.uniform(-math.pi, math.pi)
    if not (args.spawn_along_course and goal is not None):
        return default, rng.uniform(-0.2, 0.2)  # otherwise every scripted episode would be identical
    fraction = rng.uniform(0.0, 0.85)
    x, y = (default[i] + fraction * (goal[i] - default[i]) for i in (0, 1))
    y += rng.uniform(-0.6, 0.6)
    ground = go2.controller.policy.height_scanner.highest_ground((x, y), default[2] + 1.0)
    return [x, y, ground + SPAWN_CLEARANCE_M], rng.uniform(-0.5, 0.5)


def _run_episode(go2: Go2Robot, command, counters: dict, goal, bounds, clearance, seed: int, spawn=None, yaw=0.0, prompt="", target="") -> dict:
    """Drive to `goal` and record it. With `spawn=None` the robot carries on from where it stands."""
    if spawn is not None:
        go2.controller.reset(spawn, yaw)
    command[:] = 0.0
    if _demo is not None:
        x, y, _, heading, _ = _pose(go2)
        where = "" if goal is None else f"goal ({goal[0]:.2f}, {goal[1]:.2f})"
        text = f"\u201c{prompt}\u201d" if prompt else f"Run {seed % 1000 + 1}: walk to the goal"
        _demo.begin(text, f"{target} \u00b7 {where}" if target else where, goal, (x, y, heading))
    for _ in range(SETTLE_TICKS):
        _update(go2, command)

    drive = _build_driver(go2, goal, bounds, clearance, seed, prompt)
    perturb = _perturbation(seed) if args.perturb else None
    wanted: dict[int, list[float]] = {}  # tick -> what the driver asked for, before any perturbation
    dof_names = list(go2.controller.policy.robot.dof_names)
    timeline = omni.timeline.get_timeline_interface()
    history: list[np.ndarray] = []
    track: list[tuple[float, float]] = []
    outcome, dt = "timeout", config.RENDERING_DT
    held = 0
    go2.logger.start()
    for tick in range(round(args.max_episode_s / dt)):
        if not simulation_app.is_running():
            outcome = "interrupted"
            break
        _update(go2, command, walking=True)
        is_frame = tick % TICKS_PER_FRAME == 0
        record = go2.log_step(
            step=tick, sim_time=timeline.get_current_time(), physics_step=counters["physics"],
            command=command, action=go2.get_last_action(), with_exteroception=is_frame,
        )
        history = [*history[-8:], proprio_vector(record["row"], dof_names)]
        if not is_frame:
            continue

        x, y, z, heading, upright = _pose(go2)
        track.append((x, y))
        roaming = args.driver == "explore" and args.random_goals
        window = round((ROAM_STUCK_WINDOW_S if roaming else STUCK_WINDOW_S) / (dt * TICKS_PER_FRAME))
        if upright < FALL_UPRIGHTNESS:
            outcome = "fall"
            break
        to_goal = math.inf if goal is None else math.hypot(goal[0] - x, goal[1] - y)
        if held or to_goal < args.goal_radius:
            command[:] = 0.0
            wanted[tick] = [0.0, 0.0, 0.0]
            held += 1
            if held <= HOLD_FRAMES:
                continue
            outcome = "goal" if to_goal < args.goal_radius + HOLD_TOLERANCE_M else "overshoot"
            break
        if len(track) > window and math.dist(track[-1], track[-window]) < STUCK_DISTANCE_M:
            outcome = "stuck"
            break
        if record["camera"]["rgb"] is None or record["camera"]["depth"] is None:
            continue  # renderer warm-up: hold the current command
        heading_for = goal
        if goal is not None and clearance is not None and not args.no_route:
            routes = clearance.routes_from((x, y))
            heading_for = [*routes.waypoint(goal[:2]), 0.0]
            if _demo is not None:
                _demo.state.route = routes.path_to(goal[:2])
        observation = None
        if args.driver == "world_model":
            observation = live_observation(record, history, heading_for)
        elif args.driver == "vla":  # no goal, route or pose: only what the robot itself has
            observation = record["camera"]["rgb"], history[-1][:3]
        asked = [float(v) for v in drive(dt * TICKS_PER_FRAME, observation, heading_for)]
        wanted[tick] = asked
        command[:] = torch.tensor(perturb(asked) if perturb else asked, dtype=command.dtype)
        if _demo is not None:
            _demo.decision((x, y, heading), getattr(_planner, "predicted_path", None))
    go2.logger.stop()
    if _demo is not None:
        _demo.finish(outcome)
        _linger(go2, command, 2.0)

    distance = sum(math.dist(a, b) for a, b in zip(track, track[1:]))
    summary = {
        "outcome": outcome, "scene": args.scene, "driver": args.driver, "seed": seed, "goal_position": goal,
        "duration_s": round(len(track) * dt * TICKS_PER_FRAME, 2), "path_length_m": round(distance, 3),
        "start_xy": track[0], "final_xy": track[-1],
        "furthest_x": max(p[0] for p in track),
        "final_goal_distance_m": None if goal is None else round(math.dist(track[-1], goal[:2]), 3),
    }
    if prompt:
        summary |= {"prompt": prompt, "target": target}
    command[:] = 0.0
    if args.discard:
        shutil.rmtree(go2.logger.session_dir)
    elif outcome != "interrupted":
        Path(go2.logger.session_dir, "episode.json").write_text(json.dumps(summary | {"wanted_commands": wanted} if prompt else summary, indent=2))
    return summary


def _log_to_tensorboard(results: list[dict]) -> None:
    from torch.utils.tensorboard import SummaryWriter

    log_dir = REPO_ROOT / "runs" / "multimodal_world_model" / args.scene / "tb" / f"rollout_{args.driver}_seed{args.seed}"
    writer = SummaryWriter(log_dir=str(log_dir))
    for i, result in enumerate(results):
        for key in ("duration_s", "path_length_m", "final_goal_distance_m", "furthest_x"):
            if result[key] is not None:
                writer.add_scalar(f"rollout/{key}", result[key], i)
        writer.add_scalar("rollout/reached_goal", float(result["outcome"] == "goal"), i)
        writer.add_scalar("rollout/fell", float(result["outcome"] == "fall"), i)
    writer.close()


def _prompts():
    """Yield text goals from --prompt, then the terminal; None while waiting for typing."""
    yield from args.prompt
    if not args.interactive:
        return
    typed: queue.Queue[str] = queue.Queue()

    def read() -> None:
        for line in sys.stdin:
            typed.put(line.strip())
        typed.put("quit")

    threading.Thread(target=read, daemon=True).start()
    print(">>> [rollout] type a goal, e.g. 'go to the nearest chair' or 'go to 1.5, -2'; 'quit' to stop", flush=True)
    while True:
        try:
            line = typed.get_nowait()
        except queue.Empty:
            yield None
            continue
        if line in ("quit", "exit"):
            return
        if line:
            yield line


def _objects(scene) -> list[SceneObject]:
    return scene_objects(args.scene) + [SceneObject(name, label, lo, hi) for label, name, lo, hi in scene.labelled_boxes]


def _random_prompt_task(objects, clearance, spawn, yaw: float, rng: random.Random):
    """(prompt, target, goal) for an object that can be reached from `spawn` and is not already there."""
    while True:
        prompt = random_prompt(objects, rng, unseen_wording=args.random_prompts == "test")
        try:
            text_goal = resolve(prompt, objects, clearance, (*spawn[:2], yaw))
        except PromptError:
            continue
        if math.dist(text_goal.position, spawn[:2]) >= MIN_GOAL_DISTANCE_M:
            return prompt, text_goal.target, [*text_goal.position, 0.0]


def _run_prompts(go2: Go2Robot, command, counters: dict, scene, clearance, spawn, yaw: float) -> list[dict]:
    objects = _objects(scene)
    go2.controller.reset(spawn, yaw)
    results, visited = [], []
    for prompt in _prompts():
        if not simulation_app.is_running():
            break
        if prompt is None:
            simulation_app.update()
            continue
        x, y, _, heading, _ = _pose(go2)
        try:
            text_goal = resolve(prompt, objects, clearance, (x, y, heading), visited)
        except PromptError as error:
            print(f">>> [rollout] {prompt!r}: staying put -- {error}", flush=True)
            if _demo is not None:
                _demo.begin(f"\u201c{prompt}\u201d", str(error).split(". Or")[0], None, (x, y, heading))
                _demo.finish("cannot do that")
                _linger(go2, command, 4.0)
            continue
        print(f">>> [rollout] {prompt!r} -> {text_goal.target}, walking to {text_goal.position}", flush=True)
        visited.append(text_goal.target)
        goal = [*text_goal.position, 0.0]
        result = _run_episode(go2, command, counters, goal, scene.bounds_half_extent, clearance, args.seed, prompt=prompt, target=text_goal.target)
        results.append(result)
        print(f">>> [rollout] {json.dumps(result)}", flush=True)
        if result["outcome"] == "fall":  # stand it back up where it started
            go2.controller.reset(spawn, yaw)
    return results


def main() -> None:
    SimulationManager.set_backend(config.PHYSICS_BACKEND)
    SimulationManager.set_physics_sim_device(PHYSICS_DEVICE)
    SimulationManager.set_physics_dt(config.PHYSICS_DT)
    RenderingManager.set_dt(config.RENDERING_DT)

    scene = get_scene(args.scene).build()
    goal = [*args.goal, 0.0] if args.goal else scene.goal_position
    # One folder per process, so parallel collectors never share a timestamped session name.
    root = args.data_dir / args.scene / f"{args.driver}_seed{args.seed}"
    go2 = Go2Robot(
        position=scene.default_spawn_position, recordings_root=str(root), locomotion=args.locomotion, lidar_stride=LIDAR_STRIDE,
        extra_metadata={"scene": args.scene, "goal_position": goal, "driver": args.driver, "locomotion": args.locomotion},
    )
    command = torch.zeros(3, device=PHYSICS_DEVICE)
    counters = {"physics": 0}

    def on_physics_step(dt: float, _context) -> None:
        go2.on_physics_step(dt, command)
        counters["physics"] += 1

    SimulationManager.register_callback(on_physics_step, IsaacEvents.POST_PHYSICS_STEP)
    omni.timeline.get_timeline_interface().play()
    for _ in range(20):
        simulation_app.update()
    if not go2.ready:
        raise RuntimeError("the Go2 never initialized")

    text_mode = bool(args.prompt or args.interactive)
    clearance, scanner = None, go2.controller.policy.height_scanner
    if scene.scanned_floor_paths:
        collider, scanned = scene.scanned_floor_paths
        scanner = HeightScanner.from_stage(PHYSICS_DEVICE, (DEFAULT_PRIM_PATH, collider), include=(scanned,))
    if args.random_goals or args.random_prompts or (text_mode and scene.goal_position is None):
        if scene.bounds_half_extent is None or args.locomotion != "rough":
            raise ValueError("random and text goals need a bounded scene and --locomotion rough")
        clearance = ClearanceMap.from_scanner(scanner, scene.bounds_half_extent)

    if args.driver == "world_model":
        _load_planner()
    if args.driver == "vla":
        _load_vla()
    if args.video:
        global _demo
        from demo_video import DemoRecorder

        if scene.bounds_half_extent is None or args.locomotion != "rough":
            raise ValueError("--video needs a bounded scene and --locomotion rough")
        _demo = DemoRecorder(
            args.video, f"Unitree Go2 in {args.scene.replace('_', ' ')} \u00b7 " + (_model_name or f"{args.driver} driver, no learned model"),
            scene, scanner, clearance, args.goal_radius
        )

    rng = random.Random(args.seed)
    results, started = [], time.time()
    objects = _objects(scene) if args.random_prompts else []
    if text_mode:
        results = _run_prompts(go2, command, counters, scene, clearance, scene.default_spawn_position, 0.0)
    for episode in range(0 if text_mode else args.episodes):
        if not simulation_app.is_running() or (args.minutes and time.time() - started > args.minutes * 60):
            break
        spawn, yaw = _spawn_pose(go2, scene.default_spawn_position, goal, clearance, rng)
        if args.random_goals and args.driver != "explore":
            goal = [*clearance.sample(rng, ROAM_CLEARANCE_M), 0.0]
            while math.dist(goal[:2], spawn[:2]) < MIN_GOAL_DISTANCE_M:
                goal = [*clearance.sample(rng, ROAM_CLEARANCE_M), 0.0]
        prompt = target = ""
        if args.random_prompts:
            prompt, target, goal = _random_prompt_task(objects, clearance, spawn, yaw, rng)
        result = _run_episode(
            go2, command, counters, goal, scene.bounds_half_extent, clearance, args.seed * 1000 + episode, spawn, yaw, prompt, target
        )
        results.append(result)
        print(f">>> [rollout] episode {episode}: {json.dumps(result)}", flush=True)
    if _demo is not None:
        _demo.close()
    _log_to_tensorboard(results)
    simulated = sum(r["duration_s"] for r in results)
    print(f">>> [rollout] {len(results)} episodes, {simulated:.0f}s simulated in {time.time() - started:.0f}s", flush=True)


if __name__ == "__main__":
    exit_code = 0
    try:
        main()
    except Exception:
        import traceback

        traceback.print_exc()
        sys.stderr.flush()
        exit_code = 1
    simulation_app.close(exit_code=exit_code) if exit_code else simulation_app.close()
