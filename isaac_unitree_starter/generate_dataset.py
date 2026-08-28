"""Entry point: generate a YOLO object-detection dataset from the Go2 onboard
camera using Omniverse Replicator (RGB + tight 2D bounding boxes), with
semantic labels driven by a perception_dataset ClassRegistry rather than
manual annotation.

Reuses the same components as main.py/replicator_demo.py (Scene, Go2Robot,
controllers/registry.py's movement policies) so the robot drives around the
scene like it would live, giving varied camera viewpoints "for free";
perception_dataset/ adds the labeling, dataset camera, domain randomization,
and export logic on top without touching any of those existing components.

--target and --controller are independent axes (see perception_dataset/targets
and controllers/registry.py for the registered options) -- generate_dataset_batch.py
runs many combinations of both, each as its own subprocess, and merges the
results into one combined dataset.

Usage:
    <isaacsim>/python.sh generate_dataset.py --target go2_room --controller random_walk --num-frames 200
    <isaacsim>/python.sh generate_dataset.py --num-frames 20 --test   # quick smoke run
"""

from isaacsim import SimulationApp

import argparse
import os
import time

parser = argparse.ArgumentParser(description="Generate a YOLO dataset from the Go2 onboard camera via Replicator")
parser.add_argument("--target", default="go2_room", help="Registered dataset target (see perception_dataset/targets)")
parser.add_argument(
    "--controller",
    default="random_walk",
    help="Registered movement policy driving the Go2 while capturing (see controllers/registry.py)",
)
parser.add_argument("--num-frames", type=int, default=200, help="Number of randomized captures to take")
parser.add_argument("--train-split", type=float, default=0.85, help="Fraction of frames assigned to the train split")
parser.add_argument("--seed", type=int, default=0, help="Seed for the train/val split and Go2 pose randomization")
parser.add_argument(
    "--out-dir",
    default=None,
    help="Output dataset directory (default: isaac_unitree_starter/datasets/<target>)",
)
parser.add_argument("--settle-steps", type=int, default=20, help="Physics/render steps to advance between captures")
parser.add_argument("--video", action="store_true", help="Also export an MP4 preview of the captured frames")
parser.add_argument(
    "--debug-preview-count",
    type=int,
    default=20,
    help="Number of train-split images to render with boxes drawn on, for a visual sanity check (0 to disable)",
)
parser.add_argument(
    "--randomize-go2-pose",
    action="store_true",
    help="Additionally teleport the Go2 to a random pose every few captures (beyond its random walk)",
)
parser.add_argument(
    "--go2-pose-every", type=int, default=10, help="With --randomize-go2-pose, teleport every N captures"
)
parser.add_argument("--test", action="store_true", help="Quick validation pass: 5 frames, asserts dataset was written")
args, _unknown = parser.parse_known_args()

if args.test:
    args.num_frames = 5

simulation_app = SimulationApp({"headless": True})

import carb
import omni.replicator.core as rep
import omni.timeline
from isaacsim.core.deprecation_manager import import_module
from isaacsim.core.experimental.utils.stage import define_prim
from isaacsim.core.rendering_manager import RenderingManager
from isaacsim.core.simulation_manager import SimulationManager
from isaacsim.core.simulation_manager.impl.isaac_events import IsaacEvents

import app_config as config
from controllers.registry import build_controller
from perception_dataset import randomizers
from perception_dataset.capture import DEFAULT_RESOLUTION, build_render_product, create_dataset_camera
from perception_dataset.preview import render_debug_previews
from perception_dataset.semantics import label_scene_objects
from perception_dataset.targets import get_target
from perception_dataset.video_export import export_mp4
from perception_dataset.yolo_export import export_dataset
from robots.go2.go2_robot import Go2Robot
from robots.go2.sensor_manager import CAMERA_LOCAL_ORIENTATION_WXYZ
from scenes.registry import get_scene

torch = import_module("torch")

STARTER_ROOT = os.path.dirname(os.path.abspath(__file__))
DEFAULT_DATASETS_ROOT = os.path.join(STARTER_ROOT, "datasets")


def _patch_replicator_np_writer() -> None:
    """Work around a numpy>=2 / Replicator core incompatibility: the pinned
    omni.replicator.core's write_np() unconditionally passes fix_imports to
    np.save(), a kwarg numpy dropped. Left unpatched, every
    bounding_box_2d_tight .npy write silently fails in the backend worker
    thread and the exported dataset ends up with zero boxes.
    """
    import io as _io

    import numpy as _np
    from omni.replicator.core.scripts import functional as _rep_functional
    from omni.replicator.core.scripts.backends import dispatcher as _rep_dispatcher
    from omni.replicator.core.scripts.functional import io_functions as _rep_io

    def _write_np_compat(path, data, backend_instance=None, allow_pickle=True, fix_imports=True):
        if backend_instance is None:
            backend_instance = _rep_io._get_disk_backend()
        if hasattr(data, "numpy"):
            data = data.numpy()
        buf = _io.BytesIO()
        _np.save(buf, data, allow_pickle=allow_pickle)
        backend_instance.write_blob(path, buf.getvalue())

    # BasicWriter calls this via `F.write_np` (F = the `functional` package),
    # which has its own imported name binding separate from io_functions.write_np
    # and backends.dispatcher.write_np -- all three must be patched.
    _rep_io.write_np = _write_np_compat
    _rep_dispatcher.write_np = _write_np_compat
    _rep_functional.write_np = _write_np_compat


def _resolve_output_dirs(args: argparse.Namespace, target) -> tuple[str, str]:
    """(out_dir, raw_dir). out_dir is resolved to absolute: Replicator's DiskBackend
    silently resolves a relative output_dir against its own default root
    (~/omni.replicator_out/) instead of the process cwd, which would desync it from this
    script's own os.path-based (cwd-relative) checks on raw_dir."""
    out_dir = os.path.abspath(args.out_dir or os.path.join(DEFAULT_DATASETS_ROOT, target.registry.name))
    raw_dir = os.path.join(out_dir, "_replicator_raw")
    return out_dir, raw_dir


def _setup_capture(go2, raw_dir: str):
    """Dataset camera + render product + attached Replicator BasicWriter (rgb + tight 2D
    boxes). Returns (camera_prim_path, render_product, writer)."""
    dataset_camera = create_dataset_camera(go2.controller.base_link_path)
    camera_prim_path = dataset_camera.paths[0]
    render_product = build_render_product(camera_prim_path, DEFAULT_RESOLUTION)

    print(">>> [gendata] setting up Replicator SDG (BasicWriter: rgb + bounding_box_2d_tight)", flush=True)
    _patch_replicator_np_writer()
    rep.orchestrator.set_capture_on_play(False)
    backend = rep.backends.get("DiskBackend")
    backend.initialize(output_dir=raw_dir)
    writer = rep.writers.get("BasicWriter")
    writer.initialize(backend=backend, rgb=True, bounding_box_2d_tight=True)
    writer.attach([render_product])
    return camera_prim_path, render_product, writer


def _wait_for_writes(raw_dir: str, num_frames: int, writer, render_product) -> list[str]:
    """rep.orchestrator.wait_until_complete() gives up after a fixed number of app-update
    attempts rather than actual elapsed time, so the disk backend's writer thread can still
    have frames in flight (esp. bounding_box_2d_tight .npy writes) when it returns -- poll
    for the remaining files instead of trusting it blindly. Returns the sorted list of
    rgb_*.png filenames actually written."""
    print(">>> [gendata] waiting for writes to finish", flush=True)
    rep.orchestrator.wait_until_complete()
    drain_deadline = time.monotonic() + 15.0
    while time.monotonic() < drain_deadline:
        written_so_far = sum(1 for f in os.listdir(raw_dir) if f.startswith("rgb_") and f.endswith(".png"))
        if written_so_far >= num_frames:
            break
        simulation_app.update()
        time.sleep(0.05)
    writer.detach()
    render_product.destroy()
    return sorted(f for f in os.listdir(raw_dir) if f.startswith("rgb_") and f.endswith(".png"))


def main() -> None:
    target = get_target(args.target)
    out_dir, raw_dir = _resolve_output_dirs(args, target)

    SimulationManager.set_backend(config.PHYSICS_BACKEND)
    SimulationManager.set_physics_sim_device(config.PHYSICS_DEVICE)
    SimulationManager.set_physics_dt(config.PHYSICS_DT)
    RenderingManager.set_dt(config.RENDERING_DT)

    print(f">>> [gendata] building scene {target.scene_name!r} for target {target.registry.name!r} "
          f"(controller={args.controller!r})", flush=True)
    define_prim("/World/PhysicsScene", "PhysicsScene")
    scene_info = get_scene(target.scene_name).build()

    print(">>> [gendata] spawning Go2Robot", flush=True)
    go2 = Go2Robot(position=scene_info.default_spawn_position)

    labeled = label_scene_objects(target.registry)
    print(f">>> [gendata] labeled {labeled}/{len(target.registry.prim_labels)} objects "
          f"across {len(target.registry.classes)} classes: {target.registry.classes}", flush=True)
    if labeled == 0:
        carb.log_warn("gendata: 0 objects labeled -- dataset.yaml classes will have no annotated boxes")

    camera_prim_path, render_product, writer = _setup_capture(go2, raw_dir)

    base_translations = randomizers.capture_base_translations(target.registry.prim_labels.keys())
    dome_light = randomizers.ensure_dome_light()

    base_command = torch.zeros(3, device=config.PHYSICS_DEVICE)

    def on_physics_step(dt: float, _context) -> None:
        go2.on_physics_step(dt, base_command)

    SimulationManager.register_callback(on_physics_step, IsaacEvents.POST_PHYSICS_STEP)

    driver = build_controller(
        args.controller,
        command_device=config.PHYSICS_DEVICE,
        go2_controller=go2.controller,
        bounds_half_extent=scene_info.bounds_half_extent,
        seed=args.seed,
    )

    omni.timeline.get_timeline_interface().play()
    simulation_app.update()

    print(">>> [gendata] letting the robot settle before capturing", flush=True)
    for _ in range(100):
        simulation_app.update()

    print(f">>> [gendata] capturing {args.num_frames} randomized frames", flush=True)
    for frame_idx in range(args.num_frames):
        if args.randomize_go2_pose and frame_idx % args.go2_pose_every == 0:
            randomizers.randomize_go2_pose(go2.controller, scene_info.bounds_half_extent, torch, config.PHYSICS_DEVICE)

        randomizers.randomize_registered_objects(target.registry.prim_labels.keys(), base_translations)
        randomizers.randomize_dome_light(dome_light)
        randomizers.randomize_camera_local_orientation(camera_prim_path, CAMERA_LOCAL_ORIENTATION_WXYZ)

        for _ in range(args.settle_steps):
            base_command[:] = driver.update(config.RENDERING_DT)
            simulation_app.update()

        rep.orchestrator.step()

        for _ in range(args.settle_steps):
            base_command[:] = driver.update(config.RENDERING_DT)
            simulation_app.update()

        if frame_idx % 10 == 0:
            print(f">>> [gendata] requested capture {frame_idx}/{args.num_frames}", flush=True)

    written = _wait_for_writes(raw_dir, args.num_frames, writer, render_product)
    print(f">>> [gendata] {len(written)}/{args.num_frames} requested captures actually written", flush=True)
    assert len(written) > 0, "expected at least one RGB frame to be written by the Replicator BasicWriter"

    print(">>> [gendata] exporting YOLO dataset", flush=True)
    summary = export_dataset(
        raw_dir=raw_dir,
        out_dir=out_dir,
        registry=target.registry,
        image_size=DEFAULT_RESOLUTION,
        train_split=args.train_split,
        seed=args.seed,
    )
    print(f">>> [gendata] dataset written to {out_dir}: {summary}", flush=True)
    if args.test:
        assert summary["num_frames"] == len(written)
        assert os.path.isfile(os.path.join(out_dir, "dataset.yaml"))

    if args.debug_preview_count > 0:
        num_previews = render_debug_previews(out_dir, target.registry, split="train", max_images=args.debug_preview_count)
        print(f">>> [gendata] wrote {num_previews} box-overlay previews to "
              f"{os.path.join(out_dir, '_debug_preview', 'train')} -- inspect these first", flush=True)

    if args.video:
        export_mp4(os.path.join(raw_dir, "rgb_*.png"), os.path.join(out_dir, "preview.mp4"))

    print(f">>> [gendata] DONE -- {out_dir}", flush=True)
    simulation_app.close()


if __name__ == "__main__":
    try:
        main()
    except Exception:
        import traceback

        traceback.print_exc()
        simulation_app.close()
        raise
