# Prompt: generate YOLO object-detection training data with Omniverse Replicator

You are writing a new **standalone script** for an existing Isaac Sim 6.0 Python
project (the same one described in the reference files that follow this prompt).
The project already has a working Replicator synthetic-data-generation (SDG) demo
(`replicator_demo.py`, given in full below) that captures RGB frames from the
Go2 robot's own onboard camera while randomizing one object in the scene. Your
job is to extend that same pattern into a real YOLO training-data generator:
RGB images **plus YOLO-format bounding-box label files**, using the real objects
already placed in this project's two existing scenes (`RoomScene`, `GarageScene`)
as the detection targets -- not synthetic placeholder shapes.

## Your task

Deliver one new script, `yolo_dataset_gen.py`, that:

1. Builds one of the project's existing scenes (`--scene room|garage`, reusing
   `scenes/registry.py` exactly the way `main.py` does) and spawns a `Go2Robot`
   into it, reusing those components exactly like `replicator_demo.py` does --
   do not re-author scene geometry or robot spawning from scratch.
2. Applies USD `Semantics` class labels to the real furniture/prop prims already
   present in that scene (the exact prim-path -> class-name table is in
   `03_reference_scene_and_robot.md`) so Replicator's bounding-box annotator has
   something to report on. Do not invent new prims to detect -- label the ones
   that already exist.
3. Builds a render product off the Go2's own camera (same
   `go2.sensors.camera.paths[0]` pattern `replicator_demo.py` uses) and attaches
   both an RGB writer and a bounding-box annotator to it.
4. Drives the robot forward (or randomizes it / the scene, following
   `replicator_demo.py`'s obstacle-randomization pattern) between captures so
   successive frames see the labeled objects from different distances/angles.
5. For every captured frame, writes:
   - the RGB image, and
   - a YOLO-format label `.txt` file with the same basename: one line per visible
     object, `class_id x_center y_center width height`, all four geometry values
     normalized to `[0, 1]` by image width/height, `class_id` an integer index
     into a fixed class list (not the raw USD semantic string).
6. Writes the dataset to disk in the conventional YOLO layout:
   ```
   <out-dir>/
     images/train/*.png (or .jpg)
     labels/train/*.txt          <- same basename as the matching image
     classes.txt                  <- one class name per line, index = class_id
   ```
   (A `data.yaml` in the Ultralytics YOLO format -- `path`, `train`, `names` --
   is a reasonable addition but `classes.txt` + the two folders is the hard
   requirement.)
7. Supports `--num-frames` and `--out-dir` CLI args (same names/defaults style as
   `replicator_demo.py`), plus `--scene {room,garage}` to pick which existing
   scene to generate from.
8. Includes a `--test` mode, same as `replicator_demo.py`, that keeps
   `--num-frames` small and asserts on exit that: (a) the expected number of
   image files were written, (b) each has a matching non-empty-or-legitimately-
   empty label file, and (c) every label line's five values parse as expected
   and the four geometry values are in `[0, 1]`.

## Hard requirements

1. **Don't invent Replicator or Semantics API calls.** Only use the calls
   confirmed in `04_confirmed_api_surface.md` (checked directly against the
   installed package source, not general knowledge), or ones you already saw
   working in `replicator_demo.py` below. If you need something beyond what's
   confirmed there -- e.g. an extra bounding-box data field to filter on
   occlusion -- say explicitly in your answer that it needs verification
   against this project's installed `omni.replicator.core` before relying on
   it; don't silently guess a name and present it as fact.
2. **Label only real, already-placed objects.** Use the prim-path -> class-name
   table in `03_reference_scene_and_robot.md` verbatim. Do not add scene geometry,
   don't rename scene prims, and don't modify `scenes/room_scene.py` or
   `scenes/garage_scene.py` -- apply the semantic labels from your new script,
   after the scene is built, exactly the way `replicator_demo.py` grabs the
   obstacle prim by path after `RoomScene().build()` rather than editing
   `room_scene.py` itself.
3. **Reuse, don't re-derive.** Scene building, robot spawning, and the
   render-product/writer/backend wiring must follow the exact same calls
   `replicator_demo.py` already uses successfully in this project -- don't
   design a parallel SDG pipeline from first principles.
4. **Self-contained module.** All of this script's own tunables (class list,
   output paths, frame counts, randomization ranges) are module-level constants
   in `yolo_dataset_gen.py`, the same way `replicator_demo.py` keeps
   `OBSTACLE_PRIM_PATH` / `RANDOMIZE_XY_RANGE` local to itself rather than in
   `app_config.py`.
5. **Physically meaningful frames.** Don't just capture the robot standing
   still at the spawn point for every frame -- advance physics / drive the
   robot (or randomize prop positions, or both) between captures the same way
   `replicator_demo.py`'s randomization loop does, so the dataset has visual
   variety.
6. Note anywhere you're uncertain (an API's exact name/signature, whether a
   given object will actually be visible/large enough in frame to produce a
   sane bounding box, etc.) rather than asserting confidence you don't have.

## Output format

Give me:
1. The full contents of `yolo_dataset_gen.py`.
2. A one-paragraph description of the YOLO-format label writing you chose
   (in particular: how you convert the annotator's raw per-object output into
   normalized `class_id x_center y_center width height` lines), and any part of
   that conversion that depends on an API detail you flagged as needing
   verification in requirement 1.
