# YOLO/Replicator ChatGPT prompt -- how to use this folder

This folder is the YOLO-training-data equivalent of `../new_scene_chatgpt_prompt.md`,
split into subfiles instead of one giant file because the reference material is
long (an existing working Replicator pipeline + the Scene interface + two scenes'
worth of object prim paths).

To use it: copy the contents of the following files, **in this order**, into one
ChatGPT message (concatenate them, in order, under one "you are writing a script
for..." framing -- do not paste them as separate messages, the model needs all of
it at once):

1. `01_task_prompt.md` -- the task, hard requirements, and output format.
2. `02_reference_replicator_pipeline.md` -- the project's existing, confirmed-working
   Replicator SDG pipeline (`replicator_demo.py`), which the new script must build on
   rather than reinvent.
3. `03_reference_scene_and_robot.md` -- the `Scene` interface, the Go2's camera
   sensor details, and the exact object prim paths in the two existing scenes that
   need semantic labels for bounding-box annotation.
4. `04_confirmed_api_surface.md` -- the Replicator/Semantics calls confirmed
   directly against the `omni.replicator.core` and `isaacsim.core.experimental.utils`
   packages actually installed in this project's Isaac Sim 6.0 (registry names,
   `get_data()` field names, the semantic-labeling helper), plus a note on the one
   thing that's genuinely unconfirmed (any bounding-box data field beyond the five
   checked) so the model doesn't silently invent one.

This prompt has **not** been executed yet -- no `yolo_dataset_gen.py` or similar
script exists in this project from it. It's a prompt to hand to ChatGPT (or to
execute directly, the same way `new_scene_chatgpt_prompt.md` was executed to
produce `scenes/garage_scene.py`), not a finished deliverable.
