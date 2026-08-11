## Confirmed Replicator / Semantics API surface

Everything below was checked directly against the `omni.replicator.core` and
`isaacsim.core.experimental.utils` packages actually installed in this
project's Isaac Sim 6.0 (`omni.replicator.core-1.13.25+110.1.1`), not guessed
from general Omniverse knowledge -- source locations are given so you can
re-verify if the installed version differs. Use these; don't invent
alternatives.

### Already confirmed working in this project (`replicator_demo.py`)

- `rep.orchestrator.set_capture_on_play(False)`
- `rep.create.render_product(prim_path: str, resolution: tuple[int, int], name=..., force_new=True)`
- `rep.backends.get("DiskBackend")` + `backend.initialize(output_dir=...)`
- `rep.writers.get("BasicWriter")` + `writer.initialize(backend=..., rgb=True)` + `writer.attach([render_product])`
- `rep.orchestrator.step()` (sync) to request one capture
- `rep.orchestrator.wait_until_complete()`
- `writer.detach()`, `render_product.destroy()`

### Confirmed for this task (bounding boxes + semantic labels), from the installed package source

**Semantic labeling of an already-existing prim** -- `isaacsim/core/experimental/utils/impl/semantics.py`
(imported as `isaacsim.core.experimental.utils.semantics`, a sibling of the
`isaacsim.core.experimental.utils.stage` module this project already imports
`define_prim` from):

```python
import isaacsim.core.experimental.utils.semantics as semantics_utils

semantics_utils.add_labels("/World/Room/TableA", labels=["table"], taxonomy="class")
```

`taxonomy="class"` is the default and is what the bounding-box annotator's
`idToLabels` output keys its label dicts by (see below) -- use `"class"`, don't
invent a different taxonomy name.

**Bounding-box annotator** -- registry names confirmed in
`omni/replicator/core/tests/test_annotator_registry.py`:

```python
bbox2d = rep.annotators.get("bounding_box_2d_tight")   # or "bounding_box_2d_loose"
bbox2d.attach(render_product)
...
bbox_data = bbox2d.get_data()
```

`"bounding_box_2d_tight"` (tight to visible/unoccluded pixels) and
`"bounding_box_2d_loose"` (full projected extent, ignoring occlusion) both
exist; `_fast` variants of each also exist. Prefer `bounding_box_2d_tight` for
YOLO training data (it reflects what's actually visible in frame).

**`get_data()` return shape** -- confirmed in
`omni/replicator/core/tests/test_modify.py` (search `idToLabels`,
`bbox["x_min"]`):

```python
bbox_data = bbox2d.get_data()
# bbox_data["data"] is a numpy structured array; each row has (at least)
# fields: "semanticId" (int), "x_min", "y_min", "x_max", "y_max" (pixel-space,
# image origin top-left, NOT normalized -- you must divide by the render
# product's width/height yourself for YOLO's normalized format).
# bbox_data["info"]["idToLabels"] maps str(semanticId) -> {"class": "<label>"}
for row in bbox_data["data"]:
    label = bbox_data["info"]["idToLabels"][str(row["semanticId"])]["class"]
    x_min, y_min, x_max, y_max = row["x_min"], row["y_min"], row["x_max"], row["y_max"]
```

An unlabeled prim (or the ground/walls, which this prompt says not to label)
simply won't produce a row -- you don't need to filter those out yourself,
only prims with a "class" semantic label appear in `idToLabels`/`data` at all.

### Converting to YOLO format (your responsibility, not a confirmed built-in)

There is no confirmed built-in that emits YOLO's normalized
`class_id x_center y_center width height` `.txt` format directly -- `BasicWriter`
writes its own JSON/`.npy` bounding-box format, not YOLO's. Your script must do
this conversion itself, per row of `bbox_data["data"]`, using the render
product's known width/height (e.g. 640x480, same constants
`replicator_demo.py`/`sensor_manager.py` already use):

```
x_center = (x_min + x_max) / 2 / image_width
y_center = (y_min + y_max) / 2 / image_height
width    = (x_max - x_min) / image_width
height   = (y_max - y_min) / image_height
class_id = your_fixed_class_list.index(label)
```

This conversion itself is straightforward arithmetic, not an uncertain API --
no verification flag needed here. What *would* need a verification note if you
add it: any extra `bbox_data["data"]` field beyond the five confirmed above
(e.g. an occlusion-ratio field) that you rely on to filter/skip boxes -- that
wasn't independently confirmed in the excerpts above.
