"""perception_dataset: synthetic vision dataset generation via Omniverse Replicator.

A general perception-data pipeline, not a one-off object detector: scene/object
semantics (targets/), camera capture (capture.py), domain randomization
(randomizers.py), and YOLO export (yolo_export.py) are separate modules so a
new detection target -- e.g. an industrial-inspection scene with pipe/crack/
corrosion classes -- only requires a new scene + ClassRegistry in targets/,
never a change to capture/annotation/export logic.

See generate_dataset.py (top-level) for the runnable entry point.
"""
