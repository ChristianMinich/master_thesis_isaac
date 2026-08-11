"""Unit tests for perception_dataset/yolo_export.py.

Unlike every other test_*.py in this directory, this one does NOT launch
SimulationApp -- yolo_export.py is pure Python (numpy + stdlib), so it's
tested directly against synthetic Replicator BasicWriter-shaped fixture
files (rgb_*.png + bounding_box_2d_tight_*.npy/.json), the same way it
will be exercised on real generate_dataset.py output.

Runnable with a plain interpreter, no Isaac Sim required:
    python3 test_yolo_export.py
"""

from __future__ import annotations

import json
import shutil
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

from perception_dataset.class_registry import ClassRegistry
from perception_dataset.preview import render_debug_previews
from perception_dataset.yolo_export import export_dataset

BBOX_DTYPE = np.dtype(
    [
        ("semanticId", np.uint32),
        ("x_min", np.int32),
        ("y_min", np.int32),
        ("x_max", np.int32),
        ("y_max", np.int32),
        ("occlusionRatio", np.float32),
    ]
)

REGISTRY = ClassRegistry(
    name="go2_room",
    classes=["chair", "table", "obstacle_box"],
    prim_labels={"/World/Room/ChairA1": "chair", "/World/Room/TableA": "table"},
)


def _write_frame(raw_dir: Path, frame_id: str, boxes: list[tuple[int, int, int, int, int]], labels: dict) -> None:
    Image.new("RGB", (640, 640), color=(10, 20, 30)).save(raw_dir / f"rgb_{frame_id}.png")
    if boxes:
        arr = np.array([(sid, xmin, ymin, xmax, ymax, 0.0) for sid, xmin, ymin, xmax, ymax in boxes], dtype=BBOX_DTYPE)
        np.save(raw_dir / f"bounding_box_2d_tight_{frame_id}.npy", arr)
    (raw_dir / f"bounding_box_2d_tight_labels_{frame_id}.json").write_text(json.dumps(labels))


def _make_fixture(raw_dir: Path, num_frames: int = 10) -> None:
    raw_dir.mkdir(parents=True, exist_ok=True)
    labels = {"0": {"class": "BACKGROUND"}, "1": {"class": "chair"}, "2": {"class": "table"}}
    for i in range(num_frames):
        frame_id = f"{i:04d}"
        boxes = [(1, 100, 100, 300, 300), (2, 400, 400, 600, 600)]
        _write_frame(raw_dir, frame_id, boxes, labels)


def test_export_dataset_basic() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        raw_dir = Path(tmp) / "raw"
        out_dir = Path(tmp) / "out"
        _make_fixture(raw_dir, num_frames=10)

        summary = export_dataset(raw_dir, out_dir, REGISTRY, image_size=(640, 640), train_split=0.8, seed=42)

        assert summary["num_frames"] == 10
        assert summary["num_train"] + summary["num_val"] == 10
        assert summary["num_train"] == 8 and summary["num_val"] == 2
        assert summary["num_boxes"] == 20  # 2 boxes/frame * 10 frames

        train_images = sorted((out_dir / "images" / "train").glob("*.png"))
        train_labels = sorted((out_dir / "labels" / "train").glob("*.txt"))
        assert len(train_images) == 8
        assert len(train_labels) == 8

        one_label = train_labels[0].read_text().strip().splitlines()
        assert len(one_label) == 2
        for line in one_label:
            class_id, cx, cy, w, h = line.split()
            assert int(class_id) in (0, 1)  # chair=0, table=1
            for v in (cx, cy, w, h):
                assert 0.0 <= float(v) <= 1.0

        yaml_text = (out_dir / "dataset.yaml").read_text()
        assert "nc: 3" in yaml_text
        assert "0: chair" in yaml_text
        assert "train: images/train" in yaml_text
        assert "val: images/val" in yaml_text
    print(">>> [test] test_export_dataset_basic PASS", flush=True)


def test_unlabeled_class_and_background_are_dropped() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        raw_dir = Path(tmp) / "raw"
        out_dir = Path(tmp) / "out"
        raw_dir.mkdir(parents=True)
        labels = {"0": {"class": "BACKGROUND"}, "1": {"class": "chair"}, "5": {"class": "unmapped_thing"}}
        boxes = [(0, 0, 0, 640, 640), (1, 10, 10, 20, 20), (5, 50, 50, 60, 60)]
        _write_frame(raw_dir, "0000", boxes, labels)

        summary = export_dataset(raw_dir, out_dir, REGISTRY, image_size=(640, 640), train_split=1.0, seed=0)
        assert summary["num_boxes"] == 1  # only the "chair" box survives; BACKGROUND + unmapped are dropped
    print(">>> [test] test_unlabeled_class_and_background_are_dropped PASS", flush=True)


def test_degenerate_and_clipped_boxes_are_dropped() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        raw_dir = Path(tmp) / "raw"
        out_dir = Path(tmp) / "out"
        raw_dir.mkdir(parents=True)
        labels = {"1": {"class": "chair"}}
        # zero-area box, and a box fully outside the 640x640 frame -- both must be dropped.
        boxes = [(1, 100, 100, 100, 100), (1, 700, 700, 800, 800)]
        _write_frame(raw_dir, "0000", boxes, labels)

        summary = export_dataset(raw_dir, out_dir, REGISTRY, image_size=(640, 640), train_split=1.0, seed=0)
        assert summary["num_boxes"] == 0
    print(">>> [test] test_degenerate_and_clipped_boxes_are_dropped PASS", flush=True)


def test_frame_with_no_boxes_file_still_exports_image() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        raw_dir = Path(tmp) / "raw"
        out_dir = Path(tmp) / "out"
        raw_dir.mkdir(parents=True)
        Image.new("RGB", (640, 640)).save(raw_dir / "rgb_0000.png")  # no matching .npy/.json at all

        summary = export_dataset(raw_dir, out_dir, REGISTRY, image_size=(640, 640), train_split=1.0, seed=0)
        assert summary["num_frames"] == 1
        assert summary["num_boxes"] == 0
        assert (out_dir / "images" / "train" / "0000.png").exists()
        assert (out_dir / "labels" / "train" / "0000.txt").read_text() == ""
    print(">>> [test] test_frame_with_no_boxes_file_still_exports_image PASS", flush=True)


def test_render_debug_previews_draws_a_box_and_changes_pixels() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        raw_dir = Path(tmp) / "raw"
        out_dir = Path(tmp) / "out"
        _make_fixture(raw_dir, num_frames=3)
        export_dataset(raw_dir, out_dir, REGISTRY, image_size=(640, 640), train_split=1.0, seed=0)

        written = render_debug_previews(out_dir, REGISTRY, split="train", max_images=2)
        assert written == 2

        preview_files = sorted((out_dir / "_debug_preview" / "train").glob("*.png"))
        assert len(preview_files) == 2

        original = np.array(Image.open(sorted((out_dir / "images" / "train").glob("*.png"))[0]))
        preview = np.array(Image.open(preview_files[0]))
        assert original.shape == preview.shape
        assert not np.array_equal(original, preview)  # boxes were actually drawn, not a plain copy
    print(">>> [test] test_render_debug_previews_draws_a_box_and_changes_pixels PASS", flush=True)


def test_no_frames_raises() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        raw_dir = Path(tmp) / "raw"
        raw_dir.mkdir(parents=True)
        try:
            export_dataset(raw_dir, Path(tmp) / "out", REGISTRY)
        except RuntimeError:
            pass
        else:
            raise AssertionError("expected RuntimeError for an empty raw_dir")
    print(">>> [test] test_no_frames_raises PASS", flush=True)


def main() -> None:
    test_export_dataset_basic()
    test_unlabeled_class_and_background_are_dropped()
    test_degenerate_and_clipped_boxes_are_dropped()
    test_frame_with_no_boxes_file_still_exports_image()
    test_render_debug_previews_draws_a_box_and_changes_pixels()
    test_no_frames_raises()
    print(">>> [test] ALL YOLO EXPORT TESTS PASSED", flush=True)


if __name__ == "__main__":
    main()
