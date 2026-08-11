"""Converts Omniverse Replicator BasicWriter output (RGB + tight 2D bounding
boxes) into an Ultralytics-YOLO-ready object-detection dataset.

Pure Python (numpy + stdlib only) -- no Isaac Sim import -- so unlike every
other module in this package, this one can be unit-tested on any machine
without a running SimulationApp (see test_yolo_export.py).
"""

from __future__ import annotations

import json
import random
import shutil
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from perception_dataset.class_registry import ClassRegistry

RGB_GLOB = "rgb_*.png"
BBOX_SUFFIX = "bounding_box_2d_tight"

# Field-name aliases, to tolerate minor Isaac Sim/Replicator version differences
# in the BasicWriter's structured bounding-box array dtype.
_SEMANTIC_ID_FIELDS = ("semanticId", "semantic_id", "semanticID")
_X_MIN_FIELDS = ("x_min", "xmin")
_Y_MIN_FIELDS = ("y_min", "ymin")
_X_MAX_FIELDS = ("x_max", "xmax")
_Y_MAX_FIELDS = ("y_max", "ymax")


@dataclass
class YoloBox:
    class_id: int
    x_center: float
    y_center: float
    width: float
    height: float

    def to_line(self) -> str:
        return f"{self.class_id} {self.x_center:.6f} {self.y_center:.6f} {self.width:.6f} {self.height:.6f}"


def _field(dtype_names: tuple, candidates: tuple[str, ...]) -> str:
    for name in candidates:
        if name in dtype_names:
            return name
    raise KeyError(f"none of {candidates} found in bounding box array fields {dtype_names}")


def _discover_frame_ids(raw_dir: Path) -> list[str]:
    return [rgb_path.stem[len("rgb_"):] for rgb_path in sorted(raw_dir.glob(RGB_GLOB))]


def _load_labels(raw_dir: Path, frame_id: str) -> dict[str, str]:
    """semantic id (str) -> class name, from the BasicWriter labels JSON for one frame."""
    labels_path = raw_dir / f"{BBOX_SUFFIX}_labels_{frame_id}.json"
    if not labels_path.exists():
        return {}
    raw = json.loads(labels_path.read_text())
    labels: dict[str, str] = {}
    for semantic_id, value in raw.items():
        class_name = value.get("class") if isinstance(value, dict) else value
        if class_name:
            labels[str(semantic_id)] = class_name
    return labels


def _boxes_for_frame(
    raw_dir: Path, frame_id: str, registry: ClassRegistry, image_size: tuple[int, int]
) -> list[YoloBox]:
    npy_path = raw_dir / f"{BBOX_SUFFIX}_{frame_id}.npy"
    if not npy_path.exists():
        return []
    data = np.load(npy_path)
    if data.size == 0:
        return []
    names = data.dtype.names or ()
    sem_field = _field(names, _SEMANTIC_ID_FIELDS)
    xmin_field = _field(names, _X_MIN_FIELDS)
    ymin_field = _field(names, _Y_MIN_FIELDS)
    xmax_field = _field(names, _X_MAX_FIELDS)
    ymax_field = _field(names, _Y_MAX_FIELDS)

    labels = _load_labels(raw_dir, frame_id)
    img_w, img_h = image_size

    boxes: list[YoloBox] = []
    for row in data:
        class_name = labels.get(str(int(row[sem_field])))
        if class_name is None or class_name not in registry.classes:
            continue  # background / unlabeled / a class this target doesn't track

        x_min, x_max = sorted((float(row[xmin_field]), float(row[xmax_field])))
        y_min, y_max = sorted((float(row[ymin_field]), float(row[ymax_field])))
        x_min, x_max = max(0.0, x_min), min(float(img_w), x_max)
        y_min, y_max = max(0.0, y_min), min(float(img_h), y_max)
        width, height = x_max - x_min, y_max - y_min
        if width <= 0 or height <= 0:
            continue  # fully clipped / degenerate box

        boxes.append(
            YoloBox(
                class_id=registry.class_id(class_name),
                x_center=(x_min + x_max) / 2.0 / img_w,
                y_center=(y_min + y_max) / 2.0 / img_h,
                width=width / img_w,
                height=height / img_h,
            )
        )
    return boxes


def _split_frame_ids(frame_ids: list[str], train_split: float, seed: int) -> tuple[list[str], list[str]]:
    shuffled = list(frame_ids)
    random.Random(seed).shuffle(shuffled)
    n_train = max(1, round(len(shuffled) * train_split))
    if len(shuffled) > 1:
        n_train = min(n_train, len(shuffled) - 1)
    else:
        n_train = len(shuffled)
    return shuffled[:n_train], shuffled[n_train:]


def export_dataset(
    raw_dir: str | Path,
    out_dir: str | Path,
    registry: ClassRegistry,
    image_size: tuple[int, int] = (640, 640),
    train_split: float = 0.85,
    seed: int = 0,
) -> dict:
    """Convert staged Replicator BasicWriter output into a YOLO dataset.

    Layout written under out_dir: images/{train,val}/*.png, labels/{train,val}/*.txt
    (YOLO box format, one class_id + normalized cx cy w h per line), dataset.yaml.

    Returns:
        Summary dict: {"num_frames", "num_train", "num_val", "num_boxes"}.
    """
    raw_dir = Path(raw_dir)
    out_dir = Path(out_dir)
    frame_ids = _discover_frame_ids(raw_dir)
    if not frame_ids:
        raise RuntimeError(f"export_dataset: no {RGB_GLOB} frames found under {raw_dir}")

    train_ids, val_ids = _split_frame_ids(frame_ids, train_split, seed)

    for split_name in ("train", "val"):
        (out_dir / "images" / split_name).mkdir(parents=True, exist_ok=True)
        (out_dir / "labels" / split_name).mkdir(parents=True, exist_ok=True)

    num_boxes = 0
    for split_name, ids in (("train", train_ids), ("val", val_ids)):
        for frame_id in ids:
            shutil.copyfile(raw_dir / f"rgb_{frame_id}.png", out_dir / "images" / split_name / f"{frame_id}.png")

            boxes = _boxes_for_frame(raw_dir, frame_id, registry, image_size)
            num_boxes += len(boxes)
            label_text = "\n".join(box.to_line() for box in boxes)
            (out_dir / "labels" / split_name / f"{frame_id}.txt").write_text(
                label_text + ("\n" if boxes else "")
            )

    write_dataset_yaml(out_dir, registry.classes)

    return {"num_frames": len(frame_ids), "num_train": len(train_ids), "num_val": len(val_ids), "num_boxes": num_boxes}


def write_dataset_yaml(out_dir: Path, classes: list[str]) -> None:
    """Write a dataset.yaml in Ultralytics YOLO's expected format.

    Shared with perception_dataset/merge_dataset.py, which writes one for a
    merged set of shards whose combined class list isn't any single target's
    ClassRegistry.
    """
    lines = [
        f"path: {out_dir.resolve()}",
        "train: images/train",
        "val: images/val",
        f"nc: {len(classes)}",
        "names:",
    ]
    lines += [f"  {i}: {name}" for i, name in enumerate(classes)]
    (out_dir / "dataset.yaml").write_text("\n".join(lines) + "\n")
