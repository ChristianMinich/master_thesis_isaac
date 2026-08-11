"""Merges independently-generated YOLO dataset shards (each written by one
generate_dataset.py run, possibly against a different --target and therefore
a different per-target class list) into a single combined dataset.

Pure Python (stdlib + shutil only) -- no Isaac Sim import -- like
yolo_export.py, so it's usable from generate_dataset_batch.py's orchestrator
process, which never creates a SimulationApp (see that file's docstring).
"""

from __future__ import annotations

import shutil
from pathlib import Path

from perception_dataset.yolo_export import write_dataset_yaml

IMAGE_SUFFIX = ".png"


def _read_dataset_yaml_classes(dataset_yaml_path: Path) -> list[str]:
    """Parse the ordered `names:` class list out of a dataset.yaml written by
    perception_dataset.yolo_export.write_dataset_yaml.

    Hand-rolled rather than a PyYAML dependency: the format is fixed and
    self-authored (one `  <id>: <name>` line per class), so a full YAML
    parser would be pure overhead for reading our own output back.
    """
    classes: dict[int, str] = {}
    in_names = False
    for line in dataset_yaml_path.read_text().splitlines():
        if line.strip() == "names:":
            in_names = True
            continue
        if not in_names:
            continue
        stripped = line.strip()
        if not stripped or ":" not in stripped:
            break
        idx_str, name = stripped.split(":", 1)
        classes[int(idx_str.strip())] = name.strip()
    return [classes[i] for i in sorted(classes)]


def merge_datasets(shard_dirs: list[Path | str], out_dir: Path | str) -> dict:
    """Combine shard dataset dirs (each with images/{train,val}, labels/{train,val},
    and dataset.yaml, as written by perception_dataset.yolo_export.export_dataset)
    into one dataset under out_dir.

    Class ids differ across shards whose targets declare different classes;
    this builds one global, first-seen-order class union across all shards
    and remaps every label line's class id from its shard-local id to the
    global id.

    Returns:
        Summary dict: {"num_frames", "num_train", "num_val", "num_boxes", "classes"}.
    """
    out_dir = Path(out_dir)
    for split in ("train", "val"):
        (out_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (out_dir / "labels" / split).mkdir(parents=True, exist_ok=True)

    global_classes: list[str] = []
    global_index: dict[str, int] = {}

    def _global_id(name: str) -> int:
        if name not in global_index:
            global_index[name] = len(global_classes)
            global_classes.append(name)
        return global_index[name]

    counters = {"train": 0, "val": 0}
    num_boxes = 0

    for shard_dir in shard_dirs:
        shard_dir = Path(shard_dir)
        dataset_yaml = shard_dir / "dataset.yaml"
        if not dataset_yaml.exists():
            raise RuntimeError(f"merge_datasets: no dataset.yaml under shard {shard_dir}")
        shard_classes = _read_dataset_yaml_classes(dataset_yaml)
        remap = {shard_id: _global_id(name) for shard_id, name in enumerate(shard_classes)}

        for split in ("train", "val"):
            image_dir = shard_dir / "images" / split
            if not image_dir.is_dir():
                continue
            label_dir = shard_dir / "labels" / split
            for image_path in sorted(image_dir.iterdir()):
                if image_path.suffix.lower() != IMAGE_SUFFIX:
                    continue
                new_id = f"{counters[split]:06d}"
                counters[split] += 1
                shutil.copyfile(image_path, out_dir / "images" / split / f"{new_id}{IMAGE_SUFFIX}")

                label_path = label_dir / f"{image_path.stem}.txt"
                out_label_path = out_dir / "labels" / split / f"{new_id}.txt"
                if not label_path.exists():
                    out_label_path.write_text("")
                    continue

                remapped_lines = []
                for line in label_path.read_text().splitlines():
                    if not line.strip():
                        continue
                    parts = line.split()
                    parts[0] = str(remap[int(parts[0])])
                    remapped_lines.append(" ".join(parts))
                    num_boxes += 1
                out_label_path.write_text("\n".join(remapped_lines) + ("\n" if remapped_lines else ""))

    write_dataset_yaml(out_dir, global_classes)

    return {
        "num_frames": counters["train"] + counters["val"],
        "num_train": counters["train"],
        "num_val": counters["val"],
        "num_boxes": num_boxes,
        "classes": global_classes,
    }
