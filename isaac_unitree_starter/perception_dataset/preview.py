"""Draws exported YOLO boxes back onto a sample of images, for visual sanity-checking.

Pure Python (PIL + stdlib only) -- reads exactly what yolo_export.py wrote
(images/<split>/*.png + labels/<split>/*.txt), so it doubles as a check that
the box math and class ids in yolo_export.py are actually correct, not just
that the export ran without raising.
"""

from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw

from perception_dataset.class_registry import ClassRegistry

# A small fixed, high-contrast palette; cycles if there are more classes than colors.
_PALETTE = [
    (255, 64, 64), (64, 200, 255), (255, 200, 0), (100, 255, 100),
    (200, 100, 255), (255, 140, 0), (0, 220, 180), (255, 105, 180),
]


def render_debug_previews(out_dir: str | Path, registry: ClassRegistry, split: str = "train", max_images: int = 20) -> int:
    """Overlay each image's YOLO boxes (with class name) and save under out_dir/_debug_preview/<split>/.

    Returns:
        Number of preview images written.
    """
    out_dir = Path(out_dir)
    images_dir = out_dir / "images" / split
    labels_dir = out_dir / "labels" / split
    preview_dir = out_dir / "_debug_preview" / split
    preview_dir.mkdir(parents=True, exist_ok=True)

    written = 0
    for image_path in sorted(images_dir.glob("*.png"))[:max_images]:
        image = Image.open(image_path).convert("RGB")
        draw = ImageDraw.Draw(image)
        img_w, img_h = image.size

        label_path = labels_dir / f"{image_path.stem}.txt"
        if label_path.exists():
            for line in label_path.read_text().splitlines():
                if not line.strip():
                    continue
                class_id_str, cx, cy, bw, bh = line.split()
                class_id = int(class_id_str)
                cx, cy = float(cx) * img_w, float(cy) * img_h
                bw, bh = float(bw) * img_w, float(bh) * img_h
                x0, y0, x1, y1 = cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2
                color = _PALETTE[class_id % len(_PALETTE)]
                label = registry.classes[class_id] if 0 <= class_id < len(registry.classes) else str(class_id)
                draw.rectangle([x0, y0, x1, y1], outline=color, width=3)
                draw.text((x0 + 2, max(0, y0 - 12)), label, fill=color)

        image.save(preview_dir / image_path.name)
        written += 1
    return written
