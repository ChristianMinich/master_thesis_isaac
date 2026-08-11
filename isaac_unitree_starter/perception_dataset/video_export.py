"""Optional MP4 preview of a captured frame sequence.

Not part of the Replicator/YOLO export path -- purely a convenience so a
human can quickly eyeball the Go2 camera trajectory from a dataset run.
Shells out to ffmpeg (no extra Python dependency beyond stdlib); silently
skipped with a warning if ffmpeg isn't on PATH, since video preview is
optional and must never fail dataset generation itself.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path


def export_mp4(frames_glob_pattern: str, out_path: str | Path, fps: int = 24) -> bool:
    """Encode a glob of numbered PNG frames (e.g. ".../rgb_*.png") into an MP4.

    Returns:
        True if the MP4 was written, False if skipped (ffmpeg unavailable) or failed.
    """
    if shutil.which("ffmpeg") is None:
        print(f">>> [video_export] ffmpeg not found on PATH; skipping MP4 preview at {out_path}", flush=True)
        return False

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg", "-y",
        "-framerate", str(fps),
        "-pattern_type", "glob", "-i", frames_glob_pattern,
        "-pix_fmt", "yuv420p",
        str(out_path),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        print(f">>> [video_export] ffmpeg failed (exit {result.returncode}): {result.stderr[-500:]}", flush=True)
        return False
    print(f">>> [video_export] wrote {out_path}", flush=True)
    return True


def concat_mp4s(mp4_paths: list[str | Path], out_path: str | Path) -> bool:
    """Concatenate several MP4s (e.g. one per generate_dataset_batch.py shard,
    each already produced by export_mp4) into one, in the given order.

    Returns:
        True if the MP4 was written, False if skipped (ffmpeg unavailable, or
        fewer than one input) or failed.
    """
    if shutil.which("ffmpeg") is None:
        print(f">>> [video_export] ffmpeg not found on PATH; skipping concatenated preview at {out_path}", flush=True)
        return False
    if not mp4_paths:
        print(">>> [video_export] no shard MP4s to concatenate; skipping", flush=True)
        return False

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    filelist_path = out_path.parent / f"{out_path.stem}_concat_list.txt"
    filelist_path.write_text("".join(f"file '{Path(p).resolve()}'\n" for p in mp4_paths))
    cmd = [
        "ffmpeg", "-y",
        "-f", "concat", "-safe", "0", "-i", str(filelist_path),
        "-c", "copy",
        str(out_path),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    filelist_path.unlink(missing_ok=True)
    if result.returncode != 0:
        print(f">>> [video_export] ffmpeg concat failed (exit {result.returncode}): {result.stderr[-500:]}", flush=True)
        return False
    print(f">>> [video_export] wrote {out_path}", flush=True)
    return True
