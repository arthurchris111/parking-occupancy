"""Read frames from a recorded video with OpenCV, and cache dashboard uploads."""

import hashlib
import tempfile
from collections.abc import Iterator
from pathlib import Path

import cv2
import numpy as np

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}


def video_info(path: str) -> dict:
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise ValueError("Could not open video file.")
    info = {
        "fps": cap.get(cv2.CAP_PROP_FPS) or 0.0,
        "frame_count": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
        "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
    }
    cap.release()
    return info


def iter_frames(path: str, every_n_seconds: float = 1.0, max_frames: int | None = None
                ) -> Iterator[tuple[int, float, np.ndarray]]:
    """Yield (frame_index, timestamp_seconds, frame_bgr), sampling one frame every N seconds."""
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise ValueError("Could not open video file.")

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    step = max(int(round(fps * every_n_seconds)), 1)

    idx, yielded = 0, 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if idx % step == 0:
                yield idx, idx / fps, frame
                yielded += 1
                if max_frames is not None and yielded >= max_frames:
                    break
            idx += 1
    finally:
        cap.release()


def images_to_video(image_dir: str, out_path: str, fps: float = 2.0) -> int:
    """Join the images in a folder (sorted by name) into an MP4. Returns frames written.

    PKLot images are named by timestamp, so name order is time order.
    """
    paths = sorted(p for p in Path(image_dir).iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS)
    if not paths:
        raise ValueError(f"No images found in {image_dir}")

    first = cv2.imread(str(paths[0]))
    if first is None:
        raise ValueError(f"Could not read {paths[0]}")
    h, w = first.shape[:2]

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    written = 0
    try:
        for p in paths:
            frame = cv2.imread(str(p))
            if frame is None:
                continue
            if frame.shape[:2] != (h, w):
                frame = cv2.resize(frame, (w, h))
            writer.write(frame)
            written += 1
    finally:
        writer.release()
    return written

# ---------------------------------------------------------------------------
# Uploaded video handling for the dashboard
# ---------------------------------------------------------------------------
# Streamlit re-runs the whole script on every interaction (a slider nudge, a layout
# change, a tab switch). Writing the upload to a fresh tempfile on each run left one
# abandoned copy of the video per rerun; naming the file after its content means it is
# written once and every later rerun reuses it.

VIDEO_CACHE_DIR = Path(tempfile.gettempdir()) / "parking-occupancy-videos"

# Cached uploads are never needed again once a different video is on screen, but they are
# kept (a re-upload is instant) until the cache grows past this size; then the least
# recently used files are deleted. 2 GiB is a few long recordings.
VIDEO_CACHE_MAX_BYTES = 2 * 1024 ** 3


def content_id(raw: bytes) -> str:
    """Short, stable id for an uploaded file: the same bytes always give the same id."""
    return hashlib.sha1(raw).hexdigest()[:16]


def cache_upload(raw: bytes, filename: str, cache_dir: Path | None = None,
                max_bytes: int = VIDEO_CACHE_MAX_BYTES) -> Path:
    """Store an uploaded video under a content-addressed name and return its path.

    Safe to call on every rerun: the file is only written the first time. Old cached
    videos are removed (least recently used first) to keep the folder under max_bytes.
    """
    directory = Path(cache_dir) if cache_dir is not None else VIDEO_CACHE_DIR
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{content_id(raw)}{Path(filename).suffix.lower()}"
    if path.is_file():
        path.touch()               # remember it was used, so pruning keeps it longer
    else:
        path.write_bytes(raw)
        _prune_cache(directory, keep=path, max_bytes=max_bytes)
    return path


def _prune_cache(directory: Path, keep: Path, max_bytes: int) -> None:
    """Delete the oldest cached videos until the folder fits in max_bytes.

    Never deletes the file in use (keep). Files that cannot be deleted (for example one
    owned by another user in a shared /tmp) are skipped instead of failing the upload.
    """
    others = [p for p in directory.iterdir() if p.is_file() and p != keep]
    total = keep.stat().st_size + sum(p.stat().st_size for p in others)
    for path in sorted(others, key=lambda p: p.stat().st_mtime):
        if total <= max_bytes:
            break
        try:
            size = path.stat().st_size
            path.unlink()
            total -= size
        except OSError:
            continue


def analysis_signature(video_id: str, layout_label: str, model: str,
                       sample_every: float, n_spaces: int,
                       layout_hash: str = "") -> tuple:
    """Everything the stored video results depend on.

    If any of it changes, the results on screen belong to a different question and must
    be thrown away rather than shown beside the new settings. layout_hash covers the
    actual bay coordinates, because two custom layouts can share a name and bay count.
    """
    return (video_id, layout_label, model, float(sample_every), int(n_spaces),
            str(layout_hash))

