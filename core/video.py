"""Read frames from a recorded video with OpenCV."""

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
