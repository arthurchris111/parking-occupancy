"""Build a YOLO dataset so a detector can FIND parking spaces by itself.

The classifiers (cnn, mobilenet_v3) need a layout file that says where each space is.
The detector instead looks at the whole photo and outputs every space it can see,
each with a class: 0 = empty, 1 = occupied (same convention as the classifiers).

Format: YOLO "oriented bounding box" (OBB). Parking spaces are usually tilted in the
picture, so each label is the 4 corners of a rotated rectangle, normalised to 0..1:
    <class> x1 y1 x2 y2 x3 y3 x4 y4

Sources:
  - PKLot (3 side-angle CCTV views). Uses the SAME date split as the classifiers,
    so the detector is never trained on a day the classifiers were tested on.
  - ACPDS (tens of different car parks, photographed from a 12 m pole). Its official
    split puts different car parks in train/val/test, so its test set measures how well
    the detector works on car parks it has never seen.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from training.pklot import PKLotImage, assign_splits, find_images, parse_annotation

log = logging.getLogger(__name__)

CLASS_NAMES = ["empty", "occupied"]
SPLITS = ("train", "val", "test")
CLASSIFIER_IMAGE_STEP = 3  # the classifiers' dataset used every 3rd image; reuse its split


@dataclass
class Stats:
    images: dict[str, int] = field(default_factory=lambda: dict.fromkeys(SPLITS, 0))
    spaces: dict[str, int] = field(default_factory=lambda: dict.fromkeys(SPLITS, 0))


def obb_line(cls: int, points: np.ndarray, width: int, height: int) -> str | None:
    """Turn any polygon into a YOLO OBB label line (4 corners of its tightest rotated box)."""
    if len(points) < 3:
        return None
    rect = cv2.minAreaRect(points.astype(np.float32))
    if min(rect[1]) < 2:  # degenerate (almost zero width) -> skip
        return None
    corners = cv2.boxPoints(rect)
    corners[:, 0] = np.clip(corners[:, 0] / width, 0, 1)
    corners[:, 1] = np.clip(corners[:, 1] / height, 0, 1)
    return f"{cls} " + " ".join(f"{v:.6f}" for v in corners.reshape(-1))


def _write(out: Path, split: str, name: str, image: np.ndarray, lines: list[str], stats: Stats,
           repeat: int = 1) -> None:
    """Save the image + label file. repeat > 1 adds extra copies (to up-weight small datasets)."""
    for r in range(repeat):
        stem = name if r == 0 else f"{name}_r{r}"
        cv2.imwrite(str(out / "images" / split / f"{stem}.jpg"), image, [cv2.IMWRITE_JPEG_QUALITY, 92])
        (out / "labels" / split / f"{stem}.txt").write_text("\n".join(lines) + "\n")
        stats.images[split] += 1
        stats.spaces[split] += len(lines)


def _resize(image: np.ndarray, max_side: int) -> np.ndarray:
    h, w = image.shape[:2]
    scale = max_side / max(h, w)
    return cv2.resize(image, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA) if scale < 1 else image


def add_pklot(root: str | Path, out: Path, stats: Stats, every: int = 10) -> None:
    """Add PKLot images. every=10 keeps 1 in 10 of the classifier images (they are near-duplicates)."""
    images = find_images(root, CLASSIFIER_IMAGE_STEP)
    split_of = assign_splits(images)  # identical to the classifiers' split
    for i, im in enumerate(images):
        if i % every:
            continue
        split = split_of[(im.lot, im.date)]
        frame = cv2.imread(str(im.image_path))
        if frame is None:
            continue
        h, w = frame.shape[:2]
        lines = [line for s in parse_annotation(im.xml_path) if s.occupied is not None
                 if (line := obb_line(int(s.occupied), s.points, w, h))]
        if lines:
            _write(out, split, f"pklot_{im.lot}_{im.image_path.stem}", frame, lines, stats)
    log.info("PKLot done: %s images so far", stats.images)


def add_acpds(root: str | Path, out: Path, stats: Stats, max_side: int = 1600, train_repeat: int = 3) -> None:
    """Add ACPDS. Its images are 4000x3000, so they are shrunk to max_side for faster training."""
    root = Path(root)
    ann = json.loads((root / "annotations.json").read_text())
    for src_split, split in (("train", "train"), ("valid", "val"), ("test", "test")):
        a = ann[src_split]
        for fname, rois, occ in zip(a["file_names"], a["rois_list"], a["occupancy_list"]):
            frame = cv2.imread(str(root / "images" / fname))
            if frame is None:
                continue
            frame = _resize(frame, max_side)
            h, w = frame.shape[:2]
            # ACPDS corners are already normalised (0..1); convert to pixels of the resized image
            lines = [line for roi, o in zip(rois, occ)
                     if (line := obb_line(int(o), np.array(roi) * [w - 1, h - 1], w, h))]
            if lines:
                _write(out, split, f"acpds_{Path(fname).stem}", frame, lines, stats,
                       repeat=train_repeat if split == "train" else 1)
    log.info("ACPDS done: %s images so far", stats.images)


def write_yaml(out: Path, name: str, val: str = "images/val", test: str = "images/test") -> Path:
    path = out / name
    path.write_text(
        f"path: {out.resolve()}\ntrain: images/train\nval: {val}\ntest: {test}\n"
        "names:\n" + "".join(f"  {i}: {n}\n" for i, n in enumerate(CLASS_NAMES))
    )
    return path


def build(out_dir: str | Path, pklot_root: str | Path | None, acpds_root: str | Path | None,
          pklot_every: int = 10) -> Stats:
    out = Path(out_dir)
    for kind in ("images", "labels"):
        for split in SPLITS:
            (out / kind / split).mkdir(parents=True, exist_ok=True)
    stats = Stats()
    if pklot_root:
        add_pklot(pklot_root, out, stats, pklot_every)
    if acpds_root:
        add_acpds(acpds_root, out, stats)
    write_yaml(out, "data.yaml")
    (out / "summary.json").write_text(json.dumps({"images": stats.images, "spaces": stats.spaces}, indent=2))
    return stats
