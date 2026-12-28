"""Turn PKLot annotations into a YOLO oriented-bounding-box (OBB) dataset.

Classification crops answer "occupied or vacant?" only after something else has
already located the bays. This module builds training data for a detector that finds
the bays itself, on whatever camera view the photo shows.

Output layout (standard Ultralytics OBB format):

    <out>/
      data.yaml
      manifest.csv
      summary.json
      images/{train,val,test}/<name>.jpg
      labels/{train,val,test}/<name>.txt

Each label row is:

    <class> <x1> <y1> <x2> <y2> <x3> <y3> <x4> <y4>

with coordinates normalised to 0..1 and corners in clockwise order. Classes follow
core.config: 0 = vacant, 1 = occupied. Images are hard-linked when possible so the
converted dataset does not double disk usage.

Splits are reused from training.splits: whole acquisition days (never single crops),
and with test_lot set, one entire parking lot/camera is held out for test.
"""

import csv
import json
import logging
import os
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

import cv2
import numpy as np

from core.config import OCCUPIED, VACANT
from core.extract import _order_quad
from training.pklot import PKLotImage, assign_splits, find_images, parse_annotation

log = logging.getLogger(__name__)

IMAGES_DIR = "images"
LABELS_DIR = "labels"
SPLITS = ("train", "val", "test")
MIN_QUAD_AREA = 16.0  # pixels^2; drops degenerate/corrupt tiny polygons


def quad_points(points: np.ndarray) -> np.ndarray | None:
    """Return four corners in clockwise order, or None if the polygon is unusable."""
    pts = np.asarray(points, dtype=np.float32)
    if pts.ndim != 2 or pts.shape[1] != 2 or len(pts) < 3:
        return None
    if not np.isfinite(pts).all():
        return None
    if len(pts) == 4:
        return _order_quad(pts)
    # PKLot should have 4 corners; fall back to the minimum rotated rectangle if not.
    rect = cv2.minAreaRect(pts)
    if rect[1][0] <= 0 or rect[1][1] <= 0:
        return None
    return _order_quad(cv2.boxPoints(rect))


def obb_label_lines(spaces, width: int, height: int,
                    min_area: float = MIN_QUAD_AREA) -> tuple[list[str], int]:
    """Convert parsed PKLot spaces to YOLO-OBB text rows.

    Returns (lines, skipped) where skipped counts spaces without a label or with a
    degenerate polygon. Coordinates are clipped to the image and normalised.
    """
    if width <= 0 or height <= 0:
        raise ValueError("Image width and height must be positive.")
    lines: list[str] = []
    skipped = 0
    for space in spaces:
        if space.occupied is None:
            skipped += 1
            continue
        quad = quad_points(space.points)
        if quad is None:
            skipped += 1
            continue
        quad = quad.copy()
        quad[:, 0] = np.clip(quad[:, 0], 0.0, float(width))
        quad[:, 1] = np.clip(quad[:, 1], 0.0, float(height))
        if abs(float(cv2.contourArea(quad))) < min_area:
            skipped += 1
            continue
        coords = " ".join(f"{x / width:.6f} {y / height:.6f}" for x, y in quad)
        cls = OCCUPIED if space.occupied else VACANT
        lines.append(f"{cls} {coords}")
    return lines, skipped


def data_yaml_text(out_dir: Path) -> str:
    """The data.yaml expected by Ultralytics for this converted dataset."""
    out_dir = Path(out_dir).resolve()
    return (
        f"path: {out_dir}\n"
        f"train: {IMAGES_DIR}/train\n"
        f"val: {IMAGES_DIR}/val\n"
        f"test: {IMAGES_DIR}/test\n"
        "names:\n"
        "  0: vacant\n"
        "  1: occupied\n"
    )


def _link_or_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(src, dst)          # hard link: no extra disk space on the same filesystem
    except OSError:
        shutil.copy2(src, dst)     # fallback when src/dst are on different drives


def _safe_stem(image: PKLotImage) -> str:
    raw = f"{image.lot}_{image.weather}_{image.date}_{image.image_path.stem}"
    return "".join(ch if ch.isalnum() or ch in "-_." else "_" for ch in raw)


def _read_size(path: Path) -> tuple[int, int] | None:
    frame = cv2.imread(str(path))
    if frame is None:
        return None
    return int(frame.shape[1]), int(frame.shape[0])


def build_detection_dataset(
    root: str | Path,
    out_dir: str | Path,
    image_step: int = 1,
    test_lot: str | None = None,
    min_area: float = MIN_QUAD_AREA,
) -> list[dict]:
    """Convert every usable PKLot image under root into a YOLO-OBB dataset.

    Returns the manifest rows (one per converted image). Existing images/, labels/
    and metadata files inside out_dir are replaced, so rerunning is idempotent.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for sub in (IMAGES_DIR, LABELS_DIR):
        target = out / sub
        if target.exists():
            shutil.rmtree(target)
        for split in SPLITS:
            (target / split).mkdir(parents=True, exist_ok=True)

    images = find_images(root, image_step)
    if not images:
        raise ValueError(f"No images with XML annotations found under {root}")
    assignment = assign_splits(images, test_lot)
    log.info("Found %d annotated images; converting %d split(s)", len(images),
             len(set(assignment.values())))

    rows: list[dict] = []
    seen_names: set[str] = set()
    for i, image in enumerate(images, 1):
        split = assignment.get((image.lot, image.date))
        if split not in SPLITS:
            raise ValueError(f"No split assigned for {image.lot}/{image.date}")
        try:
            spaces = parse_annotation(image.xml_path)
        except ET.ParseError as e:
            log.warning("Skipping %s: corrupt XML (%s)", image.xml_path, e)
            continue
        size = _read_size(image.image_path)
        if size is None:
            log.warning("Skipping %s: unreadable image", image.image_path)
            continue
        width, height = size
        lines, skipped = obb_label_lines(spaces, width, height, min_area=min_area)
        if not lines:
            log.warning("Skipping %s: no valid labelled spaces", image.image_path)
            continue

        stem = _safe_stem(image)
        if stem in seen_names:
            # Extremely unlikely (same lot/weather/date/timestamp twice); keep both.
            j = 2
            while f"{stem}_{j}" in seen_names:
                j += 1
            stem = f"{stem}_{j}"
        seen_names.add(stem)

        img_dst = out / IMAGES_DIR / split / f"{stem}{image.image_path.suffix.lower()}"
        lbl_dst = out / LABELS_DIR / split / f"{stem}.txt"
        _link_or_copy(image.image_path, img_dst)
        lbl_dst.write_text("\n".join(lines) + "\n", encoding="utf-8")

        n_occ = sum(1 for line in lines if line.startswith(f"{OCCUPIED} "))
        n_vac = len(lines) - n_occ
        rows.append({
            "image": f"{IMAGES_DIR}/{split}/{img_dst.name}",
            "label": f"{LABELS_DIR}/{split}/{lbl_dst.name}",
            "split": split,
            "lot": image.lot,
            "weather": image.weather,
            "date": image.date,
            "n_boxes": len(lines),
            "n_vacant": n_vac,
            "n_occupied": n_occ,
            "n_skipped": skipped,
            "width": width,
            "height": height,
        })
        if i % 500 == 0 or i == len(images):
            log.info("Processed %d/%d images (%d converted)", i, len(images), len(rows))

    if not rows:
        raise ValueError("No images could be converted (check annotations and labels).")

    manifest = out / "manifest.csv"
    with open(manifest, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    (out / "data.yaml").write_text(data_yaml_text(out), encoding="utf-8")
    (out / "summary.json").write_text(json.dumps(summarize_rows(rows), indent=2), encoding="utf-8")
    return rows


def summarize_rows(rows: list[dict]) -> dict:
    """Counts per split and per (split, lot), useful to sanity-check before training."""
    summary: dict = {"total_images": len(rows), "total_boxes": 0, "splits": {}}
    for row in rows:
        split = row["split"]
        entry = summary["splits"].setdefault(split, {
            "images": 0, "boxes": 0, "vacant": 0, "occupied": 0, "lots": {},
        })
        entry["images"] += 1
        entry["boxes"] += int(row["n_boxes"])
        entry["vacant"] += int(row["n_vacant"])
        entry["occupied"] += int(row["n_occupied"])
        lot_entry = entry["lots"].setdefault(row["lot"], {"images": 0, "boxes": 0})
        lot_entry["images"] += 1
        lot_entry["boxes"] += int(row["n_boxes"])
        summary["total_boxes"] += int(row["n_boxes"])
    return summary


def load_manifest(path: str | Path) -> list[dict]:
    """Read manifest.csv written by build_detection_dataset()."""
    with open(path, "r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        for key in ("n_boxes", "n_vacant", "n_occupied", "n_skipped", "width", "height"):
            row[key] = int(row[key])
    return rows
