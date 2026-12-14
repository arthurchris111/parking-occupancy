"""PKLot dataset: read XML annotations and crop labelled parking spaces.

Expected layout after extracting the PKLot archive (folder names as in the archive):

    <root>/<LOT>/<Weather>/<YYYY-MM-DD>/<timestamp>.jpg
    <root>/<LOT>/<Weather>/<YYYY-MM-DD>/<timestamp>.xml

Each XML file contains one <space> per parking space:

    <space id="1" occupied="0">
      <rotatedRect> <center x=".." y=".."/> <size w=".." h=".."/> <angle d=".."/> </rotatedRect>
      <contour> <point x=".." y=".."/> ... </contour>
    </space>

Some spaces in the original dataset have no 'occupied' attribute; they are skipped.
"""

import logging
import xml.etree.ElementTree as ET
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from core.config import CLASS_NAMES
from core.extract import crop_space
from core.spaces import ParkingSpace
from training.manifest import CropRecord
from training.splits import Group, split_by_date, split_with_holdout_lot

log = logging.getLogger(__name__)


@dataclass
class AnnotatedSpace:
    id: int
    points: np.ndarray        # polygon (N, 2), float32
    occupied: bool | None     # None = label missing in the XML


@dataclass
class PKLotImage:
    image_path: Path
    xml_path: Path
    lot: str
    weather: str
    date: str


# ---------------------------------------------------------------- parsing

def parse_annotation(xml_path: str | Path) -> list[AnnotatedSpace]:
    """Parse one PKLot XML file. Raises ET.ParseError for corrupt files."""
    root = ET.parse(xml_path).getroot()
    spaces = []
    for el in root.iter("space"):
        points = _contour_points(el)
        if points is None:
            points = _rotated_rect_points(el)
        if points is None:
            continue
        occ = el.get("occupied")
        spaces.append(AnnotatedSpace(
            id=int(el.get("id", len(spaces) + 1)),
            points=points,
            occupied=None if occ is None else occ.strip() == "1",
        ))
    return spaces


def _contour_points(space_el: ET.Element) -> np.ndarray | None:
    contour = space_el.find("contour")
    if contour is None:
        return None
    pts = [(float(p.get("x")), float(p.get("y")))
           for p in contour if p.tag.lower() == "point"]
    return np.array(pts, dtype=np.float32) if len(pts) >= 3 else None


def _rotated_rect_points(space_el: ET.Element) -> np.ndarray | None:
    rect = space_el.find("rotatedRect")
    if rect is None:
        return None
    c, s, a = rect.find("center"), rect.find("size"), rect.find("angle")
    if c is None or s is None or a is None:
        return None
    box = ((float(c.get("x")), float(c.get("y"))),
           (float(s.get("w")), float(s.get("h"))),
           float(a.get("d")))
    return cv2.boxPoints(box).astype(np.float32)


# ---------------------------------------------------------------- discovery

def find_images(root: str | Path, image_step: int = 1) -> list[PKLotImage]:
    """Find every annotated image under root.

    image_step > 1 keeps every Nth image per day. Consecutive PKLot images are
    near-duplicates, so subsampling loses little information and saves disk/time.
    """
    root = Path(root)
    xml_files = sorted(root.rglob("*.xml"))
    if not xml_files:
        raise FileNotFoundError(f"No PKLot XML files found under {root}")

    images, per_day = [], Counter()
    for xml in xml_files:
        jpg = xml.with_suffix(".jpg")
        if not jpg.is_file():
            continue
        date_dir = xml.parent
        img = PKLotImage(jpg, xml, lot=date_dir.parent.parent.name,
                         weather=date_dir.parent.name.lower(), date=date_dir.name)
        key = (img.lot, img.weather, img.date)
        if per_day[key] % image_step == 0:
            images.append(img)
        per_day[key] += 1
    return images


# ---------------------------------------------------------------- dataset building

def assign_splits(images: list[PKLotImage], test_lot: str | None = None) -> dict[tuple[str, str], str]:
    sizes = Counter((im.lot, im.date) for im in images)
    groups = [Group(lot, date, n) for (lot, date), n in sizes.items()]
    if test_lot:
        return split_with_holdout_lot(groups, test_lot)
    return split_by_date(groups)


def crop_image(image: PKLotImage, split: str, out_dir: Path) -> tuple[list[CropRecord], str | None]:
    """Crop all labelled spaces of one image to out_dir/<split>/<class>/. Returns (records, error)."""
    try:
        spaces = parse_annotation(image.xml_path)
    except ET.ParseError as e:
        return [], f"{image.xml_path}: corrupt XML ({e})"

    frame = cv2.imread(str(image.image_path))
    if frame is None:
        return [], f"{image.image_path}: unreadable image"

    records = []
    for s in spaces:
        if s.occupied is None:
            continue
        crop = crop_space(frame, ParkingSpace(s.id, s.points.astype(np.int32)))
        if crop is None:
            continue
        label = int(s.occupied)
        path = out_dir / split / CLASS_NAMES[label] / f"{image.lot}_{image.image_path.stem}_{s.id:03d}.jpg"
        path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(path), crop)
        records.append(CropRecord(str(path), label, split, "pklot", image.lot, image.weather, image.date))
    return records, None


def build_dataset(
    root: str | Path,
    out_dir: str | Path,
    image_step: int = 1,
    test_lot: str | None = None,
    workers: int = 4,
) -> list[CropRecord]:
    """Find, split and crop the whole PKLot dataset. Returns one record per crop."""
    out_dir = Path(out_dir)
    images = find_images(root, image_step)
    assignment = assign_splits(images, test_lot)
    log.info("Found %d annotated images in %d lot/day groups", len(images), len(assignment))

    jobs = [(im, assignment[(im.lot, im.date)], out_dir) for im in images]
    records, errors = [], []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i, (recs, err) in enumerate(pool.map(_crop_job, jobs, chunksize=16), 1):
            records.extend(recs)
            if err:
                errors.append(err)
            if i % 500 == 0 or i == len(jobs):
                log.info("Processed %d/%d images (%d crops)", i, len(jobs), len(records))

    for err in errors:
        log.warning("Skipped %s", err)
    return records


def _crop_job(args: tuple[PKLotImage, str, Path]) -> tuple[list[CropRecord], str | None]:
    return crop_image(*args)
