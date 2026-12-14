"""CNRPark+EXT patches, used as an EXTERNAL test set (a different parking lot and cameras).

The patches archive comes with label files containing one line per patch:

    <relative/path/to/patch.jpg> <label>

where label 1 = occupied and 0 = free, and paths look like
    SUNNY/2015-11-12/camera1/S_2015-11-12_07.09_C01_184.jpg

Check the label file you downloaded matches this format before running.
"""

import logging
from pathlib import Path

from training.manifest import CropRecord

log = logging.getLogger(__name__)


def read_labels(labels_file: str | Path, patches_root: str | Path, split: str = "test") -> list[CropRecord]:
    """Turn a CNRPark+EXT label file into manifest records (crops are not copied)."""
    patches_root = Path(patches_root)
    records, missing = [], 0

    with open(labels_file, encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) != 2 or parts[1] not in {"0", "1"}:
                raise ValueError(f"{labels_file}:{line_no}: expected '<path> <0|1>', got '{line}'")

            rel, label = parts[0], int(parts[1])
            path = patches_root / rel
            if not path.is_file():
                missing += 1
                continue

            weather, date, camera = _path_info(rel)
            records.append(CropRecord(str(path), label, split, "cnrpark", camera, weather, date))

    if not records:
        raise FileNotFoundError(f"No patches from {labels_file} were found under {patches_root}")
    if missing:
        log.warning("%d listed patches were missing on disk", missing)
    return records


def _path_info(rel_path: str) -> tuple[str, str, str]:
    parts = Path(rel_path).parts
    weather = parts[0].lower() if len(parts) > 3 else "unknown"
    date = parts[1] if len(parts) > 3 else "unknown"
    camera = parts[2] if len(parts) > 3 else "unknown"
    return weather, date, camera
