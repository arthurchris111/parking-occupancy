"""The manifest is a CSV listing every crop: where it is, its label and its split.

Paths in the manifest are stored relative to the manifest file, so the whole
data/ folder can be moved (e.g. to Google Drive for Colab) without breaking it.
"""

import csv
import os
from collections import Counter
from dataclasses import asdict, dataclass, fields
from pathlib import Path

from core.config import CLASS_NAMES


@dataclass
class CropRecord:
    path: str      # relative to the manifest file (or absolute)
    label: int     # 0 = vacant, 1 = occupied
    split: str     # train / val / test
    source: str    # pklot / cnrpark
    lot: str       # parking lot or camera
    weather: str   # sunny / cloudy / rainy / ...
    date: str      # acquisition date (YYYY-MM-DD)


FIELDNAMES = [f.name for f in fields(CropRecord)]


def write_manifest(records: list[CropRecord], manifest_path: str | Path) -> None:
    manifest_path = Path(manifest_path)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    base = manifest_path.parent.resolve()
    with open(manifest_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        writer.writeheader()
        for r in records:
            row = asdict(r)
            row["path"] = os.path.relpath(Path(r.path).resolve(), base)
            writer.writerow(row)


def read_manifest(manifest_path: str | Path, split: str | None = None) -> list[CropRecord]:
    """Read records (optionally only one split) with paths resolved to absolute."""
    manifest_path = Path(manifest_path)
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}")
    base = manifest_path.parent.resolve()

    records = []
    with open(manifest_path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if split is not None and row["split"] != split:
                continue
            row["label"] = int(row["label"])
            row["path"] = str((base / row["path"]).resolve())
            records.append(CropRecord(**row))
    return records


def summarize(records: list[CropRecord]) -> dict:
    """Counts per split and class: needed for the report and to spot class imbalance."""
    counts = Counter((r.split, r.label) for r in records)
    splits = sorted({r.split for r in records})
    return {
        s: {name: counts[(s, i)] for i, name in enumerate(CLASS_NAMES)} | {
            "total": sum(counts[(s, i)] for i in range(len(CLASS_NAMES)))
        }
        for s in splits
    }
