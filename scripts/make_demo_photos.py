"""Copy a varied set of PKLot photos into data/samples/ for the dashboard's "Demo photo" list.

For every camera position and every weather type it picks one quiet and one busy photo,
taken only from TEST days, so the demo never shows a photo the model was trained on.
File names read  <camera>_<weather>_<quiet|busy>_<occupied>of<total>.jpg

Example:
    python -m scripts.make_demo_photos
"""

import argparse
import csv
import random
import shutil
from pathlib import Path

from core.config import DATA_PROCESSED, DATA_RAW, RANDOM_SEED, ROOT
from scripts.make_layout_refs import layout_for
from training.pklot import parse_annotation

QUIET_MAX, BUSY_MIN = 0.35, 0.65  # share of spaces occupied


def camera_name(lot: str, day: str) -> str:
    """Short camera-position name used in the file name, e.g. 'ufpr04-jan'."""
    if lot != "UFPR04":
        return lot.lower()
    return {"ufpr04.json": "ufpr04-dec", "ufpr04_dec28.json": "ufpr04-dec28",
            "ufpr04_jan2013.json": "ufpr04-jan"}[layout_for(lot, day)]


def test_days(manifest: Path) -> set[tuple[str, str]]:
    with open(manifest, newline="") as f:
        return {(r["lot"], r["date"]) for r in csv.DictReader(f) if r["split"] == "test" and r["source"] == "pklot"}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--pklot", default=DATA_RAW / "PKLot" / "PKLot", type=Path)
    p.add_argument("--manifest", default=DATA_PROCESSED / "pklot" / "manifest.csv", type=Path)
    p.add_argument("--out", default=ROOT / "data" / "samples", type=Path)
    args = p.parse_args()

    allowed = test_days(args.manifest)
    rng = random.Random(RANDOM_SEED)
    pools: dict[tuple[str, str, str], list[tuple[Path, int, int]]] = {}
    for xml in sorted(args.pklot.glob("*/*/*/*.xml")):
        lot, weather, day = xml.parts[-4], xml.parts[-3].lower(), xml.parent.name
        if (lot, day) not in allowed or not xml.with_suffix(".jpg").exists():
            continue
        labels = [s.occupied for s in parse_annotation(xml) if s.occupied is not None]
        if not labels:
            continue
        share = sum(labels) / len(labels)
        level = "quiet" if share <= QUIET_MAX else "busy" if share >= BUSY_MIN else None
        if level:
            pools.setdefault((camera_name(lot, day), weather, level), []).append((xml, sum(labels), len(labels)))

    args.out.mkdir(parents=True, exist_ok=True)
    for old in args.out.glob("*.jpg"):
        old.unlink()
    for (camera, weather, level), items in sorted(pools.items()):
        xml, occ, total = rng.choice(items)
        dest = args.out / f"{camera}_{weather}_{level}_{occ}of{total}.jpg"
        shutil.copy(xml.with_suffix(".jpg"), dest)
        print(dest.name)


if __name__ == "__main__":
    main()
