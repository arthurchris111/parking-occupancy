"""Crop PKLot into labelled parking-space images and write a manifest.

Examples:
    # Standard split (every lot in train/val/test, split by date)
    python -m scripts.prepare_pklot --root data/raw/PKLot/PKLot --image-step 3

    # Cross-lot generalisation test: never train on UFPR05
    python -m scripts.prepare_pklot --root data/raw/PKLot/PKLot --test-lot UFPR05 \
        --out data/processed/pklot_holdout_UFPR05
"""

import argparse
import logging
import os

from core.config import DATA_PROCESSED
from training.manifest import summarize, write_manifest
from training.pklot import build_dataset
from training.utils import setup_logging, write_json

log = logging.getLogger("prepare_pklot")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", required=True, help="Folder containing the PKLot lot folders (PUCPR, UFPR04, UFPR05)")
    p.add_argument("--out", default=str(DATA_PROCESSED / "pklot"), help="Output folder for crops and manifest")
    p.add_argument("--image-step", type=int, default=1, help="Keep every Nth image per day (reduces near-duplicates)")
    p.add_argument("--test-lot", default=None, help="Hold out this whole lot as the test set")
    p.add_argument("--workers", type=int, default=max(os.cpu_count() // 2, 1))
    args = p.parse_args()

    setup_logging()
    records = build_dataset(args.root, args.out, args.image_step, args.test_lot, args.workers)
    manifest = f"{args.out}/manifest.csv"
    write_manifest(records, manifest)

    summary = summarize(records)
    write_json(summary, f"{args.out}/summary.json")
    log.info("Wrote %d crops. Manifest -> %s", len(records), manifest)
    for split, counts in summary.items():
        log.info("  %-5s %s", split, counts)


if __name__ == "__main__":
    main()
