"""Register CNRPark+EXT patches as an external test set (crops are not copied).

Example:
    python -m scripts.prepare_cnrpark \
        --labels data/raw/CNRPark-EXT/LABELS/all.txt \
        --patches data/raw/CNRPark-EXT/PATCHES
"""

import argparse
import logging

from core.config import DATA_PROCESSED
from training.cnrpark import read_labels
from training.manifest import summarize, write_manifest
from training.utils import setup_logging

log = logging.getLogger("prepare_cnrpark")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--labels", required=True, help="CNRPark+EXT label file ('<path> <0|1>' per line)")
    p.add_argument("--patches", required=True, help="Folder the label-file paths are relative to")
    p.add_argument("--out", default=str(DATA_PROCESSED / "cnrpark" / "manifest.csv"))
    args = p.parse_args()

    setup_logging()
    records = read_labels(args.labels, args.patches, split="test")
    write_manifest(records, args.out)
    log.info("Wrote %d records -> %s %s", len(records), args.out, summarize(records))


if __name__ == "__main__":
    main()
