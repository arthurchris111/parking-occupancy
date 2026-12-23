"""Build the YOLO dataset for the space DETECTOR (finds spaces without a layout file).

Example:
    python -m scripts.prepare_yolo --pklot data/raw/PKLot/PKLot --acpds data/raw/ACPDS

Writes data/processed/yolo/{images,labels}/{train,val,test}/ and data.yaml.
"""

import argparse

from core.config import DATA_PROCESSED
from training.utils import setup_logging
from training.yolo_data import build


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--pklot", help="PKLot folder containing PUCPR, UFPR04, UFPR05")
    p.add_argument("--acpds", help="ACPDS folder containing annotations.json and images/")
    p.add_argument("--out", default=str(DATA_PROCESSED / "yolo"))
    p.add_argument("--pklot-every", type=int, default=10,
                   help="Keep 1 in N PKLot images (consecutive images are near-duplicates)")
    args = p.parse_args()
    if not (args.pklot or args.acpds):
        p.error("give --pklot and/or --acpds")

    setup_logging()
    stats = build(args.out, args.pklot, args.acpds, args.pklot_every)
    for split in stats.images:
        print(f"{split:5s} {stats.images[split]:5d} images  {stats.spaces[split]:7d} spaces")


if __name__ == "__main__":
    main()
