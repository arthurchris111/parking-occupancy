"""Convert PKLot into a YOLO oriented-bounding-box dataset for the bay detector.

Example (sparse, holding out a whole camera/lot for evaluation):
    python -m scripts.prepare_detection --root data/raw/PKLot/PKLot \
        --out data/processed/detection --image-step 2 --test-lot UFPR05

The result has data.yaml, images/{train,val,test}, labels/{train,val,test} and
manifest.csv. Training happens in notebooks/train_detector_colab.ipynb on a GPU.
"""

import argparse
import logging

from core.config import DATA_PROCESSED
from training.detection_dataset import build_detection_dataset
from training.utils import setup_logging

log = logging.getLogger("prepare_detection")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", required=True,
                   help="Folder containing the PKLot lot folders (PUCPR, UFPR04, UFPR05)")
    p.add_argument("--out", default=str(DATA_PROCESSED / "detection"),
                   help="Output YOLO-OBB dataset folder")
    p.add_argument("--image-step", type=int, default=1,
                   help="Keep every Nth image per day (reduces near-duplicates; 2-3 is a good GPU setting)")
    p.add_argument("--test-lot", default=None,
                   help="Hold out this whole lot/camera as the test split (e.g. UFPR05)")
    p.add_argument("--min-area", type=float, default=16.0,
                   help="Drop polygons smaller than this many square pixels")
    args = p.parse_args()

    if args.image_step < 1:
        p.error("--image-step must be at least 1")
    setup_logging()
    rows = build_detection_dataset(
        args.root, args.out, image_step=args.image_step,
        test_lot=args.test_lot, min_area=args.min_area,
    )
    log.info("Converted %d images -> %s", len(rows), args.out)
    for split in ("train", "val", "test"):
        split_rows = [r for r in rows if r["split"] == split]
        if split_rows:
            boxes = sum(r["n_boxes"] for r in split_rows)
            occ = sum(r["n_occupied"] for r in split_rows)
            lots = sorted({r["lot"] for r in split_rows})
            log.info("  %-5s %4d images, %5d boxes (%d occupied), lots=%s",
                     split, len(split_rows), boxes, occ, lots)


if __name__ == "__main__":
    main()
