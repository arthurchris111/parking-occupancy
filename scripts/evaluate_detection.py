"""Evaluate a trained parking-bay detector on a held-out YOLO-OBB split.

Example (on Colab, after training in notebooks/train_detector_colab.ipynb):
    python -m scripts.evaluate_detection --weights models/parking_detector.pt \
        --data data/processed/detection --split test --imgsz 1024 --conf 0.25 \
        --out reports/detection_test

Writes <out>.json and <out>.md. The key numbers are precision/recall/F1 on bay
polygons, vacant/occupied class accuracy, and how far predicted totals and occupancy
percentages are from ground truth, broken down by lot/camera and weather.
"""

import argparse
import json
import logging
from pathlib import Path

from core.config import DATA_PROCESSED, REPORTS_DIR
from training.detection_eval import (DEFAULT_MATCH_IOU, format_detection_report,
                                     run_ultralytics_eval)
from training.utils import setup_logging

log = logging.getLogger("evaluate_detection")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--weights", required=True, help="Trained Ultralytics OBB checkpoint (.pt)")
    p.add_argument("--data", default=str(DATA_PROCESSED / "detection"),
                   help="Converted YOLO-OBB dataset folder (contains data.yaml + manifest.csv)")
    p.add_argument("--split", default="test", choices=["train", "val", "test"])
    p.add_argument("--imgsz", type=int, default=1024)
    p.add_argument("--conf", type=float, default=0.25)
    p.add_argument("--nms-iou", type=float, default=0.7)
    p.add_argument("--match-iou", type=float, default=DEFAULT_MATCH_IOU,
                   help="Polygon IoU needed to count a prediction as a true positive")
    p.add_argument("--device", default=None, help="cpu, 0, ... (default: Ultralytics auto)")
    p.add_argument("--limit", type=int, default=None, help="Evaluate only the first N images (debug)")
    p.add_argument("--out", default=str(REPORTS_DIR / "detection_test"),
                   help="Output prefix for .json and .md reports")
    args = p.parse_args()

    setup_logging()
    report = run_ultralytics_eval(
        args.weights, args.data, split=args.split, imgsz=args.imgsz, conf=args.conf,
        nms_iou=args.nms_iou, match_iou=args.match_iou, device=args.device, limit=args.limit,
    )
    text = format_detection_report(report)
    print(text)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    out.with_suffix(".md").write_text("# " + text + "\n", encoding="utf-8")
    log.info("Reports -> %s.json and %s.md", out, out)


if __name__ == "__main__":
    main()
