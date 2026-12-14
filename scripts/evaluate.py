"""Evaluate one or more trained models on the held-out test set and compare them.

Examples:
    python -m scripts.evaluate models/cnn.pt models/mobilenet_v3.pt
    python -m scripts.evaluate models/mobilenet_v3.pt --manifest data/processed/cnrpark/manifest.csv

Writes reports/<model>_<split>_report.json and a confusion-matrix PNG for each model.
"""

import argparse
import logging

from core.config import DATA_PROCESSED
from training.evaluation import comparison_table, evaluate_checkpoint, save_report
from training.metrics import format_report
from training.utils import resolve_device, setup_logging

log = logging.getLogger("evaluate")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("checkpoints", nargs="+", help="One or more .pt files")
    p.add_argument("--manifest", default=str(DATA_PROCESSED / "pklot" / "manifest.csv"))
    p.add_argument("--split", default="test")
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--device", default=None)
    args = p.parse_args()

    setup_logging()
    device = resolve_device(args.device)
    reports = []
    for ckpt in args.checkpoints:
        report = evaluate_checkpoint(ckpt, args.manifest, args.split, args.batch_size,
                                     args.num_workers, device, args.limit)
        path = save_report(report)
        print(f"\n=== {report['model']} ({report['arch']}) on '{args.split}' ===")
        print(format_report(report))
        print(f"Time per crop (incl. loading): {report['ms_per_crop']:.2f} ms on {device}")
        log.info("Report -> %s", path)
        reports.append(report)

    if len(reports) > 1:
        print("\n=== Comparison ===")
        print(comparison_table(reports))


if __name__ == "__main__":
    main()
