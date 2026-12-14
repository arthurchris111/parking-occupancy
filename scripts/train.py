"""Train the baseline CNN or MobileNetV3.

Examples:
    python -m scripts.train --arch cnn
    python -m scripts.train --arch mobilenet_v3 --freeze-epochs 3 --epochs 12

    # Quick check on a laptop CPU with a small subset
    python -m scripts.train --arch cnn --epochs 2 --limit-train 2000 --limit-val 500
"""

import argparse

from core.config import ARCHITECTURES, DATA_PROCESSED
from training.trainer import TrainConfig, fit
from training.utils import resolve_device, setup_logging


def main() -> None:
    d = TrainConfig.__dataclass_fields__
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--arch", required=True, choices=ARCHITECTURES)
    p.add_argument("--manifest", default=str(DATA_PROCESSED / "pklot" / "manifest.csv"))
    p.add_argument("--epochs", type=int, default=d["epochs"].default)
    p.add_argument("--batch-size", type=int, default=d["batch_size"].default)
    p.add_argument("--lr", type=float, default=d["lr"].default)
    p.add_argument("--weight-decay", type=float, default=d["weight_decay"].default)
    p.add_argument("--freeze-epochs", type=int, default=d["freeze_epochs"].default,
                   help="MobileNetV3: epochs with frozen backbone before fine-tuning (0 = fine-tune from start)")
    p.add_argument("--patience", type=int, default=d["patience"].default)
    p.add_argument("--balanced-loss", action="store_true", help="Weight loss by inverse class frequency")
    p.add_argument("--limit-train", type=int, default=None)
    p.add_argument("--limit-val", type=int, default=None)
    p.add_argument("--num-workers", type=int, default=d["num_workers"].default)
    p.add_argument("--device", default=None, help="cpu / cuda / mps (auto-detected by default)")
    p.add_argument("--run-name", default=None, help="Output name (default: the architecture name)")
    args = p.parse_args()

    setup_logging()
    fit(TrainConfig(
        arch=args.arch, manifest=args.manifest, epochs=args.epochs, batch_size=args.batch_size,
        lr=args.lr, weight_decay=args.weight_decay, freeze_epochs=args.freeze_epochs,
        patience=args.patience, balanced_loss=args.balanced_loss,
        limit_train=args.limit_train, limit_val=args.limit_val,
        num_workers=args.num_workers, device=resolve_device(args.device), run_name=args.run_name,
    ))


if __name__ == "__main__":
    main()
