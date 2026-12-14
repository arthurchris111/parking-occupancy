"""Training loop for both architectures.

Baseline CNN:   trained from scratch for all epochs.
MobileNetV3:    transfer learning in two stages (proposal §3.4.2):
                  1. backbone frozen, only the new final layer trains (`freeze_epochs`)
                  2. backbone unfrozen, whole network fine-tuned at a lower learning rate
The checkpoint with the best validation macro-F1 is kept (early stopping on `patience`).
"""

import logging
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
import torch.nn as nn

from core.config import CLASS_NAMES, MODELS_DIR, RANDOM_SEED, REPORTS_DIR
from core.models import build_model, count_parameters, save_checkpoint, set_backbone_trainable
from training.dataset import load_records, make_loader
from training.engine import EpochResult, run_epoch
from training.utils import set_seed, write_json

log = logging.getLogger(__name__)


@dataclass
class TrainConfig:
    arch: str
    manifest: str
    epochs: int = 15
    batch_size: int = 64
    lr: float = 1e-3
    weight_decay: float = 1e-4
    freeze_epochs: int = 3          # MobileNetV3 only
    fine_tune_lr_factor: float = 0.1
    patience: int = 4
    balanced_loss: bool = False     # weight the loss by inverse class frequency
    limit_train: int | None = None  # subsample for quick experiments
    limit_val: int | None = None
    num_workers: int = 2
    device: str = "cpu"
    seed: int = RANDOM_SEED
    run_name: str | None = None

    @property
    def name(self) -> str:
        return self.run_name or self.arch

    @property
    def checkpoint_path(self) -> Path:
        return MODELS_DIR / f"{self.name}.pt"

    @property
    def history_path(self) -> Path:
        return REPORTS_DIR / f"{self.name}_history.json"


def fit(cfg: TrainConfig) -> dict:
    """Train, keep the best checkpoint, and return the training history."""
    set_seed(cfg.seed)

    train_records = load_records(cfg.manifest, "train", cfg.limit_train, cfg.seed)
    val_records = load_records(cfg.manifest, "val", cfg.limit_val, cfg.seed)
    train_loader = make_loader(train_records, cfg.batch_size, train=True, num_workers=cfg.num_workers)
    val_loader = make_loader(val_records, cfg.batch_size, train=False, num_workers=cfg.num_workers)

    class_counts = train_loader.dataset.class_counts()
    log.info("Train: %d crops %s | Val: %d crops", len(train_records),
             dict(zip(CLASS_NAMES, class_counts)), len(val_records))

    model = build_model(cfg.arch, pretrained=cfg.arch == "mobilenet_v3").to(cfg.device)
    log.info("Model %s: %s parameters", cfg.arch, f"{count_parameters(model):,}")

    # Cross-entropy is the standard loss for classification: it is small when the model gives
    # a high score to the correct class. "Balanced" gives the rarer class a bigger weight.
    criterion = nn.CrossEntropyLoss(weight=_class_weights(class_counts, cfg) if cfg.balanced_loss else None)
    staged = cfg.arch == "mobilenet_v3" and cfg.freeze_epochs > 0
    if staged:
        set_backbone_trainable(model, False)
    optimizer = _make_optimizer(model, cfg.lr, cfg.weight_decay)

    # One epoch = the model sees every training crop once.
    # stale = how many epochs in a row the validation score has NOT improved.
    history, best_f1, best_epoch, stale = [], -1.0, 0, 0
    for epoch in range(1, cfg.epochs + 1):
        # Transfer learning stage 2: after the new last layer has learned for a few epochs,
        # let the whole network adjust, using a 10x smaller learning rate so the pretrained
        # knowledge is refined rather than overwritten.
        if staged and epoch == cfg.freeze_epochs + 1:
            log.info("Unfreezing backbone for fine-tuning")
            set_backbone_trainable(model, True)
            optimizer = _make_optimizer(model, cfg.lr * cfg.fine_tune_lr_factor, cfg.weight_decay)
            stale = 0

        train_res = run_epoch(model, train_loader, criterion, cfg.device, optimizer)  # learn
        val_res = run_epoch(model, val_loader, criterion, cfg.device)                 # check on unseen data
        row = _history_row(epoch, train_res, val_res)
        history.append(row)
        _log_epoch(row)

        # Keep only the best model so far, judged on VALIDATION data (never test data).
        if row["val_macro_f1"] > best_f1:
            best_f1, best_epoch, stale = row["val_macro_f1"], epoch, 0
            save_checkpoint(model, cfg.arch, cfg.checkpoint_path, {
                "epoch": epoch,
                "val_report": val_res.report,
                "config": asdict(cfg),
            })
            log.info("Saved best model -> %s", cfg.checkpoint_path)
        else:
            # Early stopping: if validation has not improved for `patience` epochs, the model
            # has probably started memorising the training data (overfitting), so stop.
            stale += 1
            still_frozen = staged and epoch <= cfg.freeze_epochs
            if stale >= cfg.patience and not still_frozen:
                log.info("Early stopping: no improvement for %d epochs", cfg.patience)
                break

    result = {"config": asdict(cfg), "best_epoch": best_epoch, "best_val_macro_f1": best_f1, "history": history}
    write_json(result, cfg.history_path)
    log.info("Best epoch %d (val macro-F1 %.4f). History -> %s", best_epoch, best_f1, cfg.history_path)
    return result


def _make_optimizer(model: nn.Module, lr: float, weight_decay: float) -> torch.optim.Optimizer:
    params = [p for p in model.parameters() if p.requires_grad]
    return torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)


def _class_weights(counts: list[int], cfg: TrainConfig) -> torch.Tensor:
    total = sum(counts)
    weights = [total / (len(counts) * c) if c else 0.0 for c in counts]
    return torch.tensor(weights, dtype=torch.float32, device=cfg.device)


def _history_row(epoch: int, train: EpochResult, val: EpochResult) -> dict:
    tr, va = train.report, val.report
    return {
        "epoch": epoch,
        "train_loss": train.loss, "train_acc": tr["accuracy"],
        "val_loss": val.loss, "val_acc": va["accuracy"],
        "val_precision": va["precision"], "val_recall": va["recall"],
        "val_f1": va["f1"], "val_macro_f1": va["macro_f1"],
        "epoch_seconds": train.seconds + val.seconds,
    }


def _log_epoch(r: dict) -> None:
    log.info("Epoch %2d | train loss %.4f acc %.4f | val loss %.4f acc %.4f F1 %.4f | %.0fs",
             r["epoch"], r["train_loss"], r["train_acc"], r["val_loss"], r["val_acc"],
             r["val_macro_f1"], r["epoch_seconds"])
