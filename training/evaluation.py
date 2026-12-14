"""Evaluate trained checkpoints on a held-out split (proposal §9.2 and §9.4)."""

import logging
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # no display needed (works in Colab and on servers)
import matplotlib.pyplot as plt
import torch.nn as nn

from core.config import CLASS_NAMES, REPORTS_DIR
from core.models import count_parameters, load_checkpoint
from training.dataset import load_records, make_loader
from training.engine import run_epoch
from training.manifest import CropRecord
from training.metrics import classification_report
from training.utils import write_json

log = logging.getLogger(__name__)


def evaluate_checkpoint(
    checkpoint: str | Path,
    manifest: str | Path,
    split: str = "test",
    batch_size: int = 128,
    num_workers: int = 2,
    device: str = "cpu",
    limit: int | None = None,
) -> dict:
    """Return a full report: overall metrics, per-condition breakdown and timing."""
    model, meta = load_checkpoint(checkpoint, device)
    records = load_records(str(manifest), split, limit)
    loader = make_loader(records, batch_size, train=False, num_workers=num_workers)

    result = run_epoch(model, loader, nn.CrossEntropyLoss(), device)
    report = result.report
    report.update({
        "model": Path(checkpoint).stem,
        "arch": meta["arch"],
        "parameters": count_parameters(model),
        "split": split,
        "manifest": str(manifest),
        "device": device,
        "ms_per_crop": result.ms_per_sample,
        "by_weather": _breakdown(records, result.y_pred, "weather"),
        "by_lot": _breakdown(records, result.y_pred, "lot"),
    })
    return report


def _breakdown(records: list[CropRecord], y_pred: list[int], attr: str) -> dict:
    """Metrics per weather/lot, to show where the model struggles (e.g. rain, shadows)."""
    groups = defaultdict(lambda: ([], []))
    for rec, pred in zip(records, y_pred):
        t, p = groups[getattr(rec, attr)]
        t.append(rec.label)
        p.append(pred)
    return {
        key: {k: v for k, v in classification_report(t, p).items() if k in ("accuracy", "f1", "macro_f1", "n")}
        for key, (t, p) in sorted(groups.items())
    }


def save_report(report: dict, out_dir: Path = REPORTS_DIR) -> Path:
    name = f"{report['model']}_{report['split']}"
    json_path = out_dir / f"{name}_report.json"
    write_json(report, json_path)
    plot_confusion_matrix(report["confusion_matrix"], out_dir / f"{name}_confusion.png",
                          title=f"{report['model']} ({report['split']})")
    return json_path


def plot_confusion_matrix(cm: list[list[int]], path: Path, title: str = "") -> None:
    fig, ax = plt.subplots(figsize=(4.5, 4))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(CLASS_NAMES)), CLASS_NAMES)
    ax.set_yticks(range(len(CLASS_NAMES)), CLASS_NAMES)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(title)
    peak = max(max(r) for r in cm) or 1
    for i, row in enumerate(cm):
        for j, v in enumerate(row):
            ax.text(j, i, f"{v:,}", ha="center", va="center",
                    color="white" if v > peak / 2 else "black")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def comparison_table(reports: list[dict]) -> str:
    """Side-by-side model comparison (proposal Phase 5: model selection)."""
    header = f"{'model':<18}{'accuracy':>10}{'precision':>11}{'recall':>9}{'F1':>8}{'macro F1':>10}{'ms/crop':>9}{'params':>12}"
    lines = [header, "-" * len(header)]
    for r in reports:
        lines.append(f"{r['model']:<18}{r['accuracy']:>10.4f}{r['precision']:>11.4f}{r['recall']:>9.4f}"
                     f"{r['f1']:>8.4f}{r['macro_f1']:>10.4f}{r['ms_per_crop']:>9.2f}{r['parameters']:>12,}")
    return "\n".join(lines)
