"""Evaluation metrics from proposal §9.2. Occupied (1) is the positive class.

Implemented directly with NumPy so the formulas match the proposal exactly.
"""

import numpy as np

from core.config import CLASS_NAMES, OCCUPIED


def confusion_matrix(y_true, y_pred, num_classes: int = len(CLASS_NAMES)) -> np.ndarray:
    """Rows = actual class, columns = predicted class.

    For 2 classes:  [[TN, FP],
                     [FN, TP]]
    """
    y_true, y_pred = np.asarray(y_true, dtype=int), np.asarray(y_pred, dtype=int)
    cm = np.zeros((num_classes, num_classes), dtype=int)
    # For each sample add 1 to cell [actual, predicted]. Correct answers land on the diagonal.
    np.add.at(cm, (y_true, y_pred), 1)
    return cm


def _safe_div(a: float, b: float) -> float:
    return float(a / b) if b else 0.0


def per_class_metrics(cm: np.ndarray, cls: int) -> dict:
    tp = cm[cls, cls]                # predicted this class AND it really was this class
    fp = cm[:, cls].sum() - tp       # predicted this class but it was the other one (false alarm)
    fn = cm[cls, :].sum() - tp       # really this class but the model missed it
    precision = _safe_div(tp, tp + fp)
    recall = _safe_div(tp, tp + fn)
    f1 = _safe_div(2 * precision * recall, precision + recall)
    return {"precision": precision, "recall": recall, "f1": f1, "support": int(cm[cls, :].sum())}


def classification_report(y_true, y_pred) -> dict:
    cm = confusion_matrix(y_true, y_pred)
    per_class = {name: per_class_metrics(cm, i) for i, name in enumerate(CLASS_NAMES)}
    positive = per_class[CLASS_NAMES[OCCUPIED]]
    return {
        "accuracy": _safe_div(np.trace(cm), cm.sum()),
        "precision": positive["precision"],
        "recall": positive["recall"],
        "f1": positive["f1"],
        "macro_f1": float(np.mean([m["f1"] for m in per_class.values()])),
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
        "n": int(cm.sum()),
    }


def format_report(report: dict) -> str:
    """Human-readable summary for the console and the written report."""
    cm = report["confusion_matrix"]
    w = max(len(n) for n in CLASS_NAMES)
    lines = [
        f"Accuracy: {report['accuracy']:.4f}   (n = {report['n']})",
        "",
        f"{'class':<{w}}  precision  recall    f1      support",
    ]
    for name, m in report["per_class"].items():
        lines.append(f"{name:<{w}}  {m['precision']:.4f}     {m['recall']:.4f}    {m['f1']:.4f}  {m['support']}")
    lines += [
        "",
        "Confusion matrix (rows = actual, cols = predicted):",
        f"{'':<{w}}  " + "  ".join(f"{n:>{w}}" for n in CLASS_NAMES),
    ]
    for name, row in zip(CLASS_NAMES, cm):
        lines.append(f"{name:<{w}}  " + "  ".join(f"{v:>{w}}" for v in row))
    return "\n".join(lines)
