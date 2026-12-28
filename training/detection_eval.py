"""Evaluate an oriented parking-bay detector on a held-out YOLO-OBB split.

Reports both detection quality (precision / recall / F1 on bay polygons, class accuracy
for vacant vs occupied) and the number a user actually cares about: how far the
predicted totals and occupancy percentages are from the annotated ground truth.

The pure functions here work on plain lists and can be unit-tested without Ultralytics;
only run_ultralytics_eval() imports ultralytics, so the evaluation runs on Colab.
"""

import logging
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

log = logging.getLogger(__name__)

DEFAULT_MATCH_IOU = 0.50
_DEFAULT_CONF = 0.25


def read_obb_labels(path: str | Path, width: int, height: int) -> list[tuple[int, np.ndarray]]:
    """Read YOLO-OBB labels and return [(class, quad_pixels)] with quads (4,2) float32."""
    path = Path(path)
    if not path.is_file():
        return []
    out: list[tuple[int, np.ndarray]] = []
    for line_no, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        parts = raw.split()
        if not parts:
            continue
        if len(parts) != 9:
            log.warning("%s:%d: expected class + 4 corner pairs, skipping", path, line_no)
            continue
        try:
            cls = int(parts[0])
            coords = np.array([float(v) for v in parts[1:]], dtype=np.float32).reshape(4, 2)
        except ValueError:
            log.warning("%s:%d: non-numeric label, skipping", path, line_no)
            continue
        coords[:, 0] *= float(width)
        coords[:, 1] *= float(height)
        out.append((cls, coords))
    return out


def polygon_area(poly: np.ndarray) -> float:
    return abs(float(cv2.contourArea(np.asarray(poly, dtype=np.float32))))


def polygon_iou(a: np.ndarray, b: np.ndarray) -> float:
    """Intersection-over-union of two convex quads (or any simple polygons)."""
    a = np.asarray(a, dtype=np.float32)
    b = np.asarray(b, dtype=np.float32)
    area_a, area_b = polygon_area(a), polygon_area(b)
    if area_a <= 0 or area_b <= 0:
        return 0.0
    try:
        inter, _ = cv2.intersectConvexConvex(a, b)
    except cv2.error:
        return 0.0
    inter = max(0.0, float(inter))
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def match_image(
    predictions: list[tuple[int, np.ndarray, float]],
    ground_truth: list[tuple[int, np.ndarray]],
    iou_threshold: float = DEFAULT_MATCH_IOU,
) -> dict:
    """Greedily match predictions (highest confidence first) to GT quads by polygon IoU.

    A match is a true positive regardless of class; class_ok counts how many matched
    bays also got vacant/occupied right. Unmatched predictions are false positives,
    unmatched GT are false negatives.
    """
    order = sorted(range(len(predictions)), key=lambda i: predictions[i][2], reverse=True)
    matched_gt: set[int] = set()
    tp = fp = class_ok = 0
    matched_pred: set[int] = set()
    for pi in order:
        p_cls, p_quad, _ = predictions[pi]
        best_iou, best_gi = 0.0, -1
        for gi, (_, g_quad) in enumerate(ground_truth):
            if gi in matched_gt:
                continue
            iou = polygon_iou(p_quad, g_quad)
            if iou > best_iou:
                best_iou, best_gi = iou, gi
        if best_gi >= 0 and best_iou >= iou_threshold:
            matched_gt.add(best_gi)
            matched_pred.add(pi)
            tp += 1
            if int(p_cls) == int(ground_truth[best_gi][0]):
                class_ok += 1
        else:
            fp += 1
    fn = len(ground_truth) - len(matched_gt)
    return {"tp": tp, "fp": fp, "fn": fn, "class_ok": class_ok,
            "matched_pred": matched_pred}


def _ratio(num: float, den: float) -> float:
    return float(num / den) if den else 0.0


def _blank_accumulator() -> dict:
    return {
        "images": 0, "gt_boxes": 0, "pred_boxes": 0,
        "gt_occupied": 0, "pred_occupied": 0,
        "tp": 0, "fp": 0, "fn": 0, "class_ok": 0,
        "abs_total_error": 0.0, "abs_occupied_error": 0.0, "abs_occupancy_pct_error": 0.0,
    }


def _add_image(acc: dict, *, gt: list, preds: list, match: dict) -> None:
    gt_total = len(gt)
    gt_occ = sum(1 for c, _ in gt if int(c) == 1)
    # Occupancy predictions count every predicted box; filter to class 1 for occupied.
    pred_total = len(preds)
    pred_occ = sum(1 for c, _, _ in preds if int(c) == 1)
    gt_pct = _ratio(gt_occ, gt_total) * 100.0
    pred_pct = _ratio(pred_occ, pred_total) * 100.0
    acc["images"] += 1
    acc["gt_boxes"] += gt_total
    acc["pred_boxes"] += pred_total
    acc["gt_occupied"] += gt_occ
    acc["pred_occupied"] += pred_occ
    acc["tp"] += match["tp"]
    acc["fp"] += match["fp"]
    acc["fn"] += match["fn"]
    acc["class_ok"] += match["class_ok"]
    acc["abs_total_error"] += abs(pred_total - gt_total)
    acc["abs_occupied_error"] += abs(pred_occ - gt_occ)
    acc["abs_occupancy_pct_error"] += abs(pred_pct - gt_pct)


def _finish(acc: dict) -> dict:
    precision = _ratio(acc["tp"], acc["tp"] + acc["fp"])
    recall = _ratio(acc["tp"], acc["tp"] + acc["fn"])
    f1 = _ratio(2 * precision * recall, precision + recall)
    n = max(acc["images"], 1)
    return {
        **{k: acc[k] for k in ("images", "gt_boxes", "pred_boxes", "gt_occupied",
                              "pred_occupied", "tp", "fp", "fn", "class_ok")},
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "class_accuracy": _ratio(acc["class_ok"], acc["tp"]),
        "occupied_count_accuracy": _ratio(acc["class_ok"], acc["gt_occupied"]),
        "mean_abs_total_error": acc["abs_total_error"] / n,
        "mean_abs_occupied_error": acc["abs_occupied_error"] / n,
        "mean_abs_occupancy_pct_error": acc["abs_occupancy_pct_error"] / n,
    }


def evaluate_predictions(
    manifest_rows: list[dict],
    predictions: dict[str, list[tuple[int, np.ndarray, float]]],
    dataset_dir: str | Path,
    split: str = "test",
    iou_threshold: float = DEFAULT_MATCH_IOU,
    conf_threshold: float = _DEFAULT_CONF,
) -> dict:
    """Evaluate all manifest rows in the given split.

    predictions maps image filename (e.g. PUCPR_Sunny_....jpg) to [(class, quad_px, conf)].
    Images without a prediction entry count as zero detections (not skipped).
    """
    dataset_dir = Path(dataset_dir)
    overall = _blank_accumulator()
    by_lot: dict[str, dict] = defaultdict(_blank_accumulator)
    by_weather: dict[str, dict] = defaultdict(_blank_accumulator)
    used = 0
    for row in manifest_rows:
        if row["split"] != split:
            continue
        used += 1
        filename = Path(row["image"]).name
        gt = read_obb_labels(dataset_dir / row["label"], int(row["width"]), int(row["height"]))
        raw_preds = predictions.get(filename, [])
        preds = [(int(c), np.asarray(q, dtype=np.float32), float(s))
                 for c, q, s in raw_preds if float(s) >= float(conf_threshold)]
        match = match_image(preds, gt, iou_threshold=iou_threshold)
        for acc in (overall, by_lot[row["lot"]], by_weather[row["weather"]]):
            _add_image(acc, gt=gt, preds=preds, match=match)
    if used == 0:
        raise ValueError(f"No manifest rows found for split '{split}' in {dataset_dir}")
    return {
        "split": split,
        "iou_threshold": float(iou_threshold),
        "conf_threshold": float(conf_threshold),
        "overall": _finish(overall),
        "by_lot": {k: _finish(v) for k, v in sorted(by_lot.items())},
        "by_weather": {k: _finish(v) for k, v in sorted(by_weather.items())},
    }


def format_detection_report(report: dict) -> str:
    """Compact markdown summary for the console / report files."""
    def table(title: str, rows: dict[str, dict]) -> list[str]:
        out = [f"### {title}", "",
               "| Group | Images | GT | Pred | Precision | Recall | F1 | Class acc | MAE bays/img | Occ % MAE |",
               "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for name, m in rows.items():
            out.append(
                f"| {name} | {m['images']} | {m['gt_boxes']} | {m['pred_boxes']} | "
                f"{m['precision']:.3f} | {m['recall']:.3f} | {m['f1']:.3f} | "
                f"{m['class_accuracy']:.3f} | {m['mean_abs_total_error']:.2f} | "
                f"{m['mean_abs_occupancy_pct_error']:.1f} |"
            )
        out.append("")
        return out

    lines = [
        f"## Detector evaluation on split: {report['split']}",
        f"Match IoU >= {report['iou_threshold']:.2f}, confidence >= {report['conf_threshold']:.2f}",
        "",
    ]
    lines += table("Overall", {"overall": report["overall"]})
    lines += table("By parking lot / camera", report["by_lot"])
    lines += table("By weather", report["by_weather"])
    return "\n".join(lines)


def predictions_from_ultralytics_result(result) -> list[tuple[int, np.ndarray, float]]:
    """Extract [(class, quad_px, conf)] from an Ultralytics OBB or detect result."""
    import numpy as _np  # local reference; the result tensors carry their own conversion

    def _numpy(x):
        return x.cpu().numpy() if hasattr(x, "cpu") else _np.asarray(x)

    obb = getattr(result, "obb", None)
    if obb is not None and len(obb) > 0:
        quads = _numpy(obb.xyxyxyxy)
        classes = _numpy(obb.cls).astype(int)
        confs = _numpy(obb.conf).astype(float)
        return [(int(c), np.asarray(q, dtype=np.float32), float(s))
                for c, q, s in zip(classes, quads, confs)]
    boxes = getattr(result, "boxes", None)
    if boxes is not None and len(boxes) > 0:
        xyxy = _numpy(boxes.xyxy)
        classes = _numpy(boxes.cls).astype(int)
        confs = _numpy(boxes.conf).astype(float)
        out = []
        for c, (x1, y1, x2, y2), s in zip(classes, xyxy, confs):
            quad = np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], dtype=np.float32)
            out.append((int(c), quad, float(s)))
        return out
    return []


def run_ultralytics_eval(
    weights: str | Path,
    dataset_dir: str | Path,
    split: str = "test",
    imgsz: int = 1024,
    conf: float = _DEFAULT_CONF,
    nms_iou: float = 0.7,
    match_iou: float = DEFAULT_MATCH_IOU,
    device: str | None = None,
    limit: int | None = None,
) -> dict:
    """Run an Ultralytics OBB model over the split and return the evaluation report.

    Requires ultralytics (installed in Colab by the training notebook).
    """
    from ultralytics import YOLO  # imported lazily so unit tests need no ultralytics

    from training.detection_dataset import load_manifest

    dataset_dir = Path(dataset_dir)
    manifest_rows = load_manifest(dataset_dir / "manifest.csv")
    image_paths = sorted((dataset_dir / "images" / split).glob("*"))
    if limit is not None:
        image_paths = image_paths[:int(limit)]
    model = YOLO(str(weights))
    predictions: dict[str, list[tuple[int, np.ndarray, float]]] = {}
    for path in image_paths:
        kwargs = {"imgsz": int(imgsz), "conf": float(conf), "iou": float(nms_iou),
                  "verbose": False}
        if device is not None:
            kwargs["device"] = device
        result = model.predict(str(path), **kwargs)[0]
        predictions[path.name] = predictions_from_ultralytics_result(result)
    report = evaluate_predictions(
        manifest_rows, predictions, dataset_dir, split=split,
        iou_threshold=match_iou, conf_threshold=conf,
    )
    report["weights"] = str(weights)
    report["imgsz"] = int(imgsz)
    return report
