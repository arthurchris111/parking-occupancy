"""Tests for oriented-bay detection evaluation (no Ultralytics needed)."""

import numpy as np
import pytest

from training.detection_dataset import build_detection_dataset, load_manifest
from training.detection_eval import (evaluate_predictions, format_detection_report,
                                     match_image, polygon_iou, read_obb_labels)


def _quad(x, y, w=40, h=60):
    return np.array([[x, y], [x + w, y], [x + w, y + h], [x, y + h]], dtype=np.float32)


def test_polygon_iou_identical_disjoint_and_overlap():
    a = _quad(0, 0)
    assert polygon_iou(a, a) == pytest.approx(1.0, abs=1e-5)
    assert polygon_iou(a, _quad(500, 500)) == 0.0
    # Half-overlap in x on equal rectangles -> intersection/union = 0.5 / 1.5 = 1/3.
    assert polygon_iou(a, _quad(20, 0)) == pytest.approx(1 / 3, abs=0.02)


def test_read_obb_labels_and_match_image():
    gt = [(0, _quad(0, 0)), (1, _quad(60, 0))]
    good = (0, _quad(0, 0), 0.9)
    wrong_class = (0, _quad(60, 0), 0.8)     # right place, wrong occupied/vacant label
    false_positive = (1, _quad(400, 400), 0.7)
    result = match_image([good, wrong_class, false_positive], gt, iou_threshold=0.5)
    assert result["tp"] == 2 and result["fp"] == 1 and result["fn"] == 0
    assert result["class_ok"] == 1

    # Low-confidence prediction still matches if passed in; thresholding is done by caller.
    result2 = match_image([good], gt, iou_threshold=0.5)
    assert result2["tp"] == 1 and result2["fn"] == 1


def test_evaluate_predictions_perfect_and_perturbed(fake_pklot, tmp_path):
    det = tmp_path / "det"
    build_detection_dataset(fake_pklot, det, test_lot="LOTB")
    rows = load_manifest(det / "manifest.csv")
    for row in rows:
        row["split"] = "test"       # evaluate both lots on the tiny synthetic set, for speed

    # Perfect predictions: every GT label becomes a prediction.
    perfect = {}
    for row in rows:
        from pathlib import Path
        gt = read_obb_labels(det / row["label"], row["width"], row["height"])
        perfect[Path(row["image"]).name] = [(c, q, 0.95) for c, q in gt]

    report = evaluate_predictions(rows, perfect, det, split="test", iou_threshold=0.5,
                                  conf_threshold=0.25)
    m = report["overall"]
    assert m["images"] == 24 and m["gt_boxes"] == 96
    assert m["precision"] == pytest.approx(1.0)
    assert m["recall"] == pytest.approx(1.0)
    assert m["f1"] == pytest.approx(1.0)
    assert m["class_accuracy"] == pytest.approx(1.0)
    assert m["mean_abs_total_error"] == 0.0
    assert m["mean_abs_occupancy_pct_error"] == 0.0
    assert set(report["by_lot"]) == {"LOTA", "LOTB"}
    assert set(report["by_weather"]) == {"sunny", "rainy"}

    # Drop a GT match (FN), flip one class, and add a disjoint box (FP).
    from pathlib import Path
    first_name = Path(rows[0]["image"]).name
    original = perfect[first_name]
    flipped = (1 - original[1][0], original[1][1], 0.9)
    extra_fp = (0, _quad(900, 900), 0.9)
    perfect[first_name] = [flipped] + original[2:] + [extra_fp]
    bad = evaluate_predictions(rows, perfect, det, split="test", iou_threshold=0.5)
    mb = bad["overall"]
    assert mb["tp"] == 95 and mb["fn"] == 1 and mb["fp"] == 1
    assert mb["recall"] < 1.0 and mb["precision"] < 1.0
    assert mb["class_accuracy"] < 1.0
    assert mb["mean_abs_occupied_error"] >= 1 / 24

    # Confidence threshold excludes low-confidence predictions.
    low = {Path(rows[0]["image"]).name: [(c, q, 0.1) for c, q in
            read_obb_labels(det / rows[0]["label"], rows[0]["width"], rows[0]["height"])]}
    report_low = evaluate_predictions(rows[:1], low, det, split="test", conf_threshold=0.5)
    assert report_low["overall"]["pred_boxes"] == 0
    assert report_low["overall"]["recall"] == 0.0


def test_evaluate_predictions_requires_split_rows(fake_pklot, tmp_path):
    det = tmp_path / "det"
    build_detection_dataset(fake_pklot, det, test_lot="LOTB")
    rows = load_manifest(det / "manifest.csv")
    with pytest.raises(ValueError, match="No manifest rows"):
        evaluate_predictions([r for r in rows if r["split"] == "train"], {}, det, split="test")


def test_format_detection_report_contains_all_sections(fake_pklot, tmp_path):
    det = tmp_path / "det"
    build_detection_dataset(fake_pklot, det, test_lot="LOTB")
    rows = load_manifest(det / "manifest.csv")
    report = evaluate_predictions(rows, {}, det, split="test")
    text = format_detection_report(report)
    assert "split: test" in text
    assert "Overall" in text and "By parking lot / camera" in text and "By weather" in text
    assert "LOTB" in text
