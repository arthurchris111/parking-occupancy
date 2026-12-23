"""Tests for converting PKLot annotations into a YOLO oriented-box detection dataset."""

import json

import numpy as np
import pytest

from training.detection_dataset import (build_detection_dataset, data_yaml_text,
                                        load_manifest, obb_label_lines, quad_points)
from training.pklot import AnnotatedSpace


def _quad(x=10, y=10, w=40, h=60):
    return np.array([[x, y], [x + w, y], [x + w, y + h], [x, y + h]], dtype=np.float32)


def test_obb_label_lines_roundtrip_and_skip_rules():
    spaces = [
        AnnotatedSpace(1, _quad(), occupied=True),
        AnnotatedSpace(2, _quad(100, 10), occupied=False),
        AnnotatedSpace(3, _quad(200, 10), occupied=None),         # missing label
        AnnotatedSpace(4, np.array([[0, 0], [1, 1], [2, 2]], np.float32), occupied=False),  # degenerate
    ]
    lines, skipped = obb_label_lines(spaces, width=400, height=200)
    assert len(lines) == 2 and skipped == 2
    rows = [line.split() for line in lines]
    assert all(len(r) == 9 for r in rows)
    assert [int(r[0]) for r in rows] == [1, 0]      # occupied, vacant
    coords = np.array([float(v) for v in rows[0][1:]]).reshape(4, 2)
    assert np.all((coords >= 0) & (coords <= 1))
    # First space starts at x=10/400, y=10/200.
    assert abs(coords[0, 0] - 10 / 400) < 1e-5
    assert abs(coords[0, 1] - 10 / 200) < 1e-5


def test_quad_points_orders_corners_clockwise():
    corners = np.array([[30, 10], [10, 10], [10, 30], [30, 30]], dtype=np.float32)  # shuffled
    quad = quad_points(corners)
    assert quad is not None and quad.shape == (4, 2)
    assert quad[0].tolist() == [10, 10]   # top-left first
    assert quad[1].tolist() == [30, 10]   # top-right


def test_build_creates_yolo_obb_dataset_with_holdout_lot(fake_pklot, tmp_path):
    out = tmp_path / "detection"
    rows = build_detection_dataset(fake_pklot, out, test_lot="LOTB")
    assert len(rows) == 24                       # 2 lots x 6 days x 2 images
    assert not (out / "data.yaml").read_text().startswith("path: None")
    assert (out / "manifest.csv").is_file() and (out / "summary.json").is_file()

    test_rows = [r for r in rows if r["split"] == "test"]
    assert test_rows and all(r["lot"] == "LOTB" for r in test_rows)
    other_lots = {r["lot"] for r in rows if r["split"] != "test"}
    assert other_lots == {"LOTA"}
    assert {r["split"] for r in rows} == {"train", "val", "test"}

    for row in rows:
        img = out / row["image"]
        lbl = out / row["label"]
        assert img.is_file() and lbl.is_file()
        assert row["n_boxes"] == 4
        assert row["n_occupied"] + row["n_vacant"] == 4
        lines = lbl.read_text().strip().splitlines()
        assert len(lines) == 4
        for line in lines:
            parts = line.split()
            assert len(parts) == 9
            assert parts[0] in ("0", "1")
            vals = [float(v) for v in parts[1:]]
            assert all(0.0 <= v <= 1.0 for v in vals)

    yaml = (out / "data.yaml").read_text()
    assert "names:" in yaml and "0: vacant" in yaml and "1: occupied" in yaml
    assert str(out.resolve()) in yaml

    loaded = load_manifest(out / "manifest.csv")
    assert len(loaded) == 24
    assert loaded[0]["n_boxes"] == 4 and isinstance(loaded[0]["n_boxes"], int)

    summary = json.loads((out / "summary.json").read_text())
    assert summary["total_images"] == 24
    assert summary["total_boxes"] == 96
    assert summary["splits"]["test"]["lots"]["LOTB"]["images"] == 12


def test_build_without_holdout_splits_by_date_and_is_idempotent(fake_pklot, tmp_path):
    out = tmp_path / "detection"
    first = build_detection_dataset(fake_pklot, out, test_lot=None)
    assert {r["split"] for r in first} == {"train", "val", "test"}
    assert all(r["lot"] in {"LOTA", "LOTB"} for r in first)

    # Rebuilding must replace images/labels, not accumulate duplicate files.
    count_dirs_before = sum(1 for p in (out / "images").rglob("*") if p.is_file())
    second = build_detection_dataset(fake_pklot, out, test_lot=None)
    count_dirs_after = sum(1 for p in (out / "images").rglob("*") if p.is_file())
    assert len(second) == len(first) == count_dirs_before == count_dirs_after


def test_unknown_holdout_lot_raises(fake_pklot, tmp_path):
    with pytest.raises(ValueError, match="not found"):
        build_detection_dataset(fake_pklot, tmp_path / "det", test_lot="NOPE")


def test_data_yaml_text_has_required_ultralytics_keys(tmp_path):
    text = data_yaml_text(tmp_path)
    assert f"path: {tmp_path.resolve()}" in text
    for key in ("train:", "val:", "test:", "names:"):
        assert key in text
