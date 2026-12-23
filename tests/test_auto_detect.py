"""Automatic bay detection (no saved layout) and its safety gates."""

from pathlib import Path

import cv2
import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

from core import video as video_module
from core.auto_detect import (DetectorUnavailable, _quality_issue, detect_frame,
                              detect_slots)

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(__file__).resolve().parent / "data"
APP = ROOT / "app.py"
AUTO = "Automatic (no layout needed)"


def _frame(name: str) -> np.ndarray:
    image = cv2.imread(str(DATA / name))
    assert image is not None, f"missing test image {name}"
    return image


def test_automatic_detector_finds_bays_in_an_unknown_overhead_view():
    frame = _frame("ufpr04_sample.jpg")
    auto = detect_slots(frame)
    assert auto.issue == "", auto.issue
    assert 20 <= len(auto.slots) <= 35, len(auto.slots)
    # UFPR04 sample is full, so almost every detected bay should be labelled occupied.
    assert sum(s.occupied for s in auto.slots) >= 0.8 * len(auto.slots)
    assert auto.inference_ms > 0


def test_detect_frame_returns_the_auto_method_result():
    frame = _frame("ufpr04_sample.jpg")
    result, reason = detect_frame(frame)
    assert result is not None and reason == ""
    assert result.method == "auto"
    assert result.total == len(result.occupied)
    assert result.n_available == result.total - result.n_occupied
    assert result.annotated.shape == frame.shape


def test_random_noise_is_rejected_instead_of_counted():
    rng = np.random.default_rng(11)
    noise = rng.integers(0, 255, (480, 640, 3), dtype=np.uint8)
    auto = detect_slots(noise)
    assert auto.slots == []
    assert auto.issue, "noise must not produce plausible-looking occupancy numbers"
    result, reason = detect_frame(noise)
    assert result is None and reason


def test_overlapping_boxes_are_rejected_as_an_angled_view():
    boxes = np.array([[10 + i, 10 + i, 90 + i, 70 + i] for i in range(10)], np.float32)
    scores = np.full(10, 0.95, np.float32)
    assert "overlap" in _quality_issue(boxes, scores).lower()
    # A neat row of non-overlapping boxes passes.
    row = np.array([[i * 50, 0, i * 50 + 30, 60] for i in range(5)], np.float32)
    assert _quality_issue(row, np.full(5, 0.9, np.float32)) == ""


def test_missing_model_raises_unavailable(tmp_path):
    frame = _frame("ufpr04_sample.jpg")
    with pytest.raises(DetectorUnavailable):
        detect_slots(frame, model_path=tmp_path / "missing.onnx")


def test_image_app_detects_an_unknown_view_automatically(tmp_path, monkeypatch):
    monkeypatch.setattr(video_module, "VIDEO_CACHE_DIR", tmp_path / "videos")
    at = AppTest.from_file(str(APP), default_timeout=120).run()
    assert not at.exception, at.exception
    raw = (DATA / "ufpr04_sample.jpg").read_bytes()
    at.file_uploader(key="img").set_value(("ufpr04.jpg", raw, "image/jpeg")).run()
    assert not at.exception, at.exception
    assert at.selectbox(key="builtin_layout").value == AUTO
    captions = [c.value for c in at.caption]
    assert any("detected automatically" in c for c in captions)
    page = " ".join(m.value for m in at.markdown)
    assert "Total bays" in page and "Occupancy" in page
    assert not at.error


def test_portrait_video_with_wrong_layout_is_blocked(tmp_path, monkeypatch):
    monkeypatch.setattr(video_module, "VIDEO_CACHE_DIR", tmp_path / "videos")
    rng = np.random.default_rng(5)
    clip = tmp_path / "portrait.mp4"
    writer = cv2.VideoWriter(str(clip), cv2.VideoWriter_fourcc(*"mp4v"), 1.0, (480, 854))
    assert writer.isOpened()
    for _ in range(2):
        writer.write(rng.integers(0, 255, (854, 480, 3), dtype=np.uint8))
    writer.release()

    at = AppTest.from_file(str(APP), default_timeout=60).run()
    at.selectbox(key="builtin_layout").set_value("PKLot PUCPR (demo)").run()
    at.file_uploader(key="vid").set_value(("portrait.mp4", clip.read_bytes(), "video/mp4")).run()
    assert not at.exception, at.exception
    button = next(b for b in at.button if b.label == "Analyse video")
    assert button.disabled, "an aspect-mismatched layout must not be analysable"
    page = " ".join(m.value for m in at.markdown)
    assert "does not fit this video" in page
    assert at.session_state.get("video_results") is None
