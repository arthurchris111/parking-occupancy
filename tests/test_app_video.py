"""Headless end-to-end tests of the dashboard's video tab.

Uses Streamlit's AppTest, which runs app.py in-process without a browser. The aerial clip
is built from the shipped aerial reference photo, so the scene matcher recognises the view
exactly as it would for a real recording from that camera. The second clip comes from a
camera view with no saved layout, so it exercises automatic bay detection.
"""

from pathlib import Path

import cv2
import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

from core import video as video_module
from core.config import CONFIG_DIR
from core.layout_match import reference_path

APP = Path(__file__).resolve().parents[1] / "app.py"
DATA = Path(__file__).resolve().parent / "data"
AERIAL = "Aerial top-down (demo photo)"
PUCPR = "PKLot PUCPR (demo)"
AUTO = "Automatic (no layout needed)"


def _make_clip(out_path: Path, photo: np.ndarray, frames: int = 6, fps: float = 6.0) -> Path:
    h, w = photo.shape[:2]
    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    assert writer.isOpened()
    for i in range(frames):
        shifted = cv2.warpAffine(photo, np.float32([[1, 0, i], [0, 1, 0]]), (w, h))
        writer.write(shifted)
    writer.release()
    return out_path


@pytest.fixture(scope="module")
def aerial_clip(tmp_path_factory) -> Path:
    """A 6-frame MP4 of the aerial camera view."""
    photo = cv2.imread(str(reference_path(CONFIG_DIR / "aerial_spaces.json")))
    assert photo is not None, "config/references/aerial_spaces.jpg is missing"
    return _make_clip(tmp_path_factory.mktemp("clip") / "aerial.mp4", photo)


@pytest.fixture(scope="module")
def unknown_clip(tmp_path_factory) -> Path:
    """A short MP4 of a lot with no saved layout (UFPR04), for automatic detection."""
    photo = cv2.imread(str(DATA / "ufpr04_sample.jpg"))
    assert photo is not None, "tests/data/ufpr04_sample.jpg is missing"
    return _make_clip(tmp_path_factory.mktemp("unknown_clip") / "ufpr04.mp4",
                      photo, frames=2, fps=1.0)


@pytest.fixture
def cache_dir(tmp_path, monkeypatch) -> Path:
    """Keep uploaded-video cache files inside this test, never in the real /tmp cache."""
    target = tmp_path / "video-cache"
    monkeypatch.setattr(video_module, "VIDEO_CACHE_DIR", target)
    return target


def _new_app(default_timeout: int = 180) -> AppTest:
    at = AppTest.from_file(str(APP), default_timeout=default_timeout).run()
    assert not at.exception, at.exception
    return at


def _upload_and_analyse(at: AppTest, clip: Path) -> AppTest:
    at.file_uploader(key="vid").set_value(("clip.mp4", clip.read_bytes(), "video/mp4")).run()
    assert not at.exception, at.exception
    button = next(b for b in at.button if b.label == "Analyse video")
    assert not button.disabled, "this clip should be analysable automatically"
    button.click().run()
    assert not at.exception, at.exception
    return at


@pytest.fixture
def analysed(aerial_clip: Path, cache_dir: Path) -> AppTest:
    """A fresh app after uploading the aerial clip and pressing Analyse video."""
    return _upload_and_analyse(_new_app(), aerial_clip)


def test_aerial_clip_uses_the_recognised_layout_without_changing_the_dropdown(analysed):
    # Automatic mode stays selected; the view is recognised from the first frame.
    assert analysed.selectbox(key="builtin_layout").value == AUTO
    captions = [c.value for c in analysed.caption]
    assert any(AERIAL in c and "match" in c for c in captions)


def test_analysis_stores_results(analysed):
    results = analysed.session_state["video_results"]
    assert results, "Analyse video should have produced frames"
    # Each entry is (timestamp_seconds, FrameResult).
    assert all(isinstance(t, float) for t, _ in results)
    assert all(r.total == 154 for _, r in results)
    assert all(r.method == "layout" for _, r in results)
    assert all(0 <= r.n_occupied <= r.total for _, r in results)


def test_changing_the_layout_throws_the_old_results_away(analysed):
    assert analysed.session_state["video_results"]

    analysed.selectbox(key="builtin_layout").set_value(PUCPR).run()
    assert not analysed.exception, analysed.exception

    # The sidebar now says PKLot PUCPR; showing the aerial clip's counts underneath would be
    # a silent lie, which is exactly the bug this guards. The mismatch also disables Analyse.
    assert analysed.session_state["builtin_layout"] == PUCPR
    assert analysed.session_state["video_results"] is None
    button = next(b for b in analysed.button if b.label == "Analyse video")
    assert button.disabled


def test_changing_the_sampling_interval_also_invalidates(analysed):
    assert analysed.session_state["video_results"]
    analysed.slider[0].set_value(2.0).run()
    assert not analysed.exception, analysed.exception
    assert analysed.session_state["video_results"] is None


def test_unknown_view_is_analysed_automatically_without_a_layout(unknown_clip, cache_dir):
    at = _upload_and_analyse(_new_app(), unknown_clip)
    assert at.selectbox(key="builtin_layout").value == AUTO
    results = at.session_state["video_results"]
    assert results, "automatic detection should have produced frames"
    assert all(r.method == "auto" for _, r in results)
    # UFPR04 has 26 bays in PKLot; automatic detection must find that order of magnitude.
    assert all(20 <= r.total <= 35 for _, r in results)
    assert any("automatically" in c.value for c in at.caption)


def test_photo_and_video_uploaded_together_do_not_loop(cache_dir, tmp_path):
    # Previously both tabs shared one "already matched" state and could switch the layout
    # back and forth forever. Now Automatic mode resolves each file independently.
    aerial = Path(reference_path(CONFIG_DIR / "aerial_spaces.json")).read_bytes()
    rng = np.random.default_rng(3)
    frames = [rng.integers(0, 255, (240, 320, 3), dtype=np.uint8) for _ in range(2)]
    noise_video = tmp_path / "noise.mp4"
    writer = cv2.VideoWriter(str(noise_video), cv2.VideoWriter_fourcc(*"mp4v"), 1.0, (320, 240))
    assert writer.isOpened()
    for frame in frames:
        writer.write(frame)
    writer.release()

    at = _new_app(default_timeout=30)
    at.file_uploader(key="img").set_value(("aerial.jpg", aerial, "image/jpeg")).run()
    assert not at.exception, at.exception
    at.file_uploader(key="vid").set_value(("noise.mp4", noise_video.read_bytes(), "video/mp4")).run()
    assert not at.exception, at.exception
    assert at.selectbox(key="builtin_layout").value == AUTO
    # The image still resolves to its own recognised layout.
    captions = [c.value for c in at.caption]
    assert any(AERIAL in c and "match" in c for c in captions)
