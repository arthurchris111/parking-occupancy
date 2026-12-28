"""Scene matching decides which layout a photo belongs to.

Real-photo measurements (see core/layout_match.py):

    same camera, different frame   0.65
    same camera, 2x zoom           0.155
    different camera               0.003

These tests use synthetic scenes with the same amount of varied texture, because a
repetitive pattern (identical empty bays) makes every descriptor ambiguous.
"""

import cv2
import numpy as np

from core import layout_match
from core.layout_match import (MATCH_WEAK, LayoutMatch, best_from_ranked, match_layouts,
                               reference_path, reference_paths, save_reference,
                               scene_confidence)


def textured_scene(seed: int, w: int = 640, h: int = 480) -> np.ndarray:
    """A busy, non-repetitive image: the closest synthetic stand-in for a real photo."""
    rng = np.random.default_rng(seed)
    img = np.full((h, w, 3), 70, np.uint8)
    for _ in range(220):
        colour = tuple(int(v) for v in rng.integers(40, 230, 3))
        x, y = int(rng.integers(0, w)), int(rng.integers(0, h))
        a, b = int(rng.integers(6, 46)), int(rng.integers(6, 34))
        if rng.random() < 0.5:
            cv2.rectangle(img, (x, y), (x + a, y + b), colour, -1)
        else:
            cv2.ellipse(img, (x, y), (a // 2 + 3, b // 2 + 3),
                        float(rng.integers(0, 180)), 0, 360, colour, -1)
    noise = rng.integers(-12, 13, (h, w, 3), dtype=np.int16)
    return np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)


def same_camera_but_different_frame(img: np.ndarray) -> np.ndarray:
    """Brighter, shifted and JPEG-compressed: what a later photo of the same view looks like."""
    shifted = cv2.warpAffine(img, np.float32([[1, 0, 3], [0, 1, -2]]), (img.shape[1], img.shape[0]))
    shifted = cv2.convertScaleAbs(shifted, alpha=1.12, beta=8)
    _, buf = cv2.imencode(".jpg", shifted, [cv2.IMWRITE_JPEG_QUALITY, 70])
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)


def test_same_scene_scores_high():
    scene = textured_scene(7)
    confidence, inliers = scene_confidence(same_camera_but_different_frame(scene), scene)
    assert confidence > 0.30, f"same scene should match strongly, got {confidence:.3f}"
    assert inliers > 100


def test_different_scene_scores_low():
    confidence, inliers = scene_confidence(textured_scene(8), textured_scene(7))
    assert confidence < MATCH_WEAK, f"a different scene must not match, got {confidence:.3f}"
    assert inliers < 25


def test_identical_image_is_a_perfect_match():
    scene = textured_scene(3)
    confidence, _ = scene_confidence(scene, scene)
    assert confidence > 0.95


def test_reference_roundtrip(tmp_path, monkeypatch):
    monkeypatch.setattr(layout_match, "REFERENCE_DIR", tmp_path / "references")
    layout = tmp_path / "lot_spaces.json"
    layout.write_text('{"image_size": [640, 480], "spaces": []}', encoding="utf-8")

    assert reference_path(layout) is None
    written = save_reference(textured_scene(1), layout)
    assert written.is_file()
    assert reference_path(layout) == written
    # The thumbnail is a downscale, not a copy of the photo.
    stored = cv2.imread(str(written))
    assert max(stored.shape[:2]) <= 720


def test_a_layout_can_have_several_reference_thumbnails(tmp_path, monkeypatch):
    monkeypatch.setattr(layout_match, "REFERENCE_DIR", tmp_path / "references")
    layout = tmp_path / "lot_spaces.json"
    layout.write_text('{"image_size": [640, 480], "spaces": []}', encoding="utf-8")

    first_scene = textured_scene(21)
    second_scene = textured_scene(22)
    save_reference(first_scene, layout)
    save_reference(second_scene, layout, variant="alt1")

    assert len(reference_paths(layout)) == 2
    assert reference_path(layout).name == "lot_spaces.jpg"
    # Either reference of the same layout recognises the scene, with one entry in ranked.
    for scene in (first_scene, second_scene):
        ranked = match_layouts(scene, {"Lot": layout})
        assert len(ranked) == 1
        assert ranked[0].name == "Lot" and ranked[0].is_strong


def test_match_layouts_skips_layouts_without_reference(tmp_path, monkeypatch):
    monkeypatch.setattr(layout_match, "REFERENCE_DIR", tmp_path / "references")
    with_ref = tmp_path / "with_spaces.json"
    without_ref = tmp_path / "without_spaces.json"
    for path in (with_ref, without_ref):
        path.write_text('{"image_size": [640, 480], "spaces": []}', encoding="utf-8")

    scene = textured_scene(5)
    save_reference(scene, with_ref)

    ranked = match_layouts(scene, {"With": with_ref, "Without": without_ref})
    assert [m.name for m in ranked] == ["With"]
    assert ranked[0].is_strong


def test_best_from_ranked_needs_a_clear_winner():
    strong = LayoutMatch("A", 0.60, 900)
    close = LayoutMatch("B", 0.55, 800)
    weak = LayoutMatch("C", 0.02, 5)

    assert best_from_ranked([]) is None
    assert best_from_ranked([weak]) is None
    assert best_from_ranked([strong]).name == "A"
    # Two near-identical scores: better to ask than to flip a coin.
    assert best_from_ranked([strong, close]) is None
    # A clear winner with a weak runner-up is fine.
    assert best_from_ranked([strong, weak]).name == "A"


def test_shipped_references_are_usable():
    from core.config import CONFIG_DIR

    for name in ("aerial_spaces", "pklot_pucpr_spaces", "pklot_ufpr05_spaces"):
        layout = CONFIG_DIR / f"{name}.json"
        assert reference_path(layout) is not None, f"config/references/{name}.jpg is missing"
        scene = cv2.imread(str(reference_path(layout)))
        ranked = match_layouts(scene, {name: layout})
        assert ranked and ranked[0].is_strong
