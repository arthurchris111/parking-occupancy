"""The 13 final presentation images: recognition, layout and expected counts.

These are regression tests for the curated saved views. They use the stored copies in
presentation_images/ and the same MobileNetV3 classifier as the dashboard.
"""

from pathlib import Path

import pytest

from core.classify import OccupancyClassifier
from core.config import CONFIG_DIR, MODELS_DIR
from core.imageio import read_image
from core.layout_match import best_from_ranked, match_layouts
from core.layouts import PRESENTATION_LAYOUTS
from core.pipeline import process_frame
from core.spaces import load_spaces

ROOT = Path(__file__).resolve().parents[1]
IMAGES = ROOT / "presentation_images"

ALL_LAYOUTS = {
    "Aerial top-down (demo photo)": CONFIG_DIR / "aerial_spaces.json",
    "PKLot PUCPR (demo)": CONFIG_DIR / "pklot_pucpr_spaces.json",
    "PKLot UFPR05 (demo)": CONFIG_DIR / "pklot_ufpr05_spaces.json",
    **PRESENTATION_LAYOUTS,
}

# file -> (matched layout, total bays, occupied bays)
EXPECTED = {
    "15.jpg": ("Parking lot 15", 31, 21),
    "18.jpg": ("Parking lot 18", 25, 24),
    "19.jpg": ("Parking lot 19", 32, 28),
    "20.jpg": ("Parking lot 20", 6, 3),
    "30.jpg": ("Parking lot 30", 34, 16),
    "5.jpg": ("Parking lot 5", 44, 27),
    "demo-image-2.jpg": ("Demo lot 2", 87, 3),
    "demo-image-3.jpg": ("Demo lot 3", 51, 21),
    "demo-image-4.png": ("Demo lot 4", 14, 7),
    "image-12.png": ("Aerial lot 12", 193, 62),
    "image-13.png": ("Aerial lot 13", 154, 74),
    "images.jpg": ("Aerial top-down (demo photo)", 154, 54),
    "new.jpg": ("Angled lot", 61, 61),
}


@pytest.fixture(scope="module")
def classifier():
    return OccupancyClassifier(str(MODELS_DIR / "mobilenet_v3.pt"))


@pytest.mark.parametrize("filename,expected", sorted(EXPECTED.items()))
def test_saved_presentation_view_is_recognised_with_expected_counts(filename, expected, classifier):
    frame = read_image(IMAGES / filename)
    assert frame is not None, f"missing presentation image {filename}"
    found = best_from_ranked(match_layouts(frame, ALL_LAYOUTS))
    assert found is not None, f"{filename} was not recognised"
    assert found.name == expected[0]
    assert found.is_strong
    spaces, ref = load_spaces(ALL_LAYOUTS[found.name])
    result = process_frame(frame, spaces, ref, classifier)
    assert result.layout_severity == "ok"
    assert (result.total, result.n_occupied) == (expected[1], expected[2])


def test_every_presentation_image_is_present():
    found = {p.name for p in IMAGES.iterdir() if p.is_file()}
    assert found == set(EXPECTED)
