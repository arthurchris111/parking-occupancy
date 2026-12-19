"""Pick the camera layout that fits a photo, so the user never has to choose one.

Each known camera position has a reference "edge fingerprint": the average edge
pattern (lane lines, kerbs, buildings) of many photos taken from that position.
Edges barely change with weather or with cars coming and going, but they shift
when the camera moves, so comparing fingerprints tells the positions apart.

Build the references with:  python -m scripts.make_layout_refs
"""

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from core.config import CONFIG_DIR

REFS_FILE = CONFIG_DIR / "layout_refs.npz"
FINGERPRINT_SIZE = (320, 180)  # (w, h): small enough to be fast, big enough to see lane lines

# Below this similarity the photo is not from any known camera. Measured on every 3rd PKLot
# photo: 4,138 of 4,139 matched the right camera, and apart from a few broken (glitched)
# UFPR05 frames every right-camera photo scored >= 0.28. Photos of a car park the app
# doesn't know (ACPDS, 293 photos) scored <= 0.20. The cut-off sits between the two.
MIN_SIMILARITY = 0.23


@dataclass
class LayoutMatch:
    layout: str | None  # file name in config/, or None when nothing fits
    similarity: float
    scores: dict[str, float]


def fingerprint(image_bgr: np.ndarray) -> np.ndarray:
    """Normalised edge-strength map of a photo."""
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY) if image_bgr.ndim == 3 else image_bgr
    gray = cv2.GaussianBlur(cv2.resize(gray, FINGERPRINT_SIZE), (5, 5), 0)
    edges = cv2.magnitude(cv2.Sobel(gray, cv2.CV_32F, 1, 0), cv2.Sobel(gray, cv2.CV_32F, 0, 1))
    return normalise(edges)


def normalise(a: np.ndarray) -> np.ndarray:
    a = a.astype(np.float32)
    return (a - a.mean()) / (a.std() + 1e-6)


def load_refs(path: str | Path = REFS_FILE) -> dict[str, np.ndarray]:
    with np.load(path) as data:
        return {name: data[name].astype(np.float32) for name in data.files}


def match_layout(image_bgr: np.ndarray, refs: dict[str, np.ndarray]) -> LayoutMatch:
    """Return the best-fitting layout, or layout=None if no reference is similar enough."""
    fp = fingerprint(image_bgr)
    scores = {name: float((fp * ref).mean()) for name, ref in refs.items()}
    best = max(scores, key=scores.get)
    ok = scores[best] >= MIN_SIMILARITY
    return LayoutMatch(best if ok else None, scores[best], scores)
