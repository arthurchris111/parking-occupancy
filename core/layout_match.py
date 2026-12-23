"""Decide which layout belongs to a photo, by matching the scene itself.

A layout is a set of fixed pixel coordinates for ONE camera view, so the question
"which layout is this photo?" is the question "was this taken from the same camera?".

We answer it by comparing the uploaded photo with a small reference thumbnail saved next
to each layout, using ORB keypoints and a RANSAC homography. If the two images really show
the same scene, many keypoints agree on one consistent perspective change; if they show a
different car park, almost none do. Measured on the project's own photos:

    identical image                        1.000
    same camera, different frame (jpeg)    0.651
    same camera, 2x digital zoom           0.155
    different camera, similar car park     0.003

The score is inliers / keypoints, so it does not depend on image size or resolution.

Reference thumbnails live in config/references/<layout-name>.jpg and are created with
scripts/make_reference.py. A layout without a reference simply cannot be auto-matched; the
dashboard keeps working exactly as before for those.
"""

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from core.config import CONFIG_DIR

REFERENCE_DIR = CONFIG_DIR / "references"

# Both images are downscaled to this longest side before matching: fast, and the keypoint
# count stays comparable between a phone photo and a 4K screenshot.
MATCH_MAX_SIDE = 560

# Confidence = matching keypoints / total keypoints. Anything at or above MATCH_STRONG is
# treated as "same camera"; below MATCH_WEAK as "certainly a different scene".
MATCH_STRONG = 0.12
MATCH_WEAK = 0.05

MIN_INLIERS = 25          # a handful of coincidental matches is not evidence
_RATIO_TEST = 0.75        # Lowe's ratio test for ambiguous descriptors


@dataclass(frozen=True)
class LayoutMatch:
    name: str
    confidence: float     # inliers / keypoints, 0.0 - 1.0
    inliers: int

    @property
    def is_strong(self) -> bool:
        return self.confidence >= MATCH_STRONG and self.inliers >= MIN_INLIERS


def reference_paths(layout_path: str | Path) -> list[Path]:
    """Every reference thumbnail for a layout.

    The main file is <layout-stem>.jpg (or .png). Extra views of the same camera (for
    example an older frame with a different season/zoom) can be added as
    <layout-stem>_<variant>.jpg; any one of them is enough to recognise the view.
    """
    layout_path = Path(layout_path)
    stem = layout_path.stem
    found: list[Path] = []
    for candidate in (
        REFERENCE_DIR / f"{stem}.jpg",
        REFERENCE_DIR / f"{stem}.png",
        layout_path.with_name(f"{stem}_reference.jpg"),
    ):
        if candidate.is_file():
            found.append(candidate)
    for pattern in (f"{stem}_*.jpg", f"{stem}_*.jpeg", f"{stem}_*.png"):
        for candidate in sorted(REFERENCE_DIR.glob(pattern)):
            if candidate.is_file() and candidate not in found:
                found.append(candidate)
    return found


def reference_path(layout_path: str | Path) -> Path | None:
    """The main reference thumbnail for a layout, or None if there is no file yet."""
    paths = reference_paths(layout_path)
    return paths[0] if paths else None


def resize_for_match(img: np.ndarray, max_side: int = MATCH_MAX_SIDE) -> np.ndarray:
    h, w = img.shape[:2]
    factor = max_side / max(h, w, 1)
    if factor >= 1:
        return img
    return cv2.resize(img, (max(1, int(w * factor)), max(1, int(h * factor))),
                      interpolation=cv2.INTER_AREA)


def scene_confidence(image: np.ndarray, reference: np.ndarray) -> tuple[float, int]:
    """Return (confidence 0-1, inlier count) for "same scene as this reference"."""
    query = resize_for_match(_to_gray(image))
    ref = resize_for_match(_to_gray(reference))

    orb = cv2.ORB_create(nfeatures=1500, scaleFactor=1.2, nlevels=8)
    kp_q, des_q = orb.detectAndCompute(query, None)
    kp_r, des_r = orb.detectAndCompute(ref, None)
    if des_q is None or des_r is None or len(kp_q) < 8 or len(kp_r) < 8:
        return 0.0, 0

    matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
    pairs = matcher.knnMatch(des_q, des_r, k=2)
    good = [a for a, b in (p for p in pairs if len(p) == 2) if a.distance < _RATIO_TEST * b.distance]
    if len(good) < 4:
        return 0.0, 0

    src = np.float32([kp_q[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    dst = np.float32([kp_r[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
    _, mask = cv2.findHomography(src, dst, cv2.RANSAC, 5.0)
    inliers = int(mask.sum()) if mask is not None else 0

    confidence = inliers / max(min(len(kp_q), len(kp_r)), 1)
    return float(confidence), inliers


def match_layouts(
    frame: np.ndarray,
    layouts: dict[str, str | Path],
    references: dict[str, Path] | None = None,
) -> list[LayoutMatch]:
    """Score every layout that has a reference image, best first (one entry per layout)."""
    best: dict[str, LayoutMatch] = {}
    for name, layout_path in layouts.items():
        override = (references or {}).get(name)
        if override is not None:
            candidates = ([Path(override)] if isinstance(override, (str, Path))
                          else [Path(v) for v in override])
        else:
            candidates = reference_paths(layout_path)
        for ref_path in candidates:
            reference = cv2.imread(str(ref_path))
            if reference is None:
                continue
            confidence, inliers = scene_confidence(frame, reference)
            match = LayoutMatch(name=name, confidence=confidence, inliers=inliers)
            if name not in best or (match.confidence, match.inliers) > (best[name].confidence, best[name].inliers):
                best[name] = match
    return sorted(best.values(), key=lambda m: (m.confidence, m.inliers), reverse=True)


def best_from_ranked(ranked: list[LayoutMatch]) -> LayoutMatch | None:
    """Pick the winner from an already-scored list (see match_layouts)."""
    if not ranked or not ranked[0].is_strong:
        return None
    # Refuse to choose when the top two are indistinguishable: a coin flip would be worse
    # than asking the user to mark the view.
    if len(ranked) > 1 and ranked[1].is_strong and ranked[0].inliers < 2 * ranked[1].inliers:
        return None
    return ranked[0]


def save_reference(image: np.ndarray, layout_path: str | Path, max_side: int = 720,
                   variant: str | None = None) -> Path:
    """Write a reference thumbnail for one layout.

    Without variant this is the main <stem>.jpg; with variant it is <stem>_<variant>.jpg,
    an additional recognised view for the same layout.
    """
    REFERENCE_DIR.mkdir(parents=True, exist_ok=True)
    stem = Path(layout_path).stem
    name = f"{stem}_{variant}.jpg" if variant else f"{stem}.jpg"
    out = REFERENCE_DIR / name
    thumb = resize_for_match(image, max_side)
    ok = cv2.imwrite(str(out), thumb, [cv2.IMWRITE_JPEG_QUALITY, 85])
    if not ok:
        raise OSError(f"Could not write reference image: {out}")
    return out


def _to_gray(img: np.ndarray) -> np.ndarray:
    if img.ndim == 2:
        return img
    return cv2.cvtColor(img[:, :, :3], cv2.COLOR_BGR2GRAY)
