"""Load predefined parking-space regions.

A spaces file is JSON of the form:

{
  "image_size": [1280, 720],
  "spaces": [
    {"id": 1, "points": [[x1, y1], [x2, y2], [x3, y3], [x4, y4]]},
    ...
  ]
}

Points are polygon corners in pixel coordinates of an image of size `image_size`.
If an input frame has a different size, the points are scaled to fit it.
"""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class ParkingSpace:
    id: int
    points: np.ndarray  # shape (N, 2), int32


def load_spaces(path: str | Path) -> tuple[list[ParkingSpace], tuple[int, int] | None]:
    """Return (spaces, reference_image_size) from a JSON spaces file."""
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return parse_spaces(data)


def parse_spaces(data: dict) -> tuple[list[ParkingSpace], tuple[int, int] | None]:
    """Validate and read a layout object. Raises ValueError with a clear reason.

    Everything in the file is checked here, so a malformed upload is reported in the
    sidebar instead of crashing later inside the pipeline (e.g. while unpacking a
    one-number image_size).
    """
    if not isinstance(data, dict):
        raise ValueError("Layout file must be a JSON object.")
    if "spaces" not in data or not isinstance(data["spaces"], list):
        raise ValueError("Spaces file must contain a 'spaces' list.")

    spaces = []
    for i, s in enumerate(data["spaces"]):
        if not isinstance(s, dict):
            raise ValueError(f"Space #{i + 1} must be an object with 'points' and 'id'.")
        if "points" not in s:
            raise ValueError(f"Space #{i + 1} is missing 'points'.")
        try:
            pts = np.asarray(s["points"], dtype=np.float32)
        except (TypeError, ValueError) as e:
            raise ValueError(f"Space #{i + 1} has points that are not [x, y] numbers.") from e
        if pts.ndim != 2 or pts.shape[1] != 2 or len(pts) < 3:
            raise ValueError(f"Space #{i + 1} needs at least 3 [x, y] points.")
        if not np.isfinite(pts).all():
            raise ValueError(f"Space #{i + 1} has a non-finite coordinate.")
        raw_id = s.get("id", i + 1)
        if isinstance(raw_id, bool):
            raise ValueError(f"Space #{i + 1} has an invalid 'id'.")
        try:
            space_id = int(raw_id)
        except (TypeError, ValueError) as e:
            raise ValueError(f"Space #{i + 1} has an invalid 'id'.") from e
        spaces.append(ParkingSpace(id=space_id, points=pts))

    size = None
    if data.get("image_size") is not None:
        raw = data["image_size"]
        if not isinstance(raw, (list, tuple)) or len(raw) != 2:
            raise ValueError("'image_size' must be [width, height].")
        if any(isinstance(v, bool) or not isinstance(v, (int, np.integer)) or int(v) <= 0
               for v in raw):
            raise ValueError("'image_size' width and height must be positive whole numbers.")
        size = (int(raw[0]), int(raw[1]))
    return spaces, size


# How much the image aspect ratio may differ from the layout's before we warn (3%)
# and before we consider the layout unusable (10%).
ASPECT_WARN = 0.03
ASPECT_ERROR = 0.10


@dataclass
class LayoutFit:
    """Whether a layout can line up with a given image size."""

    severity: str        # "ok", "warn" or "error"
    message: str         # human-readable explanation (empty when severity == "ok")
    aspect_error: float  # relative aspect-ratio difference, 0.0 = identical framing


def check_layout_fit(
    ref_size: tuple[int, int] | None,
    frame_size: tuple[int, int],
) -> LayoutFit:
    """Compare the image the layout was drawn for with the image being analysed.

    A layout is a set of fixed pixel coordinates for ONE camera view. If the aspect
    ratio differs, no amount of scaling can make the boxes line up, so we say so
    instead of silently producing meaningless numbers.
    """
    if ref_size is None:
        return LayoutFit("ok", "", 0.0)

    ref_w, ref_h = ref_size
    fr_w, fr_h = frame_size
    if not ref_w or not ref_h or not fr_w or not fr_h:
        return LayoutFit("ok", "", 0.0)

    ref_ar = ref_w / ref_h
    fr_ar = fr_w / fr_h
    err = abs(fr_ar - ref_ar) / ref_ar

    if err <= ASPECT_WARN:
        return LayoutFit("ok", "", err)

    message = (
        f"{ref_w}×{ref_h} layout vs {fr_w}×{fr_h} image "
        f"({err * 100:.0f}% framing difference); boxes cannot line up."
    )
    return LayoutFit("error" if err >= ASPECT_ERROR else "warn", message, err)


def scale_spaces(
    spaces: list[ParkingSpace],
    ref_size: tuple[int, int] | None,
    frame_size: tuple[int, int],
    keep_aspect: bool = True,
) -> list[ParkingSpace]:
    """Scale space polygons from ref_size (w, h) to frame_size (w, h).

    With keep_aspect=True (the default) the layout is scaled by ONE factor and
    centred, so bay shapes are never distorted. Stretching x and y by different
    factors would turn square bays into rectangles as soon as the aspect ratio
    changes by a few percent.
    """
    if ref_size is None or tuple(ref_size) == tuple(frame_size):
        return [ParkingSpace(s.id, s.points.astype(np.int32)) for s in spaces]

    sx = frame_size[0] / ref_size[0]
    sy = frame_size[1] / ref_size[1]

    scaled = []
    for s in spaces:
        pts = s.points.astype(np.float32)
        if keep_aspect:
            factor = min(sx, sy)
            offset = np.array([
                (frame_size[0] - ref_size[0] * factor) / 2.0,
                (frame_size[1] - ref_size[1] * factor) / 2.0,
            ], dtype=np.float32)
            pts = pts * factor + offset
        else:
            pts = pts * np.array([sx, sy], dtype=np.float32)
        scaled.append(ParkingSpace(s.id, pts.astype(np.int32)))
    return scaled


def layout_fingerprint(
    spaces: list[ParkingSpace],
    ref_size: tuple[int, int] | None,
) -> str:
    """Short hash of a layout's actual geometry.

    Two different custom layouts can both have "100 bays"; the name and count alone
    cannot tell whether stored video results still belong to the current geometry.
    """
    payload = {
        "image_size": list(ref_size) if ref_size is not None else None,
        "spaces": [
            [int(s.id), np.round(np.asarray(s.points, dtype=np.float32), 3).tolist()]
            for s in spaces
        ],
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha1(raw).hexdigest()[:16]


def save_layout(spaces: list[ParkingSpace], image_size: tuple[int, int], path: str | Path) -> None:
    """Write spaces to a layout JSON file readable by load_spaces()."""
    data = {
        "image_size": [int(image_size[0]), int(image_size[1])],
        "spaces": [
            {"id": s.id, "points": np.asarray(s.points).round().astype(int).tolist()}
            for s in spaces
        ],
    }
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
