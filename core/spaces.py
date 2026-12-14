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
    if "spaces" not in data or not isinstance(data["spaces"], list):
        raise ValueError("Spaces file must contain a 'spaces' list.")

    spaces = []
    for i, s in enumerate(data["spaces"]):
        pts = np.asarray(s["points"], dtype=np.float32)
        if pts.ndim != 2 or pts.shape[1] != 2 or len(pts) < 3:
            raise ValueError(f"Space {s.get('id', i)} needs at least 3 [x, y] points.")
        spaces.append(ParkingSpace(id=int(s.get("id", i + 1)), points=pts))

    size = tuple(data["image_size"]) if "image_size" in data else None
    return spaces, size


def scale_spaces(
    spaces: list[ParkingSpace],
    ref_size: tuple[int, int] | None,
    frame_size: tuple[int, int],
) -> list[ParkingSpace]:
    """Scale space polygons from ref_size (w, h) to frame_size (w, h)."""
    if ref_size is None or tuple(ref_size) == tuple(frame_size):
        return [ParkingSpace(s.id, s.points.astype(np.int32)) for s in spaces]

    sx = frame_size[0] / ref_size[0]
    sy = frame_size[1] / ref_size[1]
    scale = np.array([sx, sy], dtype=np.float32)
    return [ParkingSpace(s.id, (s.points * scale).astype(np.int32)) for s in spaces]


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
