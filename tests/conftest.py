"""Shared fixtures: a tiny synthetic dataset in PKLot's folder/XML format."""

from pathlib import Path

import cv2
import numpy as np
import pytest

SPACES = [(10, 10, 60, 90), (80, 10, 60, 90), (150, 10, 60, 90), (220, 10, 60, 90)]  # x, y, w, h


def draw_frame(occupied: list[bool]) -> np.ndarray:
    frame = np.full((120, 300, 3), 95, np.uint8)
    for (x, y, w, h), occ in zip(SPACES, occupied):
        if occ:  # a "car": coloured block with strong edges
            cv2.rectangle(frame, (x + 6, y + 8), (x + w - 6, y + h - 8), (40, 40, 170), -1)
            for yy in range(y + 14, y + h - 8, 10):
                cv2.line(frame, (x + 6, yy), (x + w - 6, yy), (230, 230, 230), 2)
    return frame


def annotation_xml(occupied: list[bool | None]) -> str:
    spaces = []
    for i, ((x, y, w, h), occ) in enumerate(zip(SPACES, occupied), 1):
        attr = "" if occ is None else f' occupied="{int(occ)}"'
        pts = [(x, y), (x + w, y), (x + w, y + h), (x, y + h)]
        contour = "".join(f'<point x="{px}" y="{py}" />' for px, py in pts)
        spaces.append(f'<space id="{i}"{attr}><contour>{contour}</contour></space>')
    return f'<?xml version="1.0"?><parking id="test">{"".join(spaces)}</parking>'


@pytest.fixture
def fake_pklot(tmp_path: Path) -> Path:
    """2 lots x 6 days x 2 images, PKLot layout: <root>/<LOT>/<Weather>/<date>/<ts>.jpg|.xml"""
    root = tmp_path / "PKLot"
    rng = np.random.default_rng(0)
    for lot in ("LOTA", "LOTB"):
        for d in range(1, 7):
            day = root / lot / ("Sunny" if d % 2 else "Rainy") / f"2012-10-{d:02d}"
            day.mkdir(parents=True)
            for t in range(2):
                occ = [bool(v) for v in rng.integers(0, 2, len(SPACES))]
                stem = f"2012-10-{d:02d}_10_0{t}_00"
                cv2.imwrite(str(day / f"{stem}.jpg"), draw_frame(occ))
                (day / f"{stem}.xml").write_text(annotation_xml(occ))
    return root
