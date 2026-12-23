"""Smoke tests for the core pipeline using a synthetic image (no dataset or model needed)."""

import cv2
import numpy as np
import pytest

from core.classify import OccupancyClassifier
from core.extract import crop_space
from core.pipeline import process_frame
from core.spaces import (ParkingSpace, layout_fingerprint, parse_spaces, scale_spaces)


def make_spaces():
    data = {"image_size": [400, 200], "spaces": [
        {"id": 1, "points": [[10, 10], [110, 10], [110, 190], [10, 190]]},
        {"id": 2, "points": [[150, 10], [250, 10], [250, 190], [150, 190]]},
    ]}
    return parse_spaces(data)


def make_frame():
    frame = np.full((200, 400, 3), 90, np.uint8)  # plain grey tarmac
    # draw a "car" with lots of edges in space 1
    cv2.rectangle(frame, (25, 30), (95, 170), (30, 30, 160), -1)
    for y in range(40, 170, 12):
        cv2.line(frame, (25, y), (95, y), (220, 220, 220), 2)
    return frame


def test_parse_rejects_bad_polygon():
    with pytest.raises(ValueError):
        parse_spaces({"spaces": [{"id": 1, "points": [[0, 0], [1, 1]]}]})


@pytest.mark.parametrize("bad", [
    {"image_size": [1280], "spaces": []},
    {"image_size": "1280x720", "spaces": []},
    {"image_size": [1280, -1], "spaces": []},
    {"image_size": [1280, True], "spaces": []},
    {"image_size": [1280, 720], "spaces": [1]},
    {"image_size": [1280, 720], "spaces": ["not a space"]},
    {"image_size": [1280, 720], "spaces": [{"id": 1}]},
    {"image_size": [1280, 720], "spaces": [{"id": 1, "points": [[0, 0], [1, 1]]}]},
    {"image_size": [1280, 720], "spaces": [{"id": "x", "points": [[0, 0], [9, 0], [9, 9]]}]},
    {"image_size": [1280, 720], "spaces": [{"id": 1, "points": [[0, 0], [9, "a"], [9, 9]]}]},
    {"image_size": [1280, 720], "spaces": [{"id": 1, "points": [[0, 0], [9, float("nan")], [9, 9]]}]},
    {"not_spaces": []},
    [1, 2, 3],
])
def test_parse_spaces_rejects_malformed_layouts_with_value_error(bad):
    # Must be a clear ValueError (shown in the sidebar), never a later TypeError/unpack crash.
    with pytest.raises(ValueError):
        parse_spaces(bad)


def test_layout_fingerprint_changes_when_geometry_changes():
    data = {"image_size": [100, 100], "spaces": [
        {"id": 1, "points": [[10, 10], [20, 10], [20, 20], [10, 20]]},
    ]}
    spaces, size = parse_spaces(data)
    original = layout_fingerprint(spaces, size)
    assert original == layout_fingerprint(parse_spaces(data)[0], size)

    moved = {"image_size": [100, 100], "spaces": [
        {"id": 1, "points": [[11, 10], [21, 10], [21, 20], [11, 20]]},
    ]}
    assert layout_fingerprint(*parse_spaces(moved)) != original


def test_scale_spaces():
    spaces, ref = make_spaces()
    scaled = scale_spaces(spaces, ref, (800, 400))
    assert scaled[0].points[1].tolist() == [220, 20]


def test_crop_outside_frame_returns_none():
    space = ParkingSpace(1, np.array([[500, 500], [600, 500], [600, 600]], np.int32))
    assert crop_space(np.zeros((100, 100, 3), np.uint8), space) is None


def test_process_frame_counts():
    spaces, ref = make_spaces()
    r = process_frame(make_frame(), spaces, ref, OccupancyClassifier(None))
    assert r.total == 2
    assert r.occupied == [True, False]
    assert (r.n_occupied, r.n_available) == (1, 1)
    assert r.occupancy_pct == 50.0
    assert r.annotated.shape == (200, 400, 3)

def test_layout_fit_flags_wrong_aspect():
    from core.spaces import check_layout_fit

    same = check_layout_fit((1280, 720), (1920, 1080))
    assert same.severity == "ok"          # same framing, just a bigger photo

    wrong = check_layout_fit((551, 556), (678, 452))
    assert wrong.severity == "error"
    assert "cannot line up" in wrong.message


def test_scale_spaces_keeps_shape_when_aspect_differs():
    # A square bay must stay square even when the layout is applied to a wider image.
    spaces, ref = parse_spaces({
        "image_size": [100, 100],
        "spaces": [{"id": 1, "points": [[10, 10], [20, 10], [20, 20], [10, 20]]}],
    })
    scaled = scale_spaces(spaces, ref, (400, 100))
    pts = scaled[0].points
    width = pts[1][0] - pts[0][0]
    height = pts[2][1] - pts[1][1]
    assert abs(int(width) - int(height)) <= 1   # no stretching


def test_crop_space_warp_keeps_bay_aspect():
    from core.config import INPUT_SIZE

    # A slanted 100 x 70 bay must come back with its own proportions (long side 224),
    # not squashed into a square and not widened by its bounding box.
    cx, cy, length, width, theta = 150.0, 150.0, 100.0, 70.0, np.radians(30)
    u = np.array([np.cos(theta), np.sin(theta)])
    v = np.array([-np.sin(theta), np.cos(theta)])
    pts = np.array([
        cx - length / 2 * u[0] - width / 2 * v[0], cy - length / 2 * u[1] - width / 2 * v[1],
        cx + length / 2 * u[0] - width / 2 * v[0], cy + length / 2 * u[1] - width / 2 * v[1],
        cx + length / 2 * u[0] + width / 2 * v[0], cy + length / 2 * u[1] + width / 2 * v[1],
        cx - length / 2 * u[0] + width / 2 * v[0], cy - length / 2 * u[1] + width / 2 * v[1],
    ]).reshape(4, 2)
    crop = crop_space(np.full((300, 300, 3), 90, np.uint8), ParkingSpace(1, pts), warp=True)
    assert crop is not None
    h, w = crop.shape[:2]
    assert max(h, w) == INPUT_SIZE
    assert abs(max(w, h) / min(w, h) - 100 / 70) < 0.05


def test_crop_space_ignores_neighbour():
    # Two touching bays: the warped crop must not contain the neighbour's markings.
    frame = np.full((100, 200, 3), 0, np.uint8)
    left = ParkingSpace(1, np.array([[10, 10], [90, 10], [90, 90], [10, 90]]))
    cv2.rectangle(frame, (10, 10), (90, 90), (255, 255, 255), -1)   # left bay: bright
    crop = crop_space(frame, left, warp=True)
    assert crop is not None
    assert crop.mean() > 240          # mostly the left bay, not the black neighbour
