"""Smoke tests for the core pipeline using a synthetic image (no dataset or model needed)."""

import cv2
import numpy as np
import pytest

from core.classify import OccupancyClassifier
from core.extract import crop_space
from core.pipeline import process_frame
from core.spaces import ParkingSpace, parse_spaces, scale_spaces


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
