import numpy as np
import pytest

from core.cars import DETECTOR_PATH, CarDetections, CarDetector, draw_cars, outside_spaces
from core.spaces import ParkingSpace


def square(id_, x, y, size=10):
    return ParkingSpace(id_, np.array([[x, y], [x + size, y], [x + size, y + size], [x, y + size]], np.int32))


def test_outside_spaces_marks_only_cars_not_in_a_space():
    spaces = [square(1, 0, 0), square(2, 20, 0)]
    cars = CarDetections(np.array([[2, 2, 8, 8],      # centre (5, 5): inside space 1
                                   [22, 2, 28, 8],    # inside space 2
                                   [50, 50, 60, 60]],  # nowhere near a space
                                  np.float32), inference_ms=1.0)
    assert outside_spaces(cars, spaces).tolist() == [False, False, True]


def test_outside_spaces_with_no_cars():
    cars = CarDetections(np.zeros((0, 4), np.float32), inference_ms=1.0)
    assert outside_spaces(cars, [square(1, 0, 0)]).size == 0


def test_draw_cars_leaves_the_original_untouched():
    img = np.zeros((100, 100, 3), np.uint8)
    out = draw_cars(img, np.array([[10, 10, 40, 40]], np.float32))
    assert img.sum() == 0 and out.sum() > 0


@pytest.mark.skipif(not DETECTOR_PATH.exists(), reason="detector not downloaded")
def test_detector_runs_on_a_blank_image():
    cars = CarDetector().detect(np.full((360, 640, 3), 128, np.uint8))
    assert cars.boxes.shape[1] == 4 and cars.inference_ms > 0
