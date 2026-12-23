"""Find every car in a photo with a pretrained drone-view detector.

The layout + classifier only checks spaces that are in the map. This detector looks at
the whole photo, so it also finds cars in rows the map doesn't cover, and cars in photos
of car parks the app doesn't know.

Model: YOLO11s fine-tuned on VisDrone (aerial photos), by dronefreak on Hugging Face,
AGPL-3.0. Get it with:  python -m scripts.get_car_detector
Tested on 45 PKLot test photos: it found 99-100% of the cars in labelled spaces and put
no car on any labelled empty space. It finds cars only; it cannot see empty spaces.
"""

import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from core.config import MODELS_DIR
from core.extract import GREEN, RED
from core.spaces import ParkingSpace

# Kept in a sub-folder so the dashboard never lists it as an occupancy classifier.
DETECTOR_PATH = MODELS_DIR / "detector" / "visdrone_yolo11s.pt"
VEHICLE_CLASSES = ("car", "van", "truck", "bus")
CONFIDENCE = 0.35  # tested: drops tree-top false alarms, still finds 99%+ of parked cars
IMAGE_SIZE = 640  # tested: 1280 is 4x slower and no more accurate on these photos


@dataclass
class CarDetections:
    boxes: np.ndarray  # (N, 4) x1, y1, x2, y2 in pixels
    inference_ms: float
    n_outside: int | None = None  # cars outside the mapped spaces, set when there is a map
    free_guesses: np.ndarray | None = None  # (M, 4) guessed free spaces, see core/gaps.py

    @property
    def count(self) -> int:
        return len(self.boxes)

    def centres(self) -> np.ndarray:
        return np.column_stack([(self.boxes[:, 0] + self.boxes[:, 2]) / 2,
                                (self.boxes[:, 1] + self.boxes[:, 3]) / 2])


class CarDetector:
    def __init__(self, weights: str | Path = DETECTOR_PATH):
        if not Path(weights).exists():
            raise FileNotFoundError(f"{weights} is missing. Run: python -m scripts.get_car_detector")
        from ultralytics import YOLO  # imported here so the rest of the app works without it

        self.model = YOLO(str(weights))
        self.classes = [i for i, name in self.model.names.items() if name in VEHICLE_CLASSES]

    def detect(self, image_bgr: np.ndarray) -> CarDetections:
        start = time.perf_counter()
        r = self.model.predict(image_bgr, imgsz=IMAGE_SIZE, classes=self.classes,
                               conf=CONFIDENCE, verbose=False)[0]
        boxes = r.boxes.xyxy.cpu().numpy() if len(r.boxes) else np.zeros((0, 4), np.float32)
        return CarDetections(boxes, (time.perf_counter() - start) * 1000)


def outside_spaces(cars: CarDetections, spaces: list[ParkingSpace]) -> np.ndarray:
    """Boolean mask: True for cars whose centre is not inside any mapped space."""
    mask = np.ones(cars.count, dtype=bool)
    for i, (x, y) in enumerate(cars.centres()):
        for s in spaces:
            if cv2.pointPolygonTest(s.points.astype(np.float32), (float(x), float(y)), False) >= 0:
                mask[i] = False
                break
    return mask


def draw_boxes(image_bgr: np.ndarray, boxes: np.ndarray, colour, alpha: float = 0.35) -> np.ndarray:
    """See-through filled boxes with a solid border, like the spaces, on a copy of the image."""
    overlay, out = image_bgr.copy(), image_bgr.copy()
    for x1, y1, x2, y2 in boxes.astype(int):
        cv2.rectangle(overlay, (x1, y1), (x2, y2), colour, cv2.FILLED)
    cv2.addWeighted(overlay, alpha, out, 1 - alpha, 0, out)
    thickness = max(1, round(min(out.shape[:2]) / 400))  # thicker lines on big photos
    for x1, y1, x2, y2 in boxes.astype(int):
        cv2.rectangle(out, (x1, y1), (x2, y2), colour, thickness, cv2.LINE_AA)
    return out


def draw_cars(image_bgr: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    """Each car drawn like an occupied space: red."""
    return draw_boxes(image_bgr, boxes, RED)


def draw_guesses(image_bgr: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    """Each guessed free space drawn like a free space: green."""
    return draw_boxes(image_bgr, boxes, GREEN)
