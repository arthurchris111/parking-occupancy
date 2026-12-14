"""Full per-frame pipeline: crop spaces -> classify -> count -> draw.

This file connects all the steps from the proposal's system workflow (§3.3).
The dashboard calls process_frame() once per image, or once per video frame.
"""

from dataclasses import dataclass

import numpy as np

from core.classify import OccupancyClassifier
from core.extract import crop_all, draw_results
from core.spaces import ParkingSpace, scale_spaces


# A dataclass is a simple container that groups related values under one name.
# Everything the dashboard needs to show for ONE frame is stored here.
@dataclass
class FrameResult:
    annotated: np.ndarray           # the image with red/green boxes drawn on it (BGR colour order)
    occupied: list[bool]            # status of each space, in the same order as the layout file
    space_ids: list[int]            # the ID number of each space
    total: int                      # total number of spaces
    n_occupied: int                 # number of occupied spaces
    n_available: int                # number of free spaces
    occupancy_pct: float            # occupied / total x 100
    availability_pct: float         # available / total x 100
    inference_ms: float             # time the model took to classify all spaces


def process_frame(
    frame: np.ndarray,
    spaces: list[ParkingSpace],
    ref_size: tuple[int, int] | None,
    classifier: OccupancyClassifier,
) -> FrameResult:
    # Step 1: make the parking-space coordinates fit this image.
    # The layout file was drawn for a certain image size (e.g. 1280x720). If the uploaded
    # image is a different size, the coordinates are stretched or shrunk to match.
    h, w = frame.shape[:2]  # OpenCV images are (height, width, channels)
    scaled = scale_spaces(spaces, ref_size, (w, h))

    # Step 2: cut out a small image for every parking space.
    crops = crop_all(frame, scaled)

    # Step 3: ask the model whether each small image contains a car.
    occupied = classifier.predict(crops)

    # Step 4: count the results (proposal §8.4).
    total = len(scaled)
    n_occ = sum(occupied)          # True counts as 1 and False as 0, so sum() counts occupied spaces
    n_avail = total - n_occ
    occ_pct = (n_occ / total * 100) if total else 0.0   # guard against dividing by zero

    # Step 5: draw the red/green boxes and return everything together.
    return FrameResult(
        annotated=draw_results(frame, scaled, occupied),
        occupied=occupied,
        space_ids=[s.id for s in scaled],
        total=total,
        n_occupied=n_occ,
        n_available=n_avail,
        occupancy_pct=occ_pct,
        availability_pct=100 - occ_pct if total else 0.0,
        inference_ms=classifier.last_inference_ms,
    )
