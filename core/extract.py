"""Crop individual parking spaces from a frame and draw results with OpenCV."""

import cv2
import numpy as np

from core.spaces import ParkingSpace

# Colours are written as (Blue, Green, Red) because OpenCV stores images in BGR order,
# not the usual RGB. So (0, 0, 255) is pure red.
RED = (0, 0, 255)
GREEN = (0, 200, 0)


def crop_space(frame: np.ndarray, space: ParkingSpace) -> np.ndarray | None:
    """Return the axis-aligned crop around a space's polygon, or None if empty."""
    h, w = frame.shape[:2]

    # Parking spaces are often slanted (not perfect rectangles). boundingRect finds the
    # smallest upright rectangle that fully contains the slanted shape.
    # x, y = top-left corner; bw, bh = width and height of that rectangle.
    x, y, bw, bh = cv2.boundingRect(space.points)

    # Make sure the rectangle does not go outside the image edges.
    x0, y0 = max(x, 0), max(y, 0)
    x1, y1 = min(x + bw, w), min(y + bh, h)
    if x1 <= x0 or y1 <= y0:
        return None  # the space is completely outside the image

    # An image is a NumPy array indexed as [rows (y), columns (x)].
    # .copy() makes an independent image so later drawing cannot change it.
    return frame[y0:y1, x0:x1].copy()


def crop_all(frame: np.ndarray, spaces: list[ParkingSpace]) -> list[np.ndarray | None]:
    # One crop per space, in the same order as the spaces list.
    return [crop_space(frame, s) for s in spaces]


def draw_results(
    frame: np.ndarray,
    spaces: list[ParkingSpace],
    occupied: list[bool],
    alpha: float = 0.35,
) -> np.ndarray:
    """Overlay red (occupied) / green (vacant) polygons on a copy of the frame."""
    overlay = frame.copy()  # layer for the filled coloured shapes
    out = frame.copy()      # final image (we never change the original frame)

    # 1) Fill every space with red or green on the overlay layer.
    for space, occ in zip(spaces, occupied):
        colour = RED if occ else GREEN
        cv2.fillPoly(overlay, [space.points], colour)

    # 2) Blend the overlay with the image: 35% colour + 65% original photo,
    #    so the cars are still visible under the colour.
    cv2.addWeighted(overlay, alpha, out, 1 - alpha, 0, out)

    # 3) Draw a solid border and the space number on top of each space.
    for space, occ in zip(spaces, occupied):
        colour = RED if occ else GREEN
        cv2.polylines(out, [space.points], isClosed=True, color=colour, thickness=2)
        cx, cy = space.points.mean(axis=0).astype(int)  # centre of the space = average of its corners
        cv2.putText(out, str(space.id), (cx - 8, cy + 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    return out
