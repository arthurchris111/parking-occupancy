"""Crop individual parking spaces from a frame and draw results with OpenCV."""

import cv2
import numpy as np

from core.config import INPUT_SIZE
from core.spaces import ParkingSpace

# Colours are written as (Blue, Green, Red) because OpenCV stores images in BGR order,
# not the usual RGB. So (0, 0, 255) is pure red.
RED = (0, 0, 255)
GREEN = (0, 200, 0)


def _order_quad(points: np.ndarray) -> np.ndarray:
    """Return 4 corners in a fixed order: top-left, top-right, bottom-right, bottom-left.

    A layout may list the corners in any order (and clockwise or anticlockwise).
    The perspective warp only works if the corners are in a known order.
    """
    pts = np.asarray(points, dtype=np.float32).reshape(4, 2)
    s = pts.sum(axis=1)                  # x + y: smallest = top-left, largest = bottom-right
    d = pts[:, 0] - pts[:, 1]            # x - y: largest = top-right, smallest = bottom-left
    return np.array(
        [pts[np.argmin(s)], pts[np.argmax(d)], pts[np.argmax(s)], pts[np.argmin(d)]],
        dtype=np.float32,
    )


def _is_axis_aligned(points: np.ndarray, tolerance: float = 0.052) -> bool:
    """True when every edge is within ~3 degrees of horizontal or vertical.

    Such a bay is an upright rectangle, so cropping its bounding box is exact and no
    perspective warp (and no extra resampling) is needed.
    """
    pts = np.asarray(points, dtype=np.float32).reshape(-1, 2)
    for i in range(len(pts)):
        edge = pts[(i + 1) % len(pts)] - pts[i]
        dx, dy = abs(float(edge[0])), abs(float(edge[1]))
        if min(dx, dy) > tolerance * max(dx, dy):
            return False
    return True


def crop_space(
    frame: np.ndarray,
    space: ParkingSpace,
    warp: bool = True,
    out_size: int = INPUT_SIZE,
) -> np.ndarray | None:
    """Return the pixels of ONE parking space, or None if the space is outside the frame.

    With warp=True (the default) the 4 corners of the space are mapped onto a square
    of out_size x out_size. That way the model sees exactly the bay - upright, with
    no parts of the neighbouring cars - even when the bay is slanted in the photo.
    Without it we would take the upright bounding rectangle of a slanted bay, which
    contains up to twice as much area as the bay itself (neighbouring cars included).
    """
    h, w = frame.shape[:2]
    pts = np.asarray(space.points)

    if warp and len(pts) == 4:
        x, y, bw, bh = cv2.boundingRect(pts.astype(np.int32))
        if x >= w or y >= h or x + bw <= 0 or y + bh <= 0:
            return None  # the space is completely outside the image
        area = cv2.contourArea(pts.astype(np.float32))
        if area < 4:
            return None  # degenerate polygon (a line or a point, not an area)

        # An upright rectangle needs no warp. Cropping it directly avoids an extra
        # resampling step, so the model gets exactly the same pixels as in training.
        if _is_axis_aligned(pts):
            x0, y0 = max(x, 0), max(y, 0)
            x1, y1 = min(x + bw, w), min(y + bh, h)
            if x1 <= x0 or y1 <= y0:
                return None
            return frame[y0:y1, x0:x1].copy()

        src = _order_quad(pts)

        # Warp to the bay's OWN aspect ratio (long side = out_size). The final
        # 224x224 resize is left to core/transforms.preprocess, which is exactly what
        # training did, so the model sees the same kind of image it was trained on.
        width = (np.linalg.norm(src[1] - src[0]) + np.linalg.norm(src[2] - src[3])) / 2
        height = (np.linalg.norm(src[3] - src[0]) + np.linalg.norm(src[2] - src[1])) / 2
        factor = out_size / max(width, height, 1.0)
        out_w = max(1, int(round(width * factor)))
        out_h = max(1, int(round(height * factor)))

        dst = np.array(
            [[0, 0], [out_w - 1, 0], [out_w - 1, out_h - 1], [0, out_h - 1]],
            dtype=np.float32,
        )
        matrix = cv2.getPerspectiveTransform(src, dst)
        # BORDER_REPLICATE copies the edge pixels instead of adding black bars when a
        # bay is partly outside the photo (common for rows at the image border).
        return cv2.warpPerspective(
            frame, matrix, (out_w, out_h),
            flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE,
        )

    # Fallback for layouts with 3 or more than 4 points: use the upright rectangle.
    x, y, bw, bh = cv2.boundingRect(pts.astype(np.int32))
    x0, y0 = max(x, 0), max(y, 0)
    x1, y1 = min(x + bw, w), min(y + bh, h)
    if x1 <= x0 or y1 <= y0:
        return None
    return frame[y0:y1, x0:x1].copy()


def crop_all(
    frame: np.ndarray,
    spaces: list[ParkingSpace],
    warp: bool = True,
    out_size: int = INPUT_SIZE,
) -> list[np.ndarray | None]:
    # One crop per space, in the same order as the spaces list.
    return [crop_space(frame, s, warp=warp, out_size=out_size) for s in spaces]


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
