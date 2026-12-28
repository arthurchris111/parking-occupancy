"""Tests for EXIF-aware image loading.

A phone photo is stored sideways with an EXIF tag saying how to turn it back. OpenCV
ignores that tag in imdecode(), which made portrait uploads fail the layout check.
"""

import cv2
import numpy as np

from core.imageio import decode_image, exif_orientation, orient, strip_exif


def jpeg_with_orientation(image: np.ndarray, orientation: int, byte_order: str = "little") -> bytes:
    """Encode an image as JPEG carrying a minimal EXIF block with the given orientation."""
    ok, buf = cv2.imencode(".jpg", image)
    assert ok
    body = buf.tobytes()

    order = byte_order
    tiff = (
        (b"II" if byte_order == "little" else b"MM")
        + (42).to_bytes(2, order)
        + (8).to_bytes(4, order)
        + (1).to_bytes(2, order)                                  # one IFD entry
        + (0x0112).to_bytes(2, order) + (3).to_bytes(2, order)    # Orientation, SHORT
        + (1).to_bytes(4, order)
        + orientation.to_bytes(2, order) + b"\x00\x00"
        + (0).to_bytes(4, order)                                  # no next IFD
    )
    payload = b"Exif\x00\x00" + tiff
    app1 = b"\xff\xe1" + (len(payload) + 2).to_bytes(2, "big") + payload
    return body[:2] + app1 + body[2:]


def marked_image(h: int = 20, w: int = 40) -> np.ndarray:
    """A dark image with one bright pixel in the top-left corner, to follow mirroring."""
    image = np.zeros((h, w, 3), np.uint8)
    image[0, 0] = (255, 255, 255)
    return image


def test_orientation_is_read_from_the_exif_block():
    raw = jpeg_with_orientation(marked_image(), 6)
    assert exif_orientation(raw) == 6
    assert exif_orientation(cv2.imencode(".jpg", marked_image())[1].tobytes()) == 1
    assert exif_orientation(b"not an image") == 1


def test_big_endian_exif_is_read_too():
    assert exif_orientation(jpeg_with_orientation(marked_image(), 8, "big")) == 8


def test_strip_exif_removes_the_tag_but_keeps_a_valid_jpeg():
    raw = jpeg_with_orientation(marked_image(), 6)
    stripped = strip_exif(raw)
    assert exif_orientation(stripped) == 1
    assert stripped != raw
    assert cv2.imdecode(np.frombuffer(stripped, np.uint8), cv2.IMREAD_COLOR) is not None


def test_decode_applies_rotation_and_swaps_dimensions():
    raw = jpeg_with_orientation(marked_image(), 6)          # 90 degrees clockwise
    image = decode_image(raw)
    assert image.shape[:2] == (40, 20), "a 90 degree rotation must swap height and width"
    # The bright corner moves from top-left to top-right.
    assert image[0, -1].mean() > 200


def test_decode_without_a_tag_keeps_the_image_as_stored():
    raw = cv2.imencode(".jpg", marked_image())[1].tobytes()
    image = decode_image(raw)
    assert image.shape[:2] == (20, 40)
    assert image[0, 0].mean() > 200


def test_mirroring_orientations():
    image = marked_image()
    assert orient(image, 2)[0, -1].mean() > 200          # mirror left-right
    assert orient(image, 4)[-1, 0].mean() > 200          # mirror top-bottom
    assert orient(image, 3)[-1, -1].mean() > 200         # rotate 180
    assert orient(image, 5).shape[:2] == (40, 20)        # transpose
    assert orient(image, 7).shape[:2] == (40, 20)        # transverse
    assert orient(image, 8).shape[:2] == (40, 20)        # rotate 90 counter-clockwise


def test_png_and_garbage():
    ok, buf = cv2.imencode(".png", marked_image())
    assert ok
    assert decode_image(buf.tobytes()).shape[:2] == (20, 40)
    assert decode_image(b"") is None
    assert decode_image(b"\xff\xd8 truncated") is None
