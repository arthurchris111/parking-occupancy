"""Read images the way a browser shows them, with EXIF orientation applied.

A phone photo is usually stored sideways: the pixels are rotated and an EXIF tag says
how far to turn them back. OpenCV's imdecode() ignores that tag (different versions
disagree), so a portrait photo reached the pipeline rotated: the layout shape check
rejected it ("This layout was drawn for a 1280x720 image, but this image is 720x1280")
even though the scene matcher had recognised the camera, and any marked bays would have
been drawn sideways.

The fix is explicit and version-independent:
  1. read the orientation tag ourselves,
  2. remove the EXIF block from the bytes so OpenCV cannot apply it a second time,
  3. decode,
  4. rotate once, exactly as the tag says.

Only JPEG can carry this tag; PNG and BMP pass through untouched.
"""

from pathlib import Path

import cv2
import numpy as np

# The eight values of the EXIF Orientation tag (0x0112) and what each means:
#   1 as stored   2 mirror left-right   3 rotate 180   4 mirror top-bottom
#   5 transpose   6 rotate 90 CW        7 transverse   8 rotate 90 CCW
NORMAL = 1
_EXIF_HEADER = b"Exif\x00\x00"
_ORIENTATION_TAG = 0x0112
_SHORT = 3


def _exif_segment(raw: bytes) -> tuple[int, int] | None:
    """Find the APP1/Exif segment of a JPEG.

    Returns (start, length) where start is the index of the 0xFF marker byte and length
    is the segment's own length field (which counts itself but not the marker). Returns
    None when the file is not a JPEG or has no Exif block.
    """
    if not raw.startswith(b"\xff\xd8"):          # JPEG images start with SOI
        return None

    i = 2
    while i + 4 <= len(raw):
        if raw[i] != 0xFF:
            return None
        marker = raw[i + 1]
        if marker == 0xDA:                        # start of image data: metadata is over
            return None
        if marker == 0x01 or 0xD0 <= marker <= 0xD9:   # markers without a length field
            i += 2
            continue
        length = int.from_bytes(raw[i + 2:i + 4], "big")
        if marker == 0xE1 and raw[i + 4:i + 10] == _EXIF_HEADER:
            return i, length
        i += 2 + length
    return None


def _orientation_from_tiff(tiff: bytes) -> int:
    """Read tag 0x0112 from the TIFF structure inside the Exif block."""
    if len(tiff) < 8:
        return NORMAL
    if tiff[:2] == b"II":
        byte_order = "little"
    elif tiff[:2] == b"MM":
        byte_order = "big"
    else:
        return NORMAL
    if int.from_bytes(tiff[2:4], byte_order) != 42:   # magic number of a TIFF header
        return NORMAL

    ifd = int.from_bytes(tiff[4:8], byte_order)
    if ifd + 2 > len(tiff):
        return NORMAL
    entries = int.from_bytes(tiff[ifd:ifd + 2], byte_order)

    for n in range(entries):
        entry = ifd + 2 + 12 * n
        if entry + 12 > len(tiff):
            break
        tag = int.from_bytes(tiff[entry:entry + 2], byte_order)
        if tag != _ORIENTATION_TAG:
            continue
        kind = int.from_bytes(tiff[entry + 2:entry + 4], byte_order)
        count = int.from_bytes(tiff[entry + 4:entry + 8], byte_order)
        if kind == _SHORT and count >= 1:
            value = int.from_bytes(tiff[entry + 8:entry + 10], byte_order)
            return value if 1 <= value <= 8 else NORMAL
    return NORMAL


def exif_orientation(raw: bytes) -> int:
    """The EXIF orientation of an encoded image (1 = as stored, which is the default)."""
    segment = _exif_segment(raw)
    if segment is None:
        return NORMAL
    start, length = segment
    # Skip the marker (2), the length field (2) and the "Exif\\0\\0" header (6).
    return _orientation_from_tiff(raw[start + 10:start + 2 + length])


def strip_exif(raw: bytes) -> bytes:
    """Return the image bytes without their Exif block (other metadata is kept)."""
    segment = _exif_segment(raw)
    if segment is None:
        return raw
    start, length = segment
    return raw[:start] + raw[start + 2 + length:]


def orient(image: np.ndarray, orientation: int) -> np.ndarray:
    """Rotate or mirror an image to undo one EXIF orientation value."""
    if orientation == 1:
        return image
    if orientation == 2:
        return cv2.flip(image, 1)              # mirror left-right
    if orientation == 3:
        return cv2.rotate(image, cv2.ROTATE_180)
    if orientation == 4:
        return cv2.flip(image, 0)              # mirror top-bottom
    if orientation == 5:
        return cv2.transpose(image)
    if orientation == 6:
        return cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE)
    if orientation == 7:
        return cv2.flip(cv2.transpose(image), -1)
    if orientation == 8:
        return cv2.rotate(image, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return image


def decode_image(raw: bytes) -> np.ndarray | None:
    """Decode uploaded image bytes to a BGR image, upright. None if unreadable."""
    if not raw:
        return None
    orientation = exif_orientation(raw)
    buffer = np.frombuffer(strip_exif(raw), dtype=np.uint8)
    try:
        image = cv2.imdecode(buffer, cv2.IMREAD_COLOR)
    except cv2.error:              # some OpenCV versions raise instead of returning None
        return None
    if image is None:
        return None
    return orient(image, orientation)


def read_image(path: str | Path) -> np.ndarray | None:
    """Read an image file from disk, upright. None if unreadable."""
    try:
        raw = Path(path).read_bytes()
    except OSError:
        return None
    return decode_image(raw)
