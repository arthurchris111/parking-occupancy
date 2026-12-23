"""Detect parking bays directly in a photo, without a saved layout.

The fixed-layout pipeline is exact when the camera view is known, but every new
camera position needs its own polygons. This module is the automatic fallback: a
YOLO26 oriented-slot detector (exported to ONNX) looks at the whole frame and
returns one box per parking bay, already labelled vacant or occupied.

It is deliberately conservative. Overhead/fixed-camera views of marked parking
rows are detected well; heavily angled photos make the detector draw overlapping
boxes that do not follow the bays. Those results are rejected by _quality_issue()
instead of being shown as numbers. In particular, a different perspective is a
geometry problem, not something an occupancy classifier can be retrained to fix.

Model: simahanyan/parking-lot-yolo26m (Hugging Face), exported to ONNX.
See models/README.md for source, hash and licence notes.
"""

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from core.config import MODELS_DIR
from core.extract import draw_results
from core.pipeline import FrameResult
from core.spaces import ParkingSpace

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = MODELS_DIR / "parking_lot.onnx"

# The detector was trained on 1280x720 parking-lot frames. 1280 on the longest side
# keeps small bays visible while staying around a second per photo on a CPU.
INPUT_MAX_SIDE = 1280
STRIDE = 32
PAD_VALUE = 114                  # grey fill, same value the detector was exported with

# Confidence / shape / overlap gates. Values checked against the PKLot test frames:
# 0.65 keeps essentially every true bay (recall ~1.0) while rejecting most noise.
CONF_THRESHOLD = 0.65
ASPECT_BAND = (0.5, 1.5)         # keep boxes within 0.5x..1.5x the median aspect ratio
MAX_OVERLAP_FRACTION = 0.25      # reject when >25% of boxes overlap other boxes (IoU>0.2)
MIN_SLOTS = 3                    # a parking-lot photo should show at least a few bays
MAX_RAW_DETECTIONS = 800         # never annotate a runaway detection list


class DetectorUnavailable(RuntimeError):
    """The ONNX model or onnxruntime is missing, so automatic mode cannot run."""


@dataclass(frozen=True)
class DetectedSlot:
    box: tuple[float, float, float, float]   # x1, y1, x2, y2 in original pixels
    occupied: bool
    confidence: float


@dataclass
class AutoResult:
    slots: list[DetectedSlot]
    inference_ms: float
    issue: str = ""              # non-empty when the detections were rejected


_SESSIONS: dict[str, object] = {}


def _load_session(model_path: Path):
    key = str(model_path)
    if key in _SESSIONS:
        return _SESSIONS[key]
    if not model_path.is_file():
        raise DetectorUnavailable(f"Automatic detector model is missing: {model_path}")
    try:
        import onnxruntime as ort
    except ImportError as e:
        raise DetectorUnavailable("onnxruntime is not installed; run pip install -r requirements.txt") from e
    try:
        session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
    except Exception as e:
        raise DetectorUnavailable(f"Could not load the automatic detector: {e}") from e
    _SESSIONS[key] = session
    return session


def _prepare(frame: np.ndarray, max_side: int, stride: int):
    """Letterbox like Ultralytics (centred padding to a stride multiple), return tensor."""
    h, w = frame.shape[:2]
    if h == 0 or w == 0:
        raise ValueError("Empty frame.")
    scale = min(max_side / h, max_side / w)
    nh, nw = max(1, int(round(h * scale))), max(1, int(round(w * scale)))
    resized = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_LINEAR)
    pad_h, pad_w = (-nh) % stride, (-nw) % stride
    top, left = pad_h // 2, pad_w // 2
    canvas = np.full((nh + pad_h, nw + pad_w, 3), PAD_VALUE, np.uint8)
    canvas[top:top + nh, left:left + nw] = resized
    tensor = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).astype(np.float32)
    tensor = np.ascontiguousarray(tensor.transpose(2, 0, 1)[None] / 255.0)
    return tensor, float(scale), float(left), float(top)


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    xx1, yy1 = max(a[0], b[0]), max(a[1], b[1])
    xx2, yy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, xx2 - xx1) * max(0.0, yy2 - yy1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return float(inter / max(area_a + area_b - inter, 1e-9))


def _dedupe_boxes(boxes: np.ndarray, scores: np.ndarray, classes: np.ndarray,
                  iou_threshold: float = 0.5):
    """Class-agnostic NMS for duplicate detections on the same bay.

    YOLO26 ONNX can emit several nearly identical boxes for one slot (sometimes with
    different confidence/class). Keep the highest-scoring box and drop any other with
    IoU >= iou_threshold, before the quality gate sees the list.
    """
    if len(boxes) == 0:
        return boxes, scores, classes
    order = np.argsort(-scores)
    suppressed = np.zeros(len(boxes), dtype=bool)
    keep = []
    for pos, i in enumerate(order):
        if suppressed[i]:
            continue
        keep.append(int(i))
        for j in order[pos + 1:]:
            if not suppressed[j] and _iou(boxes[i], boxes[j]) >= iou_threshold:
                suppressed[j] = True
    idx = np.array(keep, dtype=int)
    return boxes[idx], scores[idx], classes[idx]


def _quality_issue(boxes: np.ndarray, scores: np.ndarray) -> str:
    """Return why these detections cannot be trusted, or "" when they look sane."""
    if len(boxes) < MIN_SLOTS:
        return "No clear row of bays found."
    if len(boxes) > MAX_RAW_DETECTIONS:
        return "Too many overlapping detections."
    width = boxes[:, 2] - boxes[:, 0]
    height = boxes[:, 3] - boxes[:, 1]
    aspect = height / np.maximum(width, 1e-6)
    median_aspect = float(np.median(aspect))
    if abs(median_aspect) < 0.05:
        return "Detected shapes are too irregular."
    keep = (aspect >= ASPECT_BAND[0] * median_aspect) & (aspect <= ASPECT_BAND[1] * median_aspect)
    boxes, scores = boxes[keep], scores[keep]
    if len(boxes) < MIN_SLOTS:
        return "No clear row of bays found."

    involved = np.zeros(len(boxes), dtype=bool)
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            if _iou(boxes[i], boxes[j]) > 0.2:
                involved[i] = involved[j] = True
    overlap_fraction = float(involved.mean())
    if overlap_fraction > MAX_OVERLAP_FRACTION:
        return "Boxes overlap heavily — likely an angled view."
    if float(np.median(scores)) < 0.7:
        return "Only low-confidence detections found."
    return ""


def detect_slots(frame: np.ndarray, model_path: str | Path | None = None,
                 conf: float = CONF_THRESHOLD, max_side: int = INPUT_MAX_SIDE) -> AutoResult:
    """Run the automatic detector and return cleaned slots or an honest issue message.

    Raises DetectorUnavailable if the model/onnxruntime are missing.
    """
    path = Path(model_path) if model_path is not None else MODEL_PATH
    session = _load_session(path)
    h, w = frame.shape[:2]
    tensor, scale, left, top = _prepare(frame, max_side, STRIDE)
    inp = session.get_inputs()[0]
    import time
    start = time.perf_counter()
    raw = session.run(None, {inp.name: tensor})[0][0]
    rows = np.asarray(raw, dtype=np.float32)
    if rows.size == 0:
        return AutoResult([], (time.perf_counter() - start) * 1000,
                          "No parking bays detected.")
    rows = rows[rows[:, 4] >= float(conf)]
    if rows.size == 0:
        return AutoResult([], (time.perf_counter() - start) * 1000,
                          "No parking bays detected.")

    boxes = rows[:, :4].copy()
    boxes[:, [0, 2]] = (boxes[:, [0, 2]] - left) / scale
    boxes[:, [1, 3]] = (boxes[:, [1, 3]] - top) / scale
    boxes[:, [0, 2]] = np.clip(boxes[:, [0, 2]], 0, w)
    boxes[:, [1, 3]] = np.clip(boxes[:, [1, 3]], 0, h)
    classes = np.rint(rows[:, 5]).astype(int)
    scores = rows[:, 4].astype(float)
    valid = ((classes == 0) | (classes == 1)) & (boxes[:, 2] - boxes[:, 0] >= 4) & (boxes[:, 3] - boxes[:, 1] >= 4)
    boxes, scores, classes = boxes[valid], scores[valid], classes[valid]
    if len(boxes) == 0:
        return AutoResult([], (time.perf_counter() - start) * 1000,
                          "No parking bays detected.")

    # Drop outlier aspect ratios (small partial boxes) using the median of this view.
    aspect = (boxes[:, 3] - boxes[:, 1]) / np.maximum(boxes[:, 2] - boxes[:, 0], 1e-6)
    median_aspect = float(np.median(aspect))
    in_band = (aspect >= ASPECT_BAND[0] * median_aspect) & (aspect <= ASPECT_BAND[1] * median_aspect)
    boxes, scores, classes = boxes[in_band], scores[in_band], classes[in_band]
    boxes, scores, classes = _dedupe_boxes(boxes, scores, classes)

    issue = _quality_issue(boxes, scores)
    ms = (time.perf_counter() - start) * 1000
    if issue:
        return AutoResult([], ms, issue)

    # Number bays in reading order (top-to-bottom, then left-to-right).
    cx = (boxes[:, 0] + boxes[:, 2]) / 2
    cy = (boxes[:, 1] + boxes[:, 3]) / 2
    order = sorted(range(len(boxes)), key=lambda i: (float(cy[i]), float(cx[i])))
    slots = [
        DetectedSlot(tuple(float(v) for v in boxes[i]), bool(classes[i] == 1), float(scores[i]))
        for i in order
    ]
    return AutoResult(slots, ms, "")


def frame_result_from_slots(frame: np.ndarray, auto: AutoResult) -> FrameResult:
    """Turn valid detections into the same FrameResult the layout pipeline returns."""
    spaces: list[ParkingSpace] = []
    occupied: list[bool] = []
    for i, slot in enumerate(auto.slots, start=1):
        x1, y1, x2, y2 = slot.box
        pts = np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], dtype=np.int32)
        spaces.append(ParkingSpace(id=i, points=pts))
        occupied.append(slot.occupied)
    total = len(spaces)
    n_occ = sum(occupied)
    n_avail = total - n_occ
    occ_pct = (n_occ / total * 100.0) if total else 0.0
    return FrameResult(
        annotated=draw_results(frame, spaces, occupied),
        occupied=occupied,
        space_ids=[s.id for s in spaces],
        total=total,
        n_occupied=n_occ,
        n_available=n_avail,
        occupancy_pct=occ_pct,
        availability_pct=100.0 - occ_pct if total else 0.0,
        inference_ms=auto.inference_ms,
        layout_severity="ok",
        layout_message="",
        method="auto",
    )


def detect_frame(frame: np.ndarray, model_path: str | Path | None = None) -> tuple[FrameResult | None, str]:
    """Convenience: detect bays and build a FrameResult, or (None, reason)."""
    auto = detect_slots(frame, model_path=model_path)
    if auto.issue:
        return None, auto.issue
    return frame_result_from_slots(frame, auto), ""
