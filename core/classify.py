"""Classify cropped parking spaces as occupied or vacant.

This is where the trained deep learning model is actually used by the app.
Input:  a list of small images, one per parking space (from core/extract.py)
Output: a list of True/False values, True = occupied, False = vacant
"""

import time
from pathlib import Path

import cv2
import numpy as np
import torch

from core.config import OCCUPIED
from core.models import load_checkpoint
from core.transforms import preprocess

# Long side that the placeholder heuristic normalises every crop to before looking for
# edges, so its score does not depend on the resolution of the crop.
EDGE_CANONICAL_SIZE = 180


def default_device() -> str:
    # Use the graphics card (GPU) if one is available, because it is much faster.
    # On a normal laptop without an NVIDIA GPU this returns "cpu".
    return "cuda" if torch.cuda.is_available() else "cpu"


class OccupancyClassifier:
    """Runs a trained model on parking-space crops.

    Without trained weights it falls back to a simple edge-density heuristic so
    the dashboard can be demonstrated end to end. The fallback is NOT the
    project's classifier and must never be used for evaluation.
    """

    def __init__(self, weights_path: str | Path | None = None, device: str | None = None):
        self.device = device or default_device()
        self.model = None           # stays None until a trained model is loaded
        self.metadata: dict = {}    # extra info saved with the model (e.g. validation accuracy)
        self.last_inference_ms = 0.0  # how long the last predict() call took, shown on the dashboard

        # If the user picked a trained model file (.pt), load it.
        # Otherwise the classifier will use the simple heuristic further down.
        if weights_path is not None:
            self.model, self.metadata = load_checkpoint(weights_path, self.device)

    @property
    def mode(self) -> str:
        # Lets the dashboard know whether a real model or the placeholder is being used.
        return "model" if self.model is not None else "heuristic"

    def predict(self, crops: list[np.ndarray | None]) -> list[bool]:
        """Return True (occupied) / False (vacant) for each crop. Empty crops count as vacant."""
        start = time.perf_counter()  # start the timer (for "processing time" in the proposal)

        if self.model is not None:
            result = self._predict_model(crops)
        else:
            result = [_edge_density_heuristic(c) for c in crops]

        # Convert seconds to milliseconds and remember it for the dashboard.
        self.last_inference_ms = (time.perf_counter() - start) * 1000
        return result

    # @torch.no_grad() tells PyTorch we are only predicting, not training,
    # so it does not need to keep the extra data used for learning. Faster, less memory.
    @torch.no_grad()
    def _predict_model(self, crops: list[np.ndarray | None]) -> list[bool]:
        # Start by assuming every space is vacant. We fill in the real answers below.
        result = [False] * len(crops)

        # Some crops can be None (e.g. a space lies outside the image).
        # Keep only real crops, but remember their position (i) in the original list.
        valid = [(i, c) for i, c in enumerate(crops) if c is not None and c.size > 0]
        if not valid:
            return result

        # Prepare every crop the same way as during training (resize + normalise),
        # then stack them into ONE batch so the model processes all spaces at once.
        # Shape of batch: (number_of_spaces, 3 colour channels, 224, 224)
        batch = torch.stack([preprocess(c) for _, c in valid]).to(self.device)

        # The model outputs two scores per space: [score_vacant, score_occupied].
        # argmax picks the higher one: 0 = vacant, 1 = occupied.
        preds = self.model(batch).argmax(dim=1).cpu().tolist()

        # Put each prediction back in the correct position of the result list.
        for (i, _), p in zip(valid, preds):
            result[i] = p == OCCUPIED
        return result


def _edge_density_heuristic(crop: np.ndarray | None, threshold: float = 0.08) -> bool:
    """Placeholder used ONLY when no trained model exists yet.

    Idea: an empty space is mostly smooth tarmac (few edges), while a car has
    many edges (windows, lights, wheels). If more than 8% of the pixels are
    edges, we guess "occupied". This is crude and fails with shadows and
    painted lines, which is exactly why the project trains a CNN instead.
    """
    if crop is None or crop.size == 0:
        return False

    # Normalise the crop size first. The edge fraction depends on how many pixels the
    # crop happens to have, so without this a bay photographed close up and the same
    # bay far away would get very different scores. Downscale only (never upscale), so
    # thin painted lines keep their contrast.
    h, w = crop.shape[:2]
    factor = EDGE_CANONICAL_SIZE / max(h, w, 1)
    if factor < 1:
        crop = cv2.resize(crop, (max(1, int(w * factor)), max(1, int(h * factor))),
                          interpolation=cv2.INTER_AREA)

    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)  # colour is not needed to find edges
    gray = cv2.GaussianBlur(gray, (3, 3), 0)       # light blur removes noise that looks like edges
    edges = cv2.Canny(gray, 60, 150)               # edge pixels = 255, everything else = 0
    edge_fraction = (edges > 0).mean()             # fraction of pixels that are edges (0.0 to 1.0)
    return edge_fraction > threshold
