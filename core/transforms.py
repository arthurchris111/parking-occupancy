"""Image preprocessing shared by training and inference.

Training and the app MUST prepare images the same way, otherwise accuracy
measured during evaluation will not match what the app achieves.
"""

import cv2
import numpy as np
import torch

from core.config import INPUT_SIZE, NORM_MEAN, NORM_STD

_MEAN = torch.tensor(NORM_MEAN).view(3, 1, 1)
_STD = torch.tensor(NORM_STD).view(3, 1, 1)


def bgr_to_uint8_tensor(img_bgr: np.ndarray, size: int = INPUT_SIZE) -> torch.Tensor:
    """OpenCV BGR image -> resized RGB uint8 tensor of shape (3, size, size)."""
    # OpenCV loads images as BGR; PyTorch models (and MobileNetV3's pretraining) expect RGB.
    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    # Every crop has a different size, but the model needs all inputs the same size (224x224).
    rgb = cv2.resize(rgb, (size, size), interpolation=cv2.INTER_AREA)
    # NumPy image layout is (height, width, channels); PyTorch wants (channels, height, width).
    # permute(2, 0, 1) moves the channel axis to the front.
    return torch.from_numpy(rgb).permute(2, 0, 1).contiguous()


def normalize(img_uint8: torch.Tensor) -> torch.Tensor:
    """uint8 (3, H, W) tensor -> float tensor normalised with ImageNet statistics."""
    # Pixel values 0..255 -> 0..1, then shift/scale each colour channel so values are
    # centred around 0. MobileNetV3 was pretrained on ImageNet images prepared exactly
    # this way, so we must do the same for its learned features to work.
    return (img_uint8.float() / 255.0 - _MEAN) / _STD


def preprocess(img_bgr: np.ndarray) -> torch.Tensor:
    """Full inference preprocessing for one crop."""
    return normalize(bgr_to_uint8_tensor(img_bgr))
