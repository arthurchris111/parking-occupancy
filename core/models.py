"""Model definitions and checkpoint save/load, shared by training and the app."""

from pathlib import Path

import torch
import torch.nn as nn
from torchvision import models

from core.config import ARCHITECTURES, CLASS_NAMES, INPUT_SIZE


class BaselineCNN(nn.Module):
    """Small CNN trained from scratch; the baseline the proposal compares against."""

    def __init__(self, num_classes: int = 2):
        super().__init__()
        # Feature extractor: 4 blocks. Each block finds visual patterns and halves the
        # image size. Early blocks learn simple things (edges, colours); later blocks
        # combine them into car-like shapes (windscreens, wheels, roofs).
        # Image size: 224 -> 112 -> 56 -> 28 -> 14;  channels: 3 -> 32 -> 64 -> 128 -> 128
        self.features = nn.Sequential(
            self._block(3, 32),
            self._block(32, 64),
            self._block(64, 128),
            self._block(128, 128),
        )
        # Average each of the 128 pattern maps down to one number -> 128 numbers per image.
        self.pool = nn.AdaptiveAvgPool2d(1)
        # Turn the 128 numbers into 2 scores: [vacant, occupied].
        # Dropout randomly switches off 30% of values while training to reduce overfitting.
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes),
        )

    @staticmethod
    def _block(c_in: int, c_out: int) -> nn.Sequential:
        return nn.Sequential(
            nn.Conv2d(c_in, c_out, kernel_size=3, padding=1),  # slide 3x3 filters over the image to detect patterns
            nn.BatchNorm2d(c_out),                             # keep values in a stable range -> faster, steadier training
            nn.ReLU(inplace=True),                             # keep positive responses, set negatives to 0
            nn.MaxPool2d(2),                                   # halve width and height, keeping the strongest responses
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.pool(self.features(x)))


def build_mobilenet_v3(num_classes: int = 2, pretrained: bool = True) -> nn.Module:
    """MobileNetV3-Small with its final layer replaced for occupied/vacant."""
    # Transfer learning: download a MobileNetV3 already trained on ImageNet (1.2 million
    # photos, 1000 categories). It already knows how to "see" edges, textures and objects.
    weights = models.MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
    model = models.mobilenet_v3_small(weights=weights)
    # Its last layer answers "which of 1000 ImageNet categories?". We replace it with a new
    # layer that answers our question: "vacant or occupied?" (2 outputs).
    in_features = model.classifier[-1].in_features
    model.classifier[-1] = nn.Linear(in_features, num_classes)
    return model


def set_backbone_trainable(model: nn.Module, trainable: bool) -> None:
    """Freeze/unfreeze MobileNetV3 feature layers (transfer learning stages)."""
    # requires_grad=False means "do not change these weights during training".
    # Freezing keeps the pretrained knowledge intact while the new last layer learns.
    for p in model.features.parameters():
        p.requires_grad = trainable


def build_model(arch: str, pretrained: bool = False) -> nn.Module:
    if arch == "cnn":
        return BaselineCNN()
    if arch == "mobilenet_v3":
        return build_mobilenet_v3(pretrained=pretrained)
    raise ValueError(f"Unknown architecture '{arch}'. Choose from {ARCHITECTURES}.")


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def save_checkpoint(model: nn.Module, arch: str, path: str | Path, metadata: dict | None = None) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "arch": arch,
        "state_dict": model.state_dict(),
        "class_names": CLASS_NAMES,
        "input_size": INPUT_SIZE,
        "metadata": metadata or {},
    }, path)


def load_checkpoint(path: str | Path, device: str = "cpu") -> tuple[nn.Module, dict]:
    """Return (model in eval mode, checkpoint metadata)."""
    # weights_only=True only allows tensors and plain metadata to be unpickled, so a
    # tampered checkpoint cannot run arbitrary code. Both trained checkpoints load this way.
    ckpt = torch.load(path, map_location=device, weights_only=True)
    if ckpt.get("class_names") != CLASS_NAMES:
        raise ValueError(f"Checkpoint class order {ckpt.get('class_names')} does not match {CLASS_NAMES}.")
    model = build_model(ckpt["arch"], pretrained=False)
    model.load_state_dict(ckpt["state_dict"])
    model.to(device).eval()
    return model, {"arch": ckpt["arch"], **ckpt.get("metadata", {})}
