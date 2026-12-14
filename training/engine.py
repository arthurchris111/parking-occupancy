"""One pass over a DataLoader, for training or evaluation."""

import time
from dataclasses import dataclass, field

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from training.metrics import classification_report


@dataclass
class EpochResult:
    loss: float
    y_true: list[int] = field(repr=False)
    y_pred: list[int] = field(repr=False)
    seconds: float

    @property
    def report(self) -> dict:
        return classification_report(self.y_true, self.y_pred)

    @property
    def ms_per_sample(self) -> float:
        return self.seconds * 1000 / max(len(self.y_true), 1)


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: str,
    optimizer: torch.optim.Optimizer | None = None,
) -> EpochResult:
    """Train if an optimizer is given, otherwise evaluate (no gradients)."""
    training = optimizer is not None
    model.train(training)

    total_loss, y_true, y_pred = 0.0, [], []
    start = time.perf_counter()

    with torch.set_grad_enabled(training):
        # The loader gives one batch at a time: x = images, y = correct labels (0/1).
        for x, y in loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            logits = model(x)            # model's raw scores: [score_vacant, score_occupied] per image
            loss = criterion(logits, y)  # how wrong the scores are (lower = better)

            if training:
                optimizer.zero_grad(set_to_none=True)  # clear what was computed for the previous batch
                loss.backward()                        # work out how each weight contributed to the error
                optimizer.step()                       # nudge the weights to reduce the error

            # Keep running totals so we can compute metrics for the whole epoch afterwards.
            total_loss += loss.item() * x.size(0)          # loss is an average, so multiply by batch size
            y_true.extend(y.tolist())                      # correct answers
            y_pred.extend(logits.argmax(dim=1).tolist())   # model's answers (higher score wins)

    if device == "cuda":
        torch.cuda.synchronize()
    seconds = time.perf_counter() - start
    return EpochResult(total_loss / max(len(y_true), 1), y_true, y_pred, seconds)
