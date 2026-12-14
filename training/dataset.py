"""PyTorch Dataset and DataLoader for parking-space crops listed in a manifest."""

from collections import Counter

import cv2
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import v2

from core.config import CLASS_NAMES
from core.transforms import bgr_to_uint8_tensor, normalize
from training.manifest import CropRecord, read_manifest

# Training-only augmentation (proposal §5.4): flips, lighting changes, small rotations.
# Applied to uint8 tensors BEFORE normalisation, never to validation/test data.
TRAIN_AUGMENTATION = v2.Compose([
    v2.RandomHorizontalFlip(p=0.5),
    v2.ColorJitter(brightness=0.4, contrast=0.3, saturation=0.3),
    v2.RandomRotation(degrees=10),
])


# A PyTorch Dataset answers two questions: "how many samples?" (__len__) and
# "give me sample number idx" (__getitem__). The DataLoader then uses it to build batches.
class CropDataset(Dataset):
    def __init__(self, records: list[CropRecord], augment: bool = False):
        if not records:
            raise ValueError("Dataset is empty. Check the manifest path and split name.")
        self.records = records
        self.augment = augment

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        rec = self.records[idx]          # one row of the manifest: file path + label
        img = cv2.imread(rec.path)
        if img is None:
            raise FileNotFoundError(f"Could not read crop: {rec.path}")
        x = bgr_to_uint8_tensor(img)     # same resize/colour handling as the app uses
        if self.augment:
            # Random flip/brightness/rotation: the model sees a slightly different version of
            # each crop every epoch, which helps it cope with new lighting and camera angles.
            x = TRAIN_AUGMENTATION(x)
        return normalize(x), rec.label

    def class_counts(self) -> list[int]:
        counts = Counter(r.label for r in self.records)
        return [counts[i] for i in range(len(CLASS_NAMES))]


def load_records(manifest: str, split: str, limit: int | None = None, seed: int = 0) -> list[CropRecord]:
    """Read one split. `limit` takes a random subset (for quick experiments on a laptop)."""
    records = read_manifest(manifest, split)
    if limit is not None and limit < len(records):
        g = torch.Generator().manual_seed(seed)
        idx = torch.randperm(len(records), generator=g)[:limit].tolist()
        records = [records[i] for i in idx]
    return records


def make_loader(
    records: list[CropRecord],
    batch_size: int,
    train: bool,
    num_workers: int = 2,
) -> DataLoader:
    return DataLoader(
        CropDataset(records, augment=train),   # augmentation ONLY for training data
        batch_size=batch_size,                 # how many crops are processed together
        shuffle=train,                         # random order for training; fixed order for val/test
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=num_workers > 0,
    )
