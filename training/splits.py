"""Leakage-safe dataset splitting.

PKLot images are taken every few minutes from a fixed camera, so consecutive
images show the same cars in the same places. Splitting individual crops at
random would put near-identical crops in train AND test and inflate accuracy
(de Almeida et al., 2022). Instead, whole acquisition days are assigned to a
single split.
"""

import random
from collections import defaultdict
from dataclasses import dataclass

from core.config import RANDOM_SEED, SPLIT_RATIOS


@dataclass(frozen=True)
class Group:
    lot: str
    date: str
    size: int  # number of images in this group


def split_by_date(
    groups: list[Group],
    ratios: dict[str, float] = SPLIT_RATIOS,
    seed: int = RANDOM_SEED,
) -> dict[tuple[str, str], str]:
    """Assign each (lot, date) group to a split, per lot, so every split sees every lot.

    Groups are shuffled, then assigned in order so that the cumulative image
    count matches the ratios as closely as whole days allow.
    """
    _check_ratios(ratios)
    by_lot: dict[str, list[Group]] = defaultdict(list)
    for g in groups:
        by_lot[g.lot].append(g)

    # A fixed seed makes the "random" shuffle identical every run, so results are reproducible.
    rng = random.Random(seed)
    assignment = {}
    for lot in sorted(by_lot):
        lot_groups = sorted(by_lot[lot], key=lambda g: g.date)  # sort first so the shuffle is reproducible
        rng.shuffle(lot_groups)  # shuffle days so test is not always the last (e.g. rainiest) days
        assignment.update(_assign_in_order(lot_groups, ratios))
    return assignment


def split_with_holdout_lot(
    groups: list[Group],
    test_lot: str,
    ratios: dict[str, float] = SPLIT_RATIOS,
    seed: int = RANDOM_SEED,
) -> dict[tuple[str, str], str]:
    """Cross-lot evaluation: every image of `test_lot` is test; other lots are split train/val by date.

    This measures how well the model generalises to a parking lot it never saw.
    """
    if test_lot not in {g.lot for g in groups}:
        raise ValueError(f"Lot '{test_lot}' not found. Available: {sorted({g.lot for g in groups})}")

    train_val_ratios = {"train": ratios["train"], "val": ratios["val"]}
    total = sum(train_val_ratios.values())
    train_val_ratios = {k: v / total for k, v in train_val_ratios.items()}

    others = [g for g in groups if g.lot != test_lot]
    assignment = split_by_date(others, train_val_ratios, seed)
    assignment.update({(g.lot, g.date): "test" for g in groups if g.lot == test_lot})
    return assignment


def _assign_in_order(groups: list[Group], ratios: dict[str, float]) -> dict[tuple[str, str], str]:
    total = sum(g.size for g in groups)
    names = list(ratios)
    boundaries, acc = [], 0.0
    for name in names:
        acc += ratios[name]
        boundaries.append(acc)

    # Walk through the days, keeping a running total of images. A day goes to whichever
    # split its middle falls into, e.g. a day sitting at the 60% mark goes to train (< 70%).
    assignment, seen = {}, 0
    for g in groups:
        midpoint = (seen + g.size / 2) / total if total else 0.0
        split = next((n for n, b in zip(names, boundaries) if midpoint < b), names[-1])
        assignment[(g.lot, g.date)] = split
        seen += g.size
    return assignment


def _check_ratios(ratios: dict[str, float]) -> None:
    if abs(sum(ratios.values()) - 1.0) > 1e-6:
        raise ValueError(f"Split ratios must sum to 1, got {ratios}")
