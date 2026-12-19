"""Guess free spaces from gaps between parked cars (the "gap guess").

The car detector finds cars but not empty spaces. In a car park, cars stand side by side
in rows, so a car-sized hole in a row of cars is probably a free space. This module:

1. links each car to its right-hand neighbour in the same row (similar height on the
   screen and similar size), which chains the cars into rows;
2. measures the row's usual spacing (the distance between neighbouring car centres) and
   skips rows that are not evenly spaced, which are usually not real parking rows;
3. wherever two neighbours are 2, 3 ... spacings apart, puts 1, 2 ... free spaces in between.

It is only a guess. It misses free spaces at the end of a row and rows that are completely
empty (there is no car on either side to measure from), and it can mistake a footpath or a
gap in the row for a free space. A trained space detector does not have these limits.
"""

import numpy as np

MAX_DY = 0.45          # neighbours' centres differ by at most this x car height vertically
SIZE_RATIO = 1.7       # neighbours' heights differ by at most this factor
MAX_MISSING = 4        # a hole wider than this many spaces is a road or a path, not free spaces
MIN_ROW_CARS = 3       # a row needs this many cars before its spacing can be trusted
MAX_SPACING_VARIATION = 0.3  # a real parking row is evenly spaced; curved or mixed 'rows' are skipped
MAX_PITCH = 1.3        # in a real row cars stand side by side: spacing <= 1.3 car widths
                       # (measured: PUCPR rows 0.75-1.27, wrong 'rows' on UFPR04/05 1.31-1.44)
OVERLAP_LIMIT = 0.3    # drop a guess if a detected car covers this much of it


def _link_rows(boxes: np.ndarray) -> list[list[int]]:
    """Chain cars into rows, left to right. Returns lists of box indices."""
    n = len(boxes)
    cx, cy = (boxes[:, 0] + boxes[:, 2]) / 2, (boxes[:, 1] + boxes[:, 3]) / 2
    w, h = boxes[:, 2] - boxes[:, 0], boxes[:, 3] - boxes[:, 1]

    right = np.full(n, -1)
    for a in range(n):
        dx = cx - cx[a]
        ok = ((dx > 0.5 * w[a]) & (dx < (MAX_MISSING + 1.5) * w[a])
              & (np.abs(cy - cy[a]) < MAX_DY * h[a])
              & (np.maximum(h, h[a]) < SIZE_RATIO * np.minimum(h, h[a])))
        if ok.any():
            cand = np.flatnonzero(ok)
            right[a] = cand[np.argmin(dx[cand])]

    # If two cars claim the same right neighbour, keep the nearer one.
    left = np.full(n, -1)
    for a in np.argsort(cx):
        b = right[a]
        if b < 0:
            continue
        if left[b] < 0 or cx[a] > cx[left[b]]:
            if left[b] >= 0:
                right[left[b]] = -1
            left[b] = a
        else:
            right[a] = -1

    rows = []
    for start in np.flatnonzero(left < 0):
        row, i = [], start
        while i >= 0:
            row.append(int(i))
            i = right[i]
        rows.append(row)
    return rows


def _overlap(guess: np.ndarray, boxes: np.ndarray) -> float:
    """Largest share of the guess box covered by any one box."""
    if len(boxes) == 0:
        return 0.0
    ix = np.clip(np.minimum(guess[2], boxes[:, 2]) - np.maximum(guess[0], boxes[:, 0]), 0, None)
    iy = np.clip(np.minimum(guess[3], boxes[:, 3]) - np.maximum(guess[1], boxes[:, 1]), 0, None)
    area = (guess[2] - guess[0]) * (guess[3] - guess[1])
    return float((ix * iy).max() / area) if area > 0 else 1.0


def guess_free_spaces(cars: np.ndarray) -> np.ndarray:
    """Boxes (M, 4: x1, y1, x2, y2) of probable free spaces between the given car boxes."""
    cars = np.asarray(cars, dtype=np.float32).reshape(-1, 4)
    if len(cars) < MIN_ROW_CARS:
        return np.zeros((0, 4), np.float32)

    cx = (cars[:, 0] + cars[:, 2]) / 2
    guesses = []
    for row in _link_rows(cars):
        if len(row) < MIN_ROW_CARS:
            continue
        steps = np.diff(cx[row])
        widths = cars[row, 2] - cars[row, 0]
        # The usual spacing: neighbour distances no wider than about one and a half cars.
        normal = steps[steps < 1.5 * np.median(widths)]
        if len(normal) < MIN_ROW_CARS - 1:
            continue
        pitch = float(np.median(normal))
        if np.std(normal) / pitch > MAX_SPACING_VARIATION or pitch > MAX_PITCH * np.median(widths):
            continue
        for a, b, step in zip(row[:-1], row[1:], steps):
            missing = int(round(step / pitch)) - 1
            if not 1 <= missing <= MAX_MISSING:
                continue
            for k in range(1, missing + 1):
                f = k / (missing + 1)
                guess = cars[a] + f * (cars[b] - cars[a])  # in between, sized like the neighbours
                if _overlap(guess, cars) < OVERLAP_LIMIT:
                    guesses.append(guess)
    return np.array(guesses, np.float32).reshape(-1, 4)
