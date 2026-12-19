"""Build the edge fingerprints the dashboard uses to pick a camera layout automatically.

One reference per camera position in PKLot. UFPR05 and PUCPR never moved; the UFPR04
camera was in three positions during recording:
    UFPR04 2012-12-07 .. 2012-12-27  -> config/ufpr04.json
    UFPR04 2012-12-28 .. 2012-12-29  -> config/ufpr04_dec28.json
    UFPR04 2013-01                   -> config/ufpr04_jan2013.json
    UFPR05                           -> config/ufpr05.json
    PUCPR                            -> config/pucpr.json

Example:
    python -m scripts.make_layout_refs
"""

import argparse
import random
from pathlib import Path

import cv2
import numpy as np

from core.config import DATA_RAW, RANDOM_SEED
from core.layout_match import REFS_FILE, fingerprint, normalise


def layout_for(lot: str, day: str) -> str:
    if lot != "UFPR04":
        return f"{lot.lower()}.json"
    if day.startswith("2013-01"):
        return "ufpr04_jan2013.json"
    if day in ("2012-12-28", "2012-12-29"):
        return "ufpr04_dec28.json"
    return "ufpr04.json"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--pklot", default=DATA_RAW / "PKLot" / "PKLot", type=Path)
    p.add_argument("--per-layout", type=int, default=40, help="Photos averaged per camera position")
    p.add_argument("--out", default=REFS_FILE, type=Path)
    args = p.parse_args()

    groups: dict[str, list[Path]] = {}
    for img in sorted(args.pklot.glob("*/*/*/*.jpg")):
        groups.setdefault(layout_for(img.parts[-4], img.parent.name), []).append(img)
    if not groups:
        raise SystemExit(f"No PKLot photos found under {args.pklot}")

    rng = random.Random(RANDOM_SEED)
    refs = {}
    for layout, imgs in sorted(groups.items()):
        picked = rng.sample(imgs, min(args.per_layout, len(imgs)))
        refs[layout] = normalise(np.mean([fingerprint(cv2.imread(str(i))) for i in picked], axis=0))
        print(f"{layout}: averaged {len(picked)} of {len(imgs)} photos")

    np.savez_compressed(args.out, **{k: v.astype(np.float16) for k, v in refs.items()})
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
