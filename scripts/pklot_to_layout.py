"""Convert a PKLot XML annotation into a layout JSON the dashboard can use.

All images from the same PKLot camera share space positions, so one XML per
lot gives you the layout for every image (and video) from that camera.

Example:
    python -m scripts.pklot_to_layout \
        data/raw/PKLot/PKLot/UFPR04/Sunny/2012-12-07/2012-12-07_16_42_25.xml \
        --out config/ufpr04.json
"""

import argparse
from pathlib import Path

import cv2

from core.spaces import ParkingSpace, save_layout
from training.pklot import parse_annotation

PKLOT_IMAGE_SIZE = (1280, 720)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("xml", help="A PKLot .xml annotation file")
    p.add_argument("--out", required=True, help="Layout JSON to write, e.g. config/ufpr04.json")
    args = p.parse_args()

    spaces = [ParkingSpace(s.id, s.points) for s in parse_annotation(args.xml)]
    image = cv2.imread(str(Path(args.xml).with_suffix(".jpg")))
    size = (image.shape[1], image.shape[0]) if image is not None else PKLOT_IMAGE_SIZE

    save_layout(spaces, size, args.out)
    print(f"Wrote {len(spaces)} spaces ({size[0]}x{size[1]}) -> {args.out}")


if __name__ == "__main__":
    main()
