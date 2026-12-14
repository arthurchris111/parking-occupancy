"""Turn a folder of PKLot images (one day, one camera) into a test video.

Example:
    python -m scripts.make_video data/raw/PKLot/PKLot/UFPR04/Sunny/2012-12-07 \
        --out data/videos/ufpr04_2012-12-07.mp4 --fps 2
"""

import argparse

from core.video import images_to_video


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("image_dir")
    p.add_argument("--out", required=True)
    p.add_argument("--fps", type=float, default=2.0)
    args = p.parse_args()

    n = images_to_video(args.image_dir, args.out, args.fps)
    print(f"Wrote {n} frames -> {args.out}")


if __name__ == "__main__":
    main()
