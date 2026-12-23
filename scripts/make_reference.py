"""Save the reference thumbnail that lets the dashboard recognise a camera view.

Run this once for every layout you want auto-matched:

    python -m scripts.make_reference config/aerial_spaces.json path/to/photo_of_that_view.jpg

It writes config/references/<layout-name>.jpg. A downscaled copy is stored (720 px on the
long side, ~60 KB), not the original photo.
"""

import argparse
import sys
from pathlib import Path

from core.imageio import read_image
from core.layout_match import reference_path, save_reference


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("layout", type=Path, help="layout JSON, e.g. config/aerial_spaces.json")
    parser.add_argument("image", type=Path, help="a photo taken from that camera view")
    parser.add_argument("--force", action="store_true", help="overwrite an existing reference")
    args = parser.parse_args(argv)

    if not args.layout.is_file():
        print(f"Layout not found: {args.layout}", file=sys.stderr)
        return 2
    if not args.image.is_file():
        print(f"Image not found: {args.image}", file=sys.stderr)
        return 2

    existing = reference_path(args.layout)
    if existing is not None and not args.force:
        print(f"A reference already exists: {existing}\nUse --force to replace it.", file=sys.stderr)
        return 1

    frame = read_image(args.image)      # upright, matching what the dashboard decodes
    if frame is None:
        print(f"Could not read image: {args.image}", file=sys.stderr)
        return 2

    out = save_reference(frame, args.layout)
    print(f"Wrote {out} ({out.stat().st_size // 1024} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
