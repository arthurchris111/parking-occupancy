"""Download the pretrained drone-view car detector into models/detector/.

The file is pinned to one exact version and checked against its SHA-256 fingerprint, so a
changed or tampered file is refused. (A .pt file is a Python pickle, which can run code
when loaded, so only the reviewed version is accepted.)

Example:
    python -m scripts.get_car_detector
"""

import hashlib
import urllib.request

from core.cars import DETECTOR_PATH

REPO = "dronefreak/visdrone-yolo11s"
REVISION = "caacc7b8abfa9ef4e286686647348f90169c2944"
URL = f"https://huggingface.co/{REPO}/resolve/{REVISION}/best.pt"
SHA256 = "3134756bf29e761550991c0f1e5d91b262736e1c383082172691503227f645e7"


def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    if DETECTOR_PATH.exists() and sha256(DETECTOR_PATH) == SHA256:
        print(f"Already downloaded: {DETECTOR_PATH}")
        return
    DETECTOR_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = DETECTOR_PATH.with_suffix(".part")
    print(f"Downloading {REPO} ...")
    urllib.request.urlretrieve(URL, tmp)
    if sha256(tmp) != SHA256:
        tmp.unlink()
        raise SystemExit("The downloaded file doesn't match the expected fingerprint, so it was deleted.")
    tmp.rename(DETECTOR_PATH)
    print(f"Saved {DETECTOR_PATH}")


if __name__ == "__main__":
    main()
