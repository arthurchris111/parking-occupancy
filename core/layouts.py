"""Hidden saved layouts for the final presentation image set.

Each layout is an ordinary JSON file plus a reference thumbnail, created from the
presentation image itself (config/presentation/<stem>.json and
config/references/<stem>.jpg). Automatic matching uses them like the built-in layouts,
but they are not listed in the sidebar dropdown to keep it short.
"""

from pathlib import Path

from core.config import CONFIG_DIR

PRESENTATION_DIR = CONFIG_DIR / "presentation"

PRESENTATION_NAMES = {
    "5": "Parking lot 5",
    "15": "Parking lot 15",
    "18": "Parking lot 18",
    "19": "Parking lot 19",
    "20": "Parking lot 20",
    "30": "Parking lot 30",
    "demo-image-2": "Demo lot 2",
    "demo-image-3": "Demo lot 3",
    "demo-image-4": "Demo lot 4",
    "image-12": "Aerial lot 12",
    "image-13": "Aerial lot 13",
    "new": "Angled lot",
}

PRESENTATION_LAYOUTS: dict[str, Path] = {
    PRESENTATION_NAMES.get(p.stem, f"Saved view {p.stem}"): p
    for p in sorted(PRESENTATION_DIR.glob("*.json"))
}
