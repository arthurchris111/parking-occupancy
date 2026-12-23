"""Project-wide constants and paths. Change values here, not in individual modules."""

from pathlib import Path

# ---- Paths --------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
CONFIG_DIR = ROOT / "config"
DEFAULT_LAYOUT = CONFIG_DIR / "aerial_spaces.json"

# ---- Classes ------------------------------------------------------------
# 0 = vacant, 1 = occupied. Occupied is the POSITIVE class for precision/recall.
VACANT = 0
OCCUPIED = 1
CLASS_NAMES = ["vacant", "occupied"]

# ---- Model input --------------------------------------------------------
INPUT_SIZE = 224  # MobileNetV3 default; the baseline CNN uses the same size for a fair comparison
NORM_MEAN = (0.485, 0.456, 0.406)  # ImageNet statistics (required for pretrained MobileNetV3)
NORM_STD = (0.229, 0.224, 0.225)

# ---- Architectures ------------------------------------------------------
ARCHITECTURES = ("cnn", "mobilenet_v3")

# ---- Dataset split ------------------------------------------------------
SPLIT_RATIOS = {"train": 0.70, "val": 0.15, "test": 0.15}
SPLITS = tuple(SPLIT_RATIOS)
RANDOM_SEED = 42
