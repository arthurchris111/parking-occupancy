# Parking Occupancy Detection

Computer vision system that classifies parking spaces as occupied (red) or vacant (green)
from images and recorded video. Python + OpenCV + PyTorch, with a Streamlit dashboard.

## Setup

```bash
sudo apt install python3-venv          # once, if `python3 -m venv` fails
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu   # CPU build (no NVIDIA GPU)
pip install -r requirements.txt
pytest                                  # all tests should pass
```

In Google Colab, skip the venv and the CPU line: `pip install -r requirements.txt` is enough
(Colab already has the GPU build of PyTorch).

**Training on a GPU:** open [notebooks/train_colab.ipynb](https://colab.research.google.com/github/arthurchris111/parking-occupancy/blob/main/notebooks/train_colab.ipynb)
in Colab, choose a T4 GPU runtime and press *Run all*. Models and reports are saved to Google Drive.

## Workflow

All commands run from the project root.

```bash
# 1. Crop PKLot into labelled spaces, split by DATE (no leakage between train/test)
python -m scripts.prepare_pklot --root data/raw/PKLot/PKLot --image-step 3

# 2. Train both models
python -m scripts.train --arch cnn
python -m scripts.train --arch mobilenet_v3 --freeze-epochs 3

# 3. Evaluate on the held-out test set and compare
python -m scripts.evaluate models/cnn.pt models/mobilenet_v3.pt

# 4. Real layouts and a test video for the dashboard
python -m scripts.pklot_to_layout data/raw/PKLot/PKLot/UFPR04/Sunny/<date>/<image>.xml --out config/ufpr04.json
python -m scripts.make_video data/raw/PKLot/PKLot/UFPR04/Sunny/<date> --out data/videos/ufpr04.mp4

# 5. Dashboard
streamlit run app.py
```

Optional experiments:

```bash
# Generalisation to an unseen parking lot (proposal TC09)
python -m scripts.prepare_pklot --root data/raw/PKLot/PKLot --test-lot UFPR05 --out data/processed/pklot_holdout_UFPR05
python -m scripts.train --arch mobilenet_v3 --manifest data/processed/pklot_holdout_UFPR05/manifest.csv --run-name mnv3_holdout_UFPR05

# External test on CNRPark+EXT
python -m scripts.prepare_cnrpark --labels <labels.txt> --patches <patches folder>
python -m scripts.evaluate models/mobilenet_v3.pt --manifest data/processed/cnrpark/manifest.csv

# Quick check on a laptop CPU
python -m scripts.train --arch cnn --epochs 2 --limit-train 2000 --limit-val 500
```

Every script has `--help`.

## Outputs

| File | Contents |
|---|---|
| `data/processed/pklot/manifest.csv` | every crop: path, label, split, lot, weather, date |
| `data/processed/pklot/summary.json` | crop counts per split and class |
| `models/<name>.pt` | best checkpoint (by validation macro-F1) |
| `reports/<name>_history.json` | loss/accuracy/F1 per epoch |
| `reports/<name>_test_report.json` | test metrics, per-weather and per-lot breakdown, timing |
| `reports/<name>_test_confusion.png` | confusion matrix figure for the report |

## Project structure

```
app.py               Streamlit dashboard (frontend)
core/                Runtime code used by the app (and reused by training)
  config.py            paths, class labels, input size, split ratios
  spaces.py            load/save parking-space layouts (JSON)
  extract.py           crop spaces, draw red/green overlays
  transforms.py        preprocessing shared by training and inference
  models.py            Baseline CNN, MobileNetV3, checkpoint save/load
  classify.py          run a model on the crops
  video.py             read video frames, build videos from images
  pipeline.py          one frame in -> annotated frame + counts out
training/            Dataset preparation, training, evaluation (library code)
  pklot.py             parse PKLot XML, crop labelled spaces
  cnrpark.py           read CNRPark+EXT labels
  splits.py            split by date / hold out a lot
  manifest.py          CSV of all crops
  dataset.py           PyTorch Dataset/DataLoader, train-only augmentation
  metrics.py           accuracy, precision, recall, F1, confusion matrix
  engine.py            one pass over a DataLoader
  trainer.py           training loop, transfer-learning stages, early stopping
  evaluation.py        test reports, per-condition breakdown, model comparison
scripts/             Thin command-line entry points (argument parsing only)
tests/               Unit tests + end-to-end test on a synthetic mini-PKLot
config/              Parking-space layout files
data/                raw/ datasets, processed/ crops (not committed)
models/              Trained weights (not committed)
reports/             Training histories and evaluation reports (not committed)
```

Rule of thumb: logic lives in `core/` and `training/`; `scripts/` and `app.py` only wire it together.

## Conventions

- Labels: `0 = vacant`, `1 = occupied`. **Occupied is the positive class** for precision/recall/F1.
- Split: whole acquisition days go to one split (70/15/15 per lot), so near-identical
  consecutive images never appear in both training and test data.
- Augmentation (flip, brightness/contrast, ±10° rotation) is applied to the training split only.
- `ms_per_crop` in evaluation reports includes image loading; the dashboard shows
  classification time only.

## Layout file format

```json
{
  "image_size": [1280, 720],
  "spaces": [
    {"id": 1, "points": [[x1, y1], [x2, y2], [x3, y3], [x4, y4]]}
  ]
}
```

Until a trained model is placed in `models/`, the dashboard uses a simple edge-density
placeholder so it can be demonstrated. Do not use it for evaluation.
