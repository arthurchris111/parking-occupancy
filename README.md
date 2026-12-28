# Parking Occupancy Detection

Computer vision system that classifies parking spaces as occupied (red) or vacant (green)
from images and recorded video. Python + OpenCV + PyTorch, with a Streamlit dashboard.

![Dashboard](assets/screenshot.png)

Automatic mode is the default: no layout or manual marking is needed. A photo that matches a
saved camera view (for example the aerial demo or PKLot PUCPR) is counted with exact bay
polygons; any other overhead/fixed-camera parking view is detected automatically in the
photo. Strongly angled views are rejected with a clear message instead of showing wrong
counts.

Two tabs: **Image** (upload a photo) and **Video** (analyse a recording over time).

## Presentation image set

The 13 final presentation images live in `presentation_images/` (browser-friendly
JPEG/PNG copies). Their saved views are in `config/presentation/*.json` with reference
thumbnails in `config/references/`; Automatic mode recognises each one without showing
them in the sidebar dropdown. `presentation_results/results.json` and
`presentation_results/contact_sheet.jpg` contain the verified counts and annotated
previews. `tests/test_presentation_views.py` locks those results in. `images.jpg` uses
the built-in Aerial layout; the other 12 are hidden saved views recognised automatically.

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

**Training a general parking-bay detector (experimental path):** the occupancy models above
classify crops, they do not find bays in a new photo. To train an oriented-box detector for
Automatic mode, use `notebooks/train_detector_colab.ipynb` on a Colab T4 GPU. It converts
PKLot XML polygons into YOLO-OBB labels (`scripts.prepare_detection`), fine-tunes a YOLO11-OBB
model with perspective/lighting augmentation, and evaluates on a whole held-out parking lot
with precision/recall/F1, class accuracy and count errors (`scripts.evaluate_detection`).
The notebook expects `parking-occupancy-team.zip` in Google Drive. Treat the result as
experimental: only replace `models/parking_lot.onnx` after the held-out report and your own
real-photo tests are good; no training run guarantees every internet photo.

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
  auto_detect.py       automatic bay detector (ONNX, no layout) with quality gates
  imageio.py           EXIF-aware image decoding and orientation helpers
  video.py             read video frames, build videos from images, cache dashboard uploads
  layout_match.py      decide which layout a photo belongs to (scene matching)
  layouts.py           hidden saved views for the final presentation images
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
  detection_dataset.py PKLot XML polygons -> YOLO oriented-box dataset for bay detection
  detection_eval.py    polygon matching, per-lot/weather metrics, count errors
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
- The model selector lists only trained checkpoints (`cnn.pt`, `mobilenet_v3.pt`) and starts
  on `mobilenet_v3.pt`; there is no placeholder/heuristic option in the UI.

## Layout file format

```json
{
  "image_size": [1280, 720],
  "spaces": [
    {"id": 1, "points": [[x1, y1], [x2, y2], [x3, y3], [x4, y4]]}
  ]
}
```

The coordinates are in pixels of an image of size `image_size`. A layout belongs to ONE
camera view: it is not a detector, and it cannot find bays in a different photo.

The dashboard therefore works automatically without asking you to choose a layout:

1. **Saved views (exact).** Each layout can carry a reference thumbnail in
   `config/references/<layout-name>.jpg`; an upload is compared with every thumbnail using ORB
   keypoints and a RANSAC homography, and the best confident match is used
   (`core/layout_match.py`). Measured on the project's photos: same camera on another day
   scores 0.65, the same camera at 2× digital zoom 0.16, and a different camera 0.003.
   Shipped references: `aerial_spaces.jpg`, `pklot_pucpr_spaces.jpg` (plus
   `pklot_pucpr_spaces_alt1.jpg` for a second PUCPR frame) and `pklot_ufpr05_spaces.jpg`.
2. **Automatic detection (no layout).** If no saved view matches, `core/auto_detect.py` runs a
   YOLO26m parking-bay detector (ONNX, CPU, ~1–2 s/photo) on the whole photo. Bays are labelled
   vacant/occupied directly and shown with the same summary cards. Quality gates reject
   overlapping/implausible detections; those photos get an honest "Could not detect parking
   bays automatically" message and no numbers.
3. **Optional exact layout override.** Pick a built-in layout in the sidebar to force those
   coordinates for a known camera view.

Create a reference for a layout whose camera view should be recognised exactly:

```bash
python -m scripts.make_reference config/aerial_spaces.json path/to/photo_of_that_view.jpg
```

Layout marking is not shown in the dashboard. `tools/layout_editor.html` remains as a
standalone developer utility (no server or dependencies): click four bay corners, download
the JSON, save it in `config/`, and add it to `BUILTIN_LAYOUTS` in `app.py`. A layout
generated with `scripts.pklot_to_layout` works the same way.

**Limits of automatic detection:** the ONNX detector is reliable on overhead / fixed-camera
views of marked parking rows (tested on PKLot and the aerial demo). On strongly angled,
handheld, heavily occluded or unmarked lots it either rejects the photo or can miscount;
in particular the angled sample photo in Downloads is rejected. Every unseen angled view
still needs either a saved layout (reference + polygons) or a dedicated model fine-tuned on
such views. The automatic detector weights are third-party (Hugging Face,
`simahanyan/parking-lot-yolo26m`, tagged `license: other`); see `models/README.md` before
public redistribution.

What the code does to keep layouts honest:

- `core/layout_match.best_from_ranked()` picks the layout from the scene itself, and
  `app.scene_status()` flags a photo that does not match the layout in use. A layout without
  a reference now triggers a warning instead of silently passing.
- `core/spaces.check_layout_fit()` compares the layout's aspect ratio with the image's.
  More than 3% different → warning in the dashboard; more than 10% → the numbers are
  hidden (they would be meaningless) along with an explanation.
- `core/spaces.scale_spaces()` scales with a **single** factor and centres the layout, so
  bays keep their shape at any resolution. Stretching x and y independently would turn
  square bays into rectangles.
- `core/extract.crop_space()` crops upright bays exactly, and **perspective-warps** slanted
  bays from their 4 corners, preserving the bay's own aspect ratio. The model therefore
  sees only the bay, never parts of the neighbouring cars. The final 224x224 resize is
  done by `core/transforms.preprocess`, exactly as in training.

Until a trained model is placed in `models/`, the dashboard uses a simple edge-density
placeholder so it can be demonstrated. Do not use it for evaluation.
