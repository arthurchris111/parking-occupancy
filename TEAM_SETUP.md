# Team setup — run Parking Occupancy Detection on your own laptop

School group guide. Everyone needs the same 3 things:
1. The code (this repo or the team zip)
2. The model files: `models/cnn.pt`, `models/mobilenet_v3.pt` and `models/parking_lot.onnx` — shared by Daniel via Google Drive/team zip, because they are gitignored
3. Python 3.11+ installed

You do NOT need the PKLot dataset, a GPU, or Colab to run the app. Training is already done in Colab; running the dashboard is just inference on your own machine. `parking_lot.onnx` is the automatic bay detector and is already included in the team zip.

## Step 1 — Get the code

```bash
git clone https://github.com/arthurchris111/parking-occupancy.git
cd parking-occupancy
```

No git? Daniel can also share a zip bundle of the whole project — unzip it and continue from Step 2 in that folder.

## Step 2 — Get the trained models

1. Open Daniel's shared folder: **Google Drive → `parking-occupancy`** (link shared in the group chat)
2. Download `models/cnn.pt`, `models/mobilenet_v3.pt` and `models/parking_lot.onnx` (and optionally everything in `reports/` for the evaluation figures). If you have the team zip, all of these are already inside.
3. Put them exactly here, keeping the same filenames:

```
parking-occupancy/
  models/
    cnn.pt
    mobilenet_v3.pt
    parking_lot.onnx
  reports/        (optional)
    ...
```

If the sidebar reports no trained models or "Could not load", the `.pt` files are missing from `models/` or corrupted. If Automatic mode says the detector model is missing, `parking_lot.onnx` is missing from `models/`.

## Step 3 — Create the environment (first time only, ~5-10 min)

### Windows (Command Prompt)
```bat
cd parking-occupancy
py -m venv .venv
.venv\Scripts\activate
pip install --upgrade pip
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

### Mac / Linux
```bash
cd parking-occupancy
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

Notes:
- The CPU torch line keeps the download small on laptops without an NVIDIA GPU. On Apple Silicon Macs, plain `pip install torch torchvision` also works.
- If torch fails to install on a very new Python, retry with Python 3.12.
- Optional check: `pytest` — all tests should pass.

## Step 4 — Run it

```bash
streamlit run app.py
```

Open http://localhost:8501 in your browser. Then:
1. Upload a parking-lot image (Image tab) or a recorded video (Video tab).
2. Leave the sidebar layout on **Automatic (no layout needed)** — this is the default.
3. The model list contains only trained checkpoints (`cnn.pt`, `mobilenet_v3.pt`) and starts on `mobilenet_v3.pt`; keep it.

Normal use needs no marking and no layout selection.

### How automatic mode works (read this once)

Automatic mode decides what to do from the uploaded media itself:

1. **Saved camera view (exact).** If the photo or first video frame matches a reference
   thumbnail in `config/references/` with ORB keypoints + RANSAC, the saved layout for that
   view is used. The bay classifier then counts only the pixels inside those exact polygons.
   A caption names the view and match score (for example `Aerial top-down (demo photo) · 95% match`).
2. **No saved view (automatic detection).** Otherwise the CPU ONNX bay detector
   (`core/auto_detect.py`, `models/parking_lot.onnx`) runs on the whole image/frame and
   detects each bay directly as occupied or available. No layout or marking is involved.
   The dashboard shows "Bays detected automatically." and the same cards.
3. **Rejected instead of wrong numbers.** Quality gates reject heavily overlapping or
   implausible detections (typical of strongly angled photos), and the app shows a red
   "Could not detect bays" message with no numbers. The automatic detector is reliable
   on overhead and fixed-camera parking views; it is **not** a universal any-angle model.

**What still needs a saved layout:** a strongly angled, handheld or unusual view that
automatic detection rejects. Pick a saved built-in layout in the sidebar to override
automatic mode. Layouts are checked by aspect ratio and by matching the scene against the
reference thumbnail; mismatches show a red message and hide the numbers.

### Developer note: adding a layout (dashboard UI is hidden)

Manual marking is no longer shown in the dashboard. `tools/layout_editor.html` remains as
a standalone browser utility for developers: open it directly, click the four bay corners,
download the JSON, save it in `config/` and add one line to `BUILTIN_LAYOUTS` in `app.py`.
Add a reference photo so the view is recognised automatically:

```bash
python -m scripts.make_reference config/mycar_park_spaces.json path/to/a/photo/of/that/view.jpg
# writes config/references/mycar_park_spaces.jpg
```

A layout with no reference can still be selected manually, but the dashboard warns that it
cannot verify the scene.

Two things the app handles automatically, so boxes stay correct:
- **Resolution / size changes** are scaled with a single factor (aspect preserved), never
  stretched independently in x and y.
- **Slanted bays** are perspective-warped: each bay is straightened into its own crop, so
  the model never sees neighbouring cars inside a box.

## For Daniel (sharing checklist, after Colab training finishes)

Colab saves everything to **Drive → MyDrive/parking-occupancy/** (`models/`, `reports/`, `cache/`).

1. In Google Drive, right-click the `parking-occupancy` folder → **Share** → add each teammate's email as Viewer (or "Anyone with the link"), so they can download the `.pt` files.
2. Optional one-zip bundle for teammates without git (run after downloading `models/` locally):
   ```bash
   cd ~/Desktop/parking-occupancy
   zip -qr ~/Desktop/parking-occupancy-team.zip app.py core config scripts training notebooks tests tools assets .streamlit requirements.txt pytest.ini README.md TEAM_SETUP.md models reports presentation_images presentation_results -x "*__pycache__*" "*.pyc" "*.pytest_cache*"
   ```
   Upload the zip to the same shared Drive folder and send that link to the group. Do not include `data/` — the dataset is large and not needed just to run the app. The zip includes `models/parking_lot.onnx` (78 MB) plus the trained `.pt` files.
3. Keep the Drive folder as the master backup. If anyone loses their `.pt` files, they just re-download from there — no retraining.

## Troubleshooting

The dashboard has two tabs — **Image** and **Video** — and a status card in the sidebar
showing the active layout (or Automatic), model, device and validation accuracy. If a
layout does not fit the uploaded media, the dashboard says so and hides the numbers instead
of printing wrong ones.

- **"No trained models found" / "Could not load"** → `.pt` files missing from `models/` or corrupted (Step 2).
- **"Automatic detector model is missing"** → `models/parking_lot.onnx` missing; copy it from the team zip/Drive or run `pip install -r requirements.txt` (needs `onnxruntime`).
- **"Could not detect bays"** → no saved layout matched, and the automatic detector rejected this photo (typical for strongly angled/handheld views). Choose Automatic for overhead views; there is no in-app marking tab.
- **Port 8501 already in use** → `streamlit run app.py --server.port 8502`
- **"This photo is not from this camera" / "Layout does not match this image"** → a manually selected layout belongs to another camera view. Switch the sidebar layout back to Automatic.
- **"Layout may not fit this image" / "No reference photo for this layout"** → the selected layout cannot be fully verified; use Automatic or add a reference with `python -m scripts.make_reference`.
- **"Bays detected automatically" appears for PKLot PUCPR** → the PUCPR reference is missing from `config/references/pklot_pucpr_spaces.jpg`; restore it so the exact layout is used.
- **PowerShell activation blocked (Windows)** → run the commands in Command Prompt instead, or `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`.
- **Still stuck** → send a screenshot of the error to the group chat before reinstalling anything.
