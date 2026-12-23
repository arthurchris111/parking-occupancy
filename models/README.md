# Models

- `cnn.pt` — baseline CNN trained on PKLot crops (not committed; shared separately).
- `mobilenet_v3.pt` — MobileNetV3-Small transfer-learned on PKLot crops, the documented final
  occupancy classifier (not committed; shared separately).
- `parking_lot.onnx` — automatic parking-bay detector used by the dashboard's Automatic mode
  (78 MB; included in the team zip, ignored by git because of size).

## Automatic detector source

- Upstream weights: https://huggingface.co/simahanyan/parking-lot-yolo26m
  (YOLO26m, two classes `space-empty` / `space-occupied`, trained on parking-space imagery).
- Upstream validation (their README): 1,965 images, precision 0.988, recall 0.984,
  mAP@0.5 0.993.
- Export: `YOLO("parking_lot.pt").export(format="onnx", imgsz=1280, dynamic=True, opset=12, simplify=False)`
  with ultralytics 8.4.254 on torch 2.15.0+cpu. Runtime uses `onnxruntime` CPU only;
  ultralytics is not a runtime dependency.
- SHA-256 of `parking_lot.onnx`:
  `f62ccd230108f13ca3516e32851cb645f27deb1ebb3ea6f22d1504d2664df4b3`.
- Licence: the upstream Hugging Face repository is tagged `license: other` and has no
  licence file. Before redistributing this bundle publicly, confirm the terms with the
  upstream author or replace the weights. It is included here for the team's internal use.
- Known limits: reliable on overhead / fixed-camera views; strongly angled photos are
  rejected by the quality gate in `core/auto_detect.py` rather than producing wrong counts.
