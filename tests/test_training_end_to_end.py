"""Prepare -> train -> evaluate -> use in the app, on the tiny synthetic dataset."""

import cv2

import training.trainer as trainer
from core.classify import OccupancyClassifier
from core.extract import crop_all
from core.spaces import parse_spaces, scale_spaces
from tests.conftest import SPACES, draw_frame
from training.evaluation import evaluate_checkpoint, save_report
from training.manifest import write_manifest
from training.pklot import build_dataset


def test_end_to_end(fake_pklot, tmp_path, monkeypatch):
    monkeypatch.setattr(trainer, "MODELS_DIR", tmp_path / "models")
    monkeypatch.setattr(trainer, "REPORTS_DIR", tmp_path / "reports")

    manifest = tmp_path / "processed" / "manifest.csv"
    write_manifest(build_dataset(fake_pklot, manifest.parent, workers=1), manifest)

    cfg = trainer.TrainConfig(arch="cnn", manifest=str(manifest), epochs=2,
                              batch_size=8, num_workers=0, patience=5)
    history = trainer.fit(cfg)
    assert len(history["history"]) == 2
    assert cfg.checkpoint_path.is_file() and cfg.history_path.is_file()

    report = evaluate_checkpoint(cfg.checkpoint_path, manifest, "test", batch_size=8, num_workers=0)
    assert 0.0 <= report["accuracy"] <= 1.0
    assert set(report["by_weather"]) <= {"sunny", "rainy"}
    json_path = save_report(report, tmp_path / "reports")
    assert json_path.is_file() and json_path.with_name("cnn_test_confusion.png").is_file()

    # The app's classifier loads the same checkpoint
    clf = OccupancyClassifier(cfg.checkpoint_path, device="cpu")
    assert clf.mode == "model"
    spaces, ref = parse_spaces({"spaces": [
        {"id": i, "points": [[x, y], [x + w, y], [x + w, y + h], [x, y + h]]}
        for i, (x, y, w, h) in enumerate(SPACES, 1)
    ]})
    frame = draw_frame([True, False, True, False])
    preds = clf.predict(crop_all(frame, scale_spaces(spaces, ref, (frame.shape[1], frame.shape[0]))))
    assert len(preds) == 4 and all(isinstance(p, bool) for p in preds)


def test_mobilenet_builds_and_runs_without_download():
    import torch
    from core.models import build_model, set_backbone_trainable

    model = build_model("mobilenet_v3", pretrained=False)
    set_backbone_trainable(model, False)
    assert not any(p.requires_grad for p in model.features.parameters())
    assert model(torch.zeros(2, 3, 224, 224)).shape == (2, 2)
