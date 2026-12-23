"""The Colab detector notebook must stay valid, self-contained and wired to the scripts."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "notebooks" / "train_detector_colab.ipynb"


def _load():
    return json.loads(NOTEBOOK.read_text(encoding="utf-8"))


def test_detector_notebook_is_valid_json_and_code_compiles():
    nb = _load()
    assert nb.get("nbformat") == 4
    assert nb.get("cells"), "notebook is empty"
    for i, cell in enumerate(nb["cells"]):
        assert cell["cell_type"] in ("code", "markdown")
        if cell["cell_type"] == "code":
            src = "".join(cell.get("source", []))
            compile(src, f"notebook cell {i}", "exec")
            assert cell.get("outputs") == [], f"cell {i} should not store outputs"


def test_detector_notebook_uses_project_scripts_and_colab_gpu():
    text = "\n".join("".join(c.get("source", [])) for c in _load()["cells"])
    assert "train_detector_colab" in text or "parking-bay detector" in text.lower()
    assert "ultralytics" in text
    assert "scripts.prepare_detection" in text
    assert "scripts.evaluate_detection" in text
    assert "drive.mount" in text
    assert "cuda.is_available" in text
    assert "T4" in text
    assert "parking_detector" in text
