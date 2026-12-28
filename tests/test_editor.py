"""The layout editor page must stay wired to the app and keep its export format."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EDITOR = ROOT / "tools" / "layout_editor.html"


def test_editor_exists():
    assert EDITOR.is_file(), "tools/layout_editor.html is missing"


def test_editor_keeps_app_contract():
    html = EDITOR.read_text(encoding="utf-8")
    # The dashboard replaces this token with the uploaded photo as a data URI.
    assert "__PRELOAD_IMAGE__" in html
    # The exported JSON must match core/spaces.py.
    assert '"image_size"' in html or "image_size:" in html or "image_size" in html
    assert "spaces" in html
    # Four corners per bay is what the perspective warp relies on.
    assert "current.length === 4" in html
