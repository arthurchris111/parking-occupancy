"""Smoke tests for the dashboard itself.

These do not replace looking at the app, but they catch the failure a teammate actually
hits first: app.py crashing on load (missing file, renamed function, broken cache key).
"""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

APP = Path(__file__).resolve().parents[1] / "app.py"


@pytest.fixture(scope="module")
def app():
    at = AppTest.from_file(str(APP), default_timeout=120).run()
    assert not at.exception, at.exception
    return at


def test_app_renders_without_errors(app):
    assert not app.exception
    # Only the two user-facing tabs are shown; layout marking is not exposed.
    assert [t.label for t in app.tabs] == ["Image", "Video"]


def test_layout_picker_starts_on_automatic_and_lists_saved_layouts(app):
    picker = app.selectbox(key="builtin_layout")
    assert picker.value == "Automatic (no layout needed)"
    options = picker.options
    assert len(options) == 4
    assert any("Aerial" in o for o in options)
    assert not any("placeholder" in o.lower() for o in options)


def test_model_picker_lists_trained_weights_only(app):
    options = app.selectbox[1].options      # [0] is the layout, [1] is the model
    assert options
    assert all(o.endswith(".pt") for o in options)
    assert not any("heuristic" in o.lower() for o in options)


def test_model_picker_starts_on_the_documented_final_model(app):
    # Starting on cnn.pt would show the weaker model's numbers first.
    assert app.selectbox[1].value == "mobilenet_v3.pt"
