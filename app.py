"""Parking Occupancy Detection – Streamlit dashboard.

Run with:
    streamlit run app.py
"""

import json
import tempfile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st

from core.classify import OccupancyClassifier
from core.config import DEFAULT_LAYOUT, MODELS_DIR
from core.pipeline import FrameResult, process_frame
from core.spaces import load_spaces, parse_spaces
from core.video import iter_frames, video_info

IMAGE_TYPES = ["jpg", "jpeg", "png", "bmp"]
VIDEO_TYPES = ["mp4", "avi", "mov", "mkv"]
MAX_VIDEO_FRAMES = 300

st.set_page_config(page_title="Parking Occupancy Detection", page_icon="🅿️", layout="wide")


# ---------------------------------------------------------------- helpers

@st.cache_resource
def get_classifier(weights_path: str | None) -> OccupancyClassifier:
    return OccupancyClassifier(weights_path)


def bgr_to_rgb(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def show_metrics(r: FrameResult) -> None:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total spaces", r.total)
    c2.metric("Occupied", r.n_occupied)
    c3.metric("Available", r.n_available)
    c4.metric("Occupancy", f"{r.occupancy_pct:.1f}%")
    st.caption(f"Classification time: {r.inference_ms:.1f} ms for {r.total} spaces")


def show_space_table(r: FrameResult) -> None:
    df = pd.DataFrame({
        "Space ID": r.space_ids,
        "Status": ["Occupied" if o else "Available" for o in r.occupied],
    })
    with st.expander("Per-space status"):
        st.dataframe(df, hide_index=True, use_container_width=True)


# ---------------------------------------------------------------- sidebar

st.sidebar.title("Settings")

# Parking-space layout
st.sidebar.subheader("1. Parking-space layout")
spaces_upload = st.sidebar.file_uploader("Spaces file (JSON)", type=["json"])
try:
    if spaces_upload is not None:
        spaces, ref_size = parse_spaces(json.load(spaces_upload))
        st.sidebar.success(f"Loaded {len(spaces)} spaces from upload.")
    else:
        spaces, ref_size = load_spaces(DEFAULT_LAYOUT)
        st.sidebar.info(f"Using sample layout ({len(spaces)} spaces).")
except (ValueError, KeyError, json.JSONDecodeError) as e:
    st.sidebar.error(f"Invalid spaces file: {e}")
    st.stop()

# Model
st.sidebar.subheader("2. Classification model")
weight_files = sorted(p.name for p in MODELS_DIR.glob("*.pt"))
options = weight_files + ["Heuristic (no trained model)"]
choice = st.sidebar.selectbox("Model", options)
weights_path = str(MODELS_DIR / choice) if choice in weight_files else None
try:
    classifier = get_classifier(weights_path)
except Exception as e:  # corrupt or incompatible checkpoint
    st.sidebar.error(f"Could not load {choice}: {e}")
    st.stop()

if classifier.mode == "model":
    val = classifier.metadata.get("val_report", {})
    st.sidebar.success(
        f"{classifier.metadata.get('arch')} on {classifier.device}"
        + (f" · val accuracy {val['accuracy']:.1%}" if "accuracy" in val else "")
    )
else:
    st.sidebar.warning(
        "No trained model selected. Using a simple edge-density placeholder "
        "for demonstration only. Train a model and put the .pt file in models/."
    )

# Video options
st.sidebar.subheader("3. Video options")
sample_every = st.sidebar.slider("Analyse one frame every (seconds)", 0.5, 10.0, 1.0, 0.5)


# ---------------------------------------------------------------- main

st.title("🅿️ Parking Occupancy Detection")
st.write("Upload a parking lot image or recorded video. "
         "Spaces are marked **red** when occupied and **green** when available.")

tab_img, tab_vid = st.tabs(["Image", "Video"])

# ----- Image -----
with tab_img:
    img_file = st.file_uploader("Upload a parking lot image", type=IMAGE_TYPES, key="img")
    if img_file is not None:
        data = np.frombuffer(img_file.read(), dtype=np.uint8)
        frame = cv2.imdecode(data, cv2.IMREAD_COLOR)
        if frame is None:
            st.error("Could not read this image. Please upload a valid JPG, PNG or BMP file.")
        else:
            result = process_frame(frame, spaces, ref_size, classifier)
            show_metrics(result)
            left, right = st.columns(2)
            left.image(bgr_to_rgb(frame), caption="Original", use_container_width=True)
            right.image(bgr_to_rgb(result.annotated), caption="Detection result",
                        use_container_width=True)
            show_space_table(result)

# ----- Video -----
with tab_vid:
    vid_file = st.file_uploader("Upload a recorded parking lot video", type=VIDEO_TYPES, key="vid")
    if vid_file is not None:
        suffix = Path(vid_file.name).suffix
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(vid_file.read())
            tmp_path = tmp.name

        try:
            info = video_info(tmp_path)
        except ValueError:
            st.error("Could not open this video. Please upload a valid MP4, AVI, MOV or MKV file.")
            Path(tmp_path).unlink(missing_ok=True)
            st.stop()

        st.caption(f"{info['width']}×{info['height']}, {info['fps']:.1f} fps, "
                   f"{info['frame_count']} frames")

        if st.button("Analyse video", type="primary"):
            results: list[tuple[float, FrameResult]] = []
            expected = max(int(info["frame_count"] / max(info["fps"], 1) / sample_every), 1)
            progress = st.progress(0.0, text="Processing frames…")
            preview = st.empty()

            for _, t, frame in iter_frames(tmp_path, sample_every, MAX_VIDEO_FRAMES):
                r = process_frame(frame, spaces, ref_size, classifier)
                results.append((t, r))
                preview.image(bgr_to_rgb(r.annotated), caption=f"t = {t:.1f}s",
                              use_container_width=True)
                progress.progress(min(len(results) / expected, 1.0),
                                  text=f"Processed {len(results)} frames")

            progress.empty()
            preview.empty()
            Path(tmp_path).unlink(missing_ok=True)

            if not results:
                st.error("No frames could be read from this video.")
            else:
                st.session_state["video_results"] = results

        results = st.session_state.get("video_results")
        if results:
            idx = st.slider("Frame", 0, len(results) - 1, len(results) - 1,
                            format="%d") if len(results) > 1 else 0
            t, r = results[idx]
            show_metrics(r)
            st.image(bgr_to_rgb(r.annotated), caption=f"t = {t:.1f}s",
                     use_container_width=True)
            show_space_table(r)

            st.subheader("Occupancy over time")
            df = pd.DataFrame({
                "Time (s)": [t for t, _ in results],
                "Occupied": [r.n_occupied for _, r in results],
                "Available": [r.n_available for _, r in results],
            }).set_index("Time (s)")
            st.line_chart(df, color=["#d62728", "#2ca02c"])

            avg_ms = np.mean([r.inference_ms for _, r in results])
            st.caption(f"Average classification time per frame: {avg_ms:.1f} ms")
