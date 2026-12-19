"""Parking Occupancy Detection – Streamlit dashboard.

Run with:
    streamlit run app.py

Design: clean light theme in road-signage colours (theme in .streamlit/config.toml).
The one bold element is the blue "parking guidance sign" showing the free-space count,
like the signs at real car-park entrances. Everything else stays quiet.
"""

import html
import json
import tempfile
from pathlib import Path

import altair as alt
import cv2
import numpy as np
import pandas as pd
import streamlit as st
import torch

from core.classify import OccupancyClassifier
from core.config import DEFAULT_LAYOUT, MODELS_DIR, ROOT
from core.pipeline import FrameResult, process_frame
from core.spaces import load_spaces, parse_spaces
from core.video import iter_frames, video_info

IMAGE_TYPES = ["jpg", "jpeg", "png", "bmp"]
VIDEO_TYPES = ["mp4", "avi", "mov", "mkv"]
MAX_VIDEO_FRAMES = 300
DEMO_VIDEO_DIR = ROOT / "data" / "videos"

# Friendly names for the model files shown in the sidebar.
MODEL_NAMES = {"mobilenet_v3.pt": "MobileNetV3 Small", "cnn.pt": "Baseline CNN"}
HEURISTIC = "Placeholder (no trained model)"

# Colours (must match .streamlit/config.toml)
BLUE, GREEN, RED, INK, MUTED, LINE = "#1550C8", "#17904F", "#CF3B33", "#1D2733", "#5B6673", "#D9DEE4"

st.set_page_config(page_title="Parking occupancy", page_icon="🅿️", layout="wide")

# PyTorch uses every CPU core by default. On a laptop that makes it slower, not faster,
# because the threads compete with each other (measured: no gain beyond ~4 threads).
torch.set_num_threads(4)

STYLE = f"""
<style>
.block-container {{ padding-top: 3.6rem; max-width: 1400px; }}
h1, h2, h3 {{ letter-spacing: -0.01em; }}
.num {{ font-variant-numeric: tabular-nums; }}

/* Header */
.app-head {{ display: flex; align-items: center; gap: 14px; margin-bottom: 0.4rem; }}
.p-mark {{ width: 44px; height: 44px; border-radius: 8px; background: {BLUE}; color: #fff;
          display: grid; place-items: center; font-weight: 800; font-size: 28px; line-height: 1; }}
.app-head h1 {{ margin: 0; padding: 0; font-size: 1.9rem; font-weight: 800; color: {INK}; }}
.app-sub {{ color: {MUTED}; margin: 0 0 1.2rem 58px; font-size: 0.95rem; }}
.app-sub b {{ color: {INK}; font-weight: 600; }}

/* Parking guidance sign: the one bold element */
/* White inner border + blue outer edge, like an enamel road sign */
.pg-sign {{ background: {BLUE}; color: #fff; border-radius: 10px; padding: 16px 18px;
           display: flex; align-items: center; gap: 18px; margin: 3px;
           border: 3px solid #fff; box-shadow: 0 0 0 3px {BLUE}; }}
.pg-p {{ width: 64px; height: 64px; flex: none; border-radius: 8px; background: #fff; color: {BLUE};
        display: grid; place-items: center; font-weight: 800; font-size: 44px; line-height: 1; }}
.pg-free {{ font-size: 3.4rem; font-weight: 800; line-height: 1; font-variant-numeric: tabular-nums; }}
.pg-label {{ font-size: 1.05rem; font-weight: 600; margin-top: 4px; opacity: 0.95; }}
.pg-full {{ font-size: 1.6rem; font-weight: 800; letter-spacing: 0.02em; }}

/* Occupancy bar */
.occ {{ margin: 18px 0 6px; }}
.occ-row {{ display: flex; justify-content: space-between; font-size: 0.95rem; color: {MUTED}; }}
.occ-row b {{ color: {INK}; font-weight: 600; }}
.occ-bar {{ height: 10px; border-radius: 5px; background: #E6EAEE; overflow: hidden; margin-top: 6px; }}
.occ-fill {{ height: 100%; background: {RED}; }}

/* Bay map: free = outlined, occupied = solid (differs by shape, not only colour) */
.bays-title {{ font-weight: 600; margin: 20px 0 8px; color: {INK}; }}
.bays {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(38px, 1fr)); gap: 6px; }}
.bay {{ height: 38px; border-radius: 5px; display: grid; place-items: center;
       font-size: 0.85rem; font-weight: 600; font-variant-numeric: tabular-nums; }}
.bay.free {{ background: #fff; color: {GREEN}; border: 2px solid {GREEN}; }}
.bay.taken {{ background: {RED}; color: #fff; border: 2px solid {RED}; }}
.legend {{ display: flex; gap: 18px; margin-top: 10px; font-size: 0.88rem; color: {MUTED}; }}
.legend span::before {{ content: ""; display: inline-block; width: 12px; height: 12px;
                       border-radius: 3px; margin-right: 6px; vertical-align: -1px; }}
.legend .lf::before {{ border: 2px solid {GREEN}; background: #fff; }}
.legend .lt::before {{ background: {RED}; }}
.timing {{ margin-top: 14px; font-size: 0.85rem; color: {MUTED}; }}

/* Empty states */
.empty {{ border: 2px dashed {LINE}; border-radius: 10px; padding: 34px 24px; color: {MUTED};
         text-align: center; background: #fff; }}
.empty b {{ color: {INK}; display: block; font-size: 1.05rem; margin-bottom: 4px; }}
</style>
"""
st.markdown(STYLE, unsafe_allow_html=True)


# ---------------------------------------------------------------- helpers

@st.cache_resource
def get_classifier(weights_path: str | None) -> OccupancyClassifier:
    return OccupancyClassifier(weights_path)


def bgr_to_rgb(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def show_summary(r: FrameResult) -> None:
    """Right-hand panel: guidance sign, occupancy bar, bay map, timing."""
    if r.n_available:
        sign_text = (f'<div><div class="pg-free">{r.n_available}</div>'
                     f'<div class="pg-label">free of {r.total} spaces</div></div>')
    else:
        sign_text = f'<div><div class="pg-full">Full</div><div class="pg-label">all {r.total} spaces taken</div></div>'

    tiles = "".join(
        f'<div class="bay {"taken" if occ else "free"}" '
        f'title="Space {sid}: {"occupied" if occ else "free"}">{sid}</div>'
        for sid, occ in zip(r.space_ids, r.occupied)
    )
    st.markdown(f"""
<div class="pg-sign" role="img" aria-label="{r.n_available} of {r.total} spaces free">
  <div class="pg-p">P</div>{sign_text}
</div>
<div class="occ">
  <div class="occ-row"><span><b class="num">{r.occupancy_pct:.0f}%</b> full</span>
       <span class="num">{r.n_occupied} occupied</span></div>
  <div class="occ-bar"><div class="occ-fill" style="width:{r.occupancy_pct:.1f}%"></div></div>
</div>
<div class="bays-title">Spaces</div>
<div class="bays">{tiles}</div>
<div class="legend"><span class="lf">Free</span><span class="lt">Occupied</span></div>
<div class="timing num">Classified {r.total} spaces in {r.inference_ms:.0f} ms</div>
""", unsafe_allow_html=True)


def empty_state(title: str, text: str) -> None:
    st.markdown(f'<div class="empty"><b>{html.escape(title)}</b>{html.escape(text)}</div>',
                unsafe_allow_html=True)


# ---------------------------------------------------------------- sidebar

st.sidebar.header("Setup")

# Camera layout. It must match the camera position of the image/video:
# PKLot's UFPR04 camera was moved, so January 2013 footage needs ufpr04_jan2013.json.
st.sidebar.subheader("Camera layout")
layout_files = sorted(p.name for p in DEFAULT_LAYOUT.parent.glob("*.json"))
layout_choice = st.sidebar.selectbox(
    "Where the spaces are in the picture", layout_files,
    index=layout_files.index("ufpr04.json") if "ufpr04.json" in layout_files else 0,
    help="Use ufpr04.json for December 2012 footage and ufpr04_jan2013.json for January 2013. "
         "The camera was moved between them.",
)
spaces_upload = st.sidebar.file_uploader("Or upload a layout file", type=["json"])
try:
    if spaces_upload is not None:
        spaces, ref_size = parse_spaces(json.load(spaces_upload))
        layout_label = spaces_upload.name
    else:
        spaces, ref_size = load_spaces(DEFAULT_LAYOUT.parent / layout_choice)
        layout_label = layout_choice
except (ValueError, KeyError, json.JSONDecodeError) as e:
    st.sidebar.error(f"This layout file can't be read: {e}. Choose another file.")
    st.stop()

# Model
st.sidebar.subheader("Model")
weight_files = sorted(p.name for p in MODELS_DIR.glob("*.pt"))
options = weight_files + [HEURISTIC]
choice = st.sidebar.selectbox(
    "Classifier", options,
    index=options.index("mobilenet_v3.pt") if "mobilenet_v3.pt" in options else 0,
    format_func=lambda f: MODEL_NAMES.get(f, f),
)
weights_path = str(MODELS_DIR / choice) if choice in weight_files else None
try:
    classifier = get_classifier(weights_path)
except Exception as e:  # corrupt or incompatible checkpoint
    st.sidebar.error(f"{choice} can't be loaded ({e}). Choose another model.")
    st.stop()

model_label = MODEL_NAMES.get(choice, choice)
if classifier.mode == "model":
    val = classifier.metadata.get("val_report", {})
    if "accuracy" in val:
        st.sidebar.caption(f"Validation accuracy {val['accuracy']:.1%}, running on {classifier.device.upper()}")
else:
    st.sidebar.warning("No trained model selected. The placeholder is for layout testing only; "
                       "its results are not meaningful.")

st.sidebar.subheader("Video")
sample_every = st.sidebar.slider("Check the car park every (seconds)", 0.5, 10.0, 1.0, 0.5)


# ---------------------------------------------------------------- header

st.markdown(f"""
<div class="app-head"><div class="p-mark">P</div><h1>Parking occupancy</h1></div>
<p class="app-sub">Red spaces are occupied, green spaces are free.
Model <b>{html.escape(model_label)}</b>, layout <b>{html.escape(layout_label)}</b>, {len(spaces)} spaces.</p>
""", unsafe_allow_html=True)

tab_img, tab_vid = st.tabs(["Photo", "Video"])

# ---------------------------------------------------------------- photo
with tab_img:
    img_file = st.file_uploader("Upload a photo of the car park", type=IMAGE_TYPES, key="img")
    if img_file is None:
        empty_state("No photo yet", "Upload a JPG or PNG from the camera to see which spaces are free.")
    else:
        frame = cv2.imdecode(np.frombuffer(img_file.read(), dtype=np.uint8), cv2.IMREAD_COLOR)
        if frame is None:
            st.error("This file isn't a readable image. Upload a JPG, PNG or BMP file.")
        else:
            result = process_frame(frame, spaces, ref_size, classifier)
            left, right = st.columns([2.3, 1], gap="large")
            with left:
                st.image(bgr_to_rgb(result.annotated), width="stretch")
                with st.expander("Compare with the original photo"):
                    st.image(bgr_to_rgb(frame), width="stretch")
            with right:
                show_summary(result)

# ---------------------------------------------------------------- video
with tab_vid:
    demo_videos = sorted(p.name for p in DEMO_VIDEO_DIR.glob("*.mp4")) if DEMO_VIDEO_DIR.exists() else []
    src_col, up_col = st.columns(2, gap="large")
    demo_choice = src_col.selectbox("Demo video", ["None"] + demo_videos)
    vid_file = up_col.file_uploader("Or upload a recorded video", type=VIDEO_TYPES, key="vid")

    video_path, video_name, tmp_path = None, None, None
    if vid_file is not None:
        with tempfile.NamedTemporaryFile(delete=False, suffix=Path(vid_file.name).suffix) as tmp:
            tmp.write(vid_file.read())
            video_path = tmp_path = tmp.name
        video_name = vid_file.name
    elif demo_choice != "None":
        video_path, video_name = str(DEMO_VIDEO_DIR / demo_choice), demo_choice

    if video_path is None:
        empty_state("No video yet", "Pick a demo video or upload a recording, then analyse it.")
    else:
        try:
            info = video_info(video_path)
        except ValueError:
            st.error("This video can't be opened. Upload an MP4, AVI, MOV or MKV file.")
            st.stop()

        duration = info["frame_count"] / max(info["fps"], 1)
        st.caption(f"{video_name}: {duration:.0f} s, {info['width']}×{info['height']}")

        # Results belong to one video + layout + model + sampling; anything else is stale.
        run_key = (video_name, layout_label, choice, sample_every)
        if st.session_state.get("video_key") != run_key:
            st.session_state.pop("video_results", None)

        if st.button("Analyse video", type="primary"):
            results: list[tuple[float, FrameResult]] = []
            expected = max(int(duration / sample_every), 1)
            progress = st.progress(0.0, text="Analysing…")
            for _, t, frame in iter_frames(video_path, sample_every, MAX_VIDEO_FRAMES):
                results.append((t, process_frame(frame, spaces, ref_size, classifier)))
                progress.progress(min(len(results) / expected, 1.0),
                                  text=f"Analysed {len(results)} of about {expected} moments")
            progress.empty()
            if results:
                st.session_state["video_results"] = results
                st.session_state["video_key"] = run_key
            else:
                st.error("No frames could be read from this video. Try another file.")
        if tmp_path:
            Path(tmp_path).unlink(missing_ok=True)

        results = st.session_state.get("video_results")
        if results:
            idx = (st.select_slider("Moment in the video", options=list(range(len(results))),
                                    value=len(results) - 1,
                                    format_func=lambda i: f"{results[i][0]:.0f} s")
                   if len(results) > 1 else 0)
            t, r = results[idx]
            left, right = st.columns([2.3, 1], gap="large")
            left.image(bgr_to_rgb(r.annotated), width="stretch")
            with right:
                show_summary(r)

            st.subheader("Free spaces over time")
            df = pd.DataFrame({
                "Time (s)": [t for t, _ in results],
                "Free spaces": [r.n_available for _, r in results],
            })
            # A fixed (non-zoomable) chart, so scrolling the page never zooms it by accident.
            chart = (
                alt.Chart(df)
                .mark_area(line={"color": GREEN, "strokeWidth": 2}, color=GREEN, opacity=0.12)
                .encode(
                    x=alt.X("Time (s):Q", title="Time in video (s)"),
                    y=alt.Y("Free spaces:Q", scale=alt.Scale(domain=[0, r.total]), title="Free spaces"),
                    tooltip=["Time (s)", "Free spaces"],
                )
                .properties(height=240)
                .configure_axis(labelColor=MUTED, titleColor=MUTED, gridColor="#E6EAEE", domainColor=LINE)
                .configure_view(strokeWidth=0)
            )
            st.altair_chart(chart, width="stretch")
            avg_ms = np.mean([r.inference_ms for _, r in results])
            st.caption(f"{len(results)} moments analysed, {avg_ms:.0f} ms per moment on average")
        elif video_path:
            st.caption("Press Analyse video to check every space through the recording.")
