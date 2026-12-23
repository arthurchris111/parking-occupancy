"""Parking Occupancy Detection - Streamlit dashboard.

Run with:
    streamlit run app.py
"""

from html import escape

import cv2
import numpy as np
import pandas as pd
import streamlit as st

from core.auto_detect import DetectorUnavailable, detect_frame
from core.classify import OccupancyClassifier
from core.config import CONFIG_DIR, MODELS_DIR
from core.imageio import decode_image
from core.layout_match import (MATCH_STRONG, MATCH_WEAK, LayoutMatch, best_from_ranked,
                               match_layouts)
from core.layouts import PRESENTATION_LAYOUTS
from core.pipeline import FrameResult, process_frame
from core.spaces import check_layout_fit, layout_fingerprint, load_spaces
from core.video import analysis_signature, cache_upload, content_id, iter_frames, video_info


ROOT = CONFIG_DIR.parent
IMAGE_TYPES = ["jpg", "jpeg", "png", "bmp"]
VIDEO_TYPES = ["mp4", "avi", "mov", "mkv"]
MAX_VIDEO_FRAMES = 300
AUTO_LAYOUT = "Automatic (no layout needed)"

st.set_page_config(
    page_title="Parking Occupancy Detection",
    page_icon=str(ROOT / "assets" / "logo.png"),
    layout="wide",
    initial_sidebar_state="expanded",
)

# --------------------------------------------------------------------- styles
CSS = """
<style>
  :root {
    --ink:#0f172a; --muted:#64748b; --line:#e5e8ee; --surface:#ffffff;
    --bg:#f7f8fa; --accent:#2563eb; --ok:#15803d; --bad:#b91c1c; --warn:#b45309;
  }
  html, body, [data-testid="stAppViewContainer"] { background: var(--bg); }
  html, body, [class*="css"], button, input, textarea, select, label {
    font-family: "Inter", -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
    color: var(--ink);
  }
  .block-container { padding-top: 2.3rem; padding-bottom: 3.5rem; max-width: 1180px; }
  [data-testid="stAppDeployButton"] { display: none; }
  [data-testid="stHeader"] { background: transparent; }

  /* header */
  .app-kicker { font-size:11px; letter-spacing:.12em; text-transform:uppercase;
                color:var(--muted); font-weight:600; margin-bottom:12px; }
  .app-title { font-size:31px; line-height:1.15; font-weight:650; letter-spacing:-.022em;
               margin:0 0 10px; }
  .app-sub { color:var(--muted); font-size:14.5px; line-height:1.6; max-width:680px; margin:0; }
  .app-rule { height:1px; background:var(--line); margin:24px 0 4px; }

  /* sidebar */
  [data-testid="stSidebar"] { background:var(--surface); border-right:1px solid var(--line); }
  [data-testid="stSidebar"] .block-container { padding-top:1.5rem; }
  .side-title { font-size:14px; font-weight:650; letter-spacing:-.01em; margin:0 0 2px; }
  .side-note { font-size:12px; color:var(--muted); margin:0 0 4px; }
  .side-section { font-size:11px; text-transform:uppercase; letter-spacing:.09em;
                  color:var(--muted); font-weight:650; margin:24px 0 8px; }
  .status-card { border:1px solid var(--line); border-radius:10px; padding:11px 13px;
                 background:#fbfcfe; margin-top:6px; }
  .status-row { display:flex; justify-content:space-between; gap:12px; font-size:12.5px; padding:2px 0; }
  .status-row > span:first-child { color:var(--muted); }
  .status-row > span:last-child { font-weight:560; text-align:right; }

  /* tabs */
  [data-testid="stTabs"] [data-baseweb="tab-list"] { gap:28px; border-bottom:1px solid var(--line); }
  [data-testid="stTabs"] [data-baseweb="tab"] { background:transparent; padding:10px 1px;
                 font-size:14px; font-weight:520; color:var(--muted); }
  [data-testid="stTabs"] [aria-selected="true"] { color:var(--ink); }
  [data-testid="stTabs"] [data-baseweb="tab-highlight"] { background:var(--ink); height:2px; }
  [data-testid="stTabs"] [data-baseweb="tab-border"] { background:transparent; }

  /* metrics */
  .metrics { display:flex; gap:14px; flex-wrap:wrap; margin:16px 0 2px; }
  .metric { flex:1 1 150px; background:var(--surface); border:1px solid var(--line);
            border-radius:12px; padding:14px 16px 13px; }
  .metric-label { font-size:10.5px; text-transform:uppercase; letter-spacing:.09em;
                  color:var(--muted); font-weight:650; }
  .metric-value { font-size:27px; font-weight:650; letter-spacing:-.025em; margin-top:5px;
                  font-variant-numeric:tabular-nums; }
  .metric-value .unit { font-size:15px; font-weight:600; color:var(--muted); margin-left:1px; }
  .metric.is-bad .metric-value { color:var(--bad); }
  .metric.is-ok .metric-value { color:var(--ok); }
  .metric-foot { font-size:12px; color:var(--muted); margin:10px 0 0; }
  .legend { display:flex; gap:18px; margin:2px 0 0; font-size:12.5px; color:var(--muted); }
  .legend span { display:inline-flex; align-items:center; }
  .legend i { width:8px; height:8px; border-radius:50%; display:inline-block; margin-right:7px; }
  .legend .occ { background:#dc2626; }
  .legend .avail { background:#15803d; }
  .gap { height:10px; }

  /* banners */
  .banner { display:flex; gap:12px; align-items:stretch; border:1px solid; border-radius:10px;
            padding:12px 15px; margin:16px 0 6px; font-size:13.5px; line-height:1.5; }
  .banner .bar { width:3px; flex:none; border-radius:2px; }
  .banner strong { display:block; font-weight:650; margin-bottom:2px; }
  .banner.error { background:#fef2f2; border-color:#f7d4d4; color:#7f1d1d; }
  .banner.error .bar { background:#dc2626; }
  .banner.warn { background:#fffbeb; border-color:#fbe6ad; color:#78350f; }
  .banner.warn .bar { background:#d97706; }
  .banner.info { background:#f5f8ff; border-color:#dbe6ff; color:#1e3a8a; }
  .banner.info .bar { background:var(--accent); }

  /* empty state */
  .empty { border:1px dashed #d5dae3; border-radius:14px; padding:34px 30px; text-align:center;
           background:var(--surface); margin-top:18px; }
  .empty h3 { margin:0 0 8px; font-size:16px; font-weight:650; }
  .empty p { color:var(--muted); margin:0 auto; max-width:480px; font-size:13.5px; line-height:1.6; }

  /* media */
  [data-testid="stImage"] img { border-radius:10px; border:1px solid var(--line); }
  [data-testid="stCaptionContainer"] { color:var(--muted); }
  [data-testid="stFileUploaderDropzone"] { background:var(--surface); border:1px dashed #cfd6e2;
              border-radius:12px; padding:16px 18px; }
  [data-testid="stFileUploaderDropzone"]:hover { border-color:#9aa9c1; }
  [data-testid="stFileUploaderDropzoneInstructions"] small { color:#94a3b8; }
  [data-testid="stDataFrame"] { border:1px solid var(--line); border-radius:10px; overflow:hidden; }
  [data-testid="stExpander"] details { border:1px solid var(--line); border-radius:10px;
              background:var(--surface); overflow:hidden; }
  [data-testid="stExpander"] summary { font-size:13.5px; font-weight:520; color:#334155; }
  [data-testid="stExpander"] summary:hover { color:var(--ink); }
  .stButton > button, [data-testid^="stBaseButton"] { border-radius:9px; font-size:13.5px; }
  [data-testid="stBaseButton-primary"] { background:var(--ink); border-color:var(--ink); color:#fff; }
  [data-testid="stSlider"] [data-baseweb="slider"] div[role="slider"] { background:var(--ink); }

  .section-label { font-size:11px; text-transform:uppercase; letter-spacing:.09em;
                   color:var(--muted); font-weight:650; margin:30px 0 10px; }
  .tool-frame { border:1px solid var(--line); border-radius:12px; overflow:hidden; margin-top:12px; }
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


# -------------------------------------------------------------------- helpers
@st.cache_resource
def get_classifier(weights_path: str | None) -> OccupancyClassifier:
    return OccupancyClassifier(weights_path)


def bgr_to_rgb(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def banner(kind: str, title: str, detail: str) -> None:
    st.markdown(
        f'<div class="banner {kind}"><div class="bar"></div>'
        f"<div><strong>{escape(title)}</strong>{escape(detail)}</div></div>",
        unsafe_allow_html=True,
    )


def metric_cards(r: FrameResult) -> None:
    foot = (f"Detected in {r.inference_ms:.0f} ms" if r.method == "auto"
            else f"Classified in {r.inference_ms:.0f} ms")
    st.markdown(
        '<div class="metrics">'
        f'<div class="metric"><div class="metric-label">Total bays</div>'
        f'<div class="metric-value">{r.total}</div></div>'
        f'<div class="metric is-bad"><div class="metric-label">Occupied</div>'
        f'<div class="metric-value">{r.n_occupied}</div></div>'
        f'<div class="metric is-ok"><div class="metric-label">Available</div>'
        f'<div class="metric-value">{r.n_available}</div></div>'
        f'<div class="metric"><div class="metric-label">Occupancy</div>'
        f'<div class="metric-value">{r.occupancy_pct:.1f}<span class="unit">%</span></div></div>'
        "</div>"
        f'<p class="metric-foot">{escape(foot)}</p>'
        '<div class="legend"><span><i class="occ"></i>Occupied</span>'
        '<span><i class="avail"></i>Available</span></div>',
        unsafe_allow_html=True,
    )


def layout_banner(r: FrameResult) -> bool:
    """Warn when the selected layout does not fit the uploaded image."""
    if r.layout_severity == "ok":
        return True
    if r.layout_severity == "warn":
        banner("warn", "Layout may not fit this image", " " + r.layout_message)
        return True
    banner("error", "Layout does not match this image", " " + r.layout_message)
    return False


def space_table(r: FrameResult) -> None:
    df = pd.DataFrame({
        "Bay": r.space_ids,
        "Status": ["Occupied" if o else "Available" for o in r.occupied],
    })
    with st.expander("Per-bay status", expanded=False):
        st.dataframe(df, hide_index=True, width="stretch")


def scene_status(ranked: list[LayoutMatch], layout_name: str) -> tuple[str, str]:
    """Compare the photo with the reference image of the layout in use.

    Returns ("ok" | "warn" | "error", message). A layout without a reference photo
    cannot be verified, so it warns instead of silently passing as valid.
    """
    match = next((m for m in ranked if m.name == layout_name), None)
    if match is None:
        return "warn", "No reference photo for this layout."
    if match.confidence < MATCH_WEAK or match.inliers < 25:
        return "error", f"This photo does not match {layout_name} ({match.confidence:.0%} feature match)."
    if match.confidence < MATCH_STRONG:
        return "warn", f"Partial match with {layout_name} ({match.confidence:.0%})."
    return "ok", ""


def match_caption(ranked: list[LayoutMatch], layout_name: str) -> None:
    match = next((m for m in ranked if m.name == layout_name), None)
    if match is not None and match.is_strong:
        st.caption(f"{layout_name} · {match.confidence:.0%} match")


@st.cache_data(show_spinner=False, max_entries=8)
def cached_auto_detect(raw: bytes) -> tuple[FrameResult | None, str]:
    """Automatic bay detection for one uploaded image, cached while the session lasts."""
    frame = decode_image(raw)
    if frame is None:
        return None, "Image could not be read."
    try:
        return detect_frame(frame)
    except DetectorUnavailable as e:
        return None, str(e)
    except Exception as e:  # keep the dashboard usable if a model/runtime error occurs
        return None, f"Automatic detection failed: {e}"


def empty_state(title: str, body: str) -> None:
    st.markdown(
        f'<div class="empty"><h3>{escape(title)}</h3><p>{escape(body)}</p></div>',
        unsafe_allow_html=True,
    )


# -------------------------------------------------------------------- sidebar
st.sidebar.markdown('<div class="side-title">Configuration</div>', unsafe_allow_html=True)

# Layouts verified against their reference photo. Each belongs to one camera view.
BUILTIN_LAYOUTS = {
    "Aerial top-down (demo photo)": CONFIG_DIR / "aerial_spaces.json",
    "PKLot PUCPR (demo)": CONFIG_DIR / "pklot_pucpr_spaces.json",
    "PKLot UFPR05 (demo)": CONFIG_DIR / "pklot_ufpr05_spaces.json",
}

# Presentation views are recognised automatically but kept out of the dropdown.
ALL_LAYOUTS = {**BUILTIN_LAYOUTS, **PRESENTATION_LAYOUTS}

st.sidebar.markdown('<div class="side-section">1. Layout</div>', unsafe_allow_html=True)
layout_choice = st.sidebar.selectbox(
    "Layout", [AUTO_LAYOUT] + list(BUILTIN_LAYOUTS),
    label_visibility="collapsed", key="builtin_layout",
    help="Automatic recognises saved views and detects bays in other top-down views.",
)
if layout_choice == AUTO_LAYOUT:
    spaces, ref_size = None, None
    layout_label = AUTO_LAYOUT
    layout_hash = "auto"
else:
    try:
        spaces, ref_size = load_spaces(BUILTIN_LAYOUTS[layout_choice])
    except (OSError, ValueError, KeyError) as e:
        st.sidebar.error(f"Could not load layout: {e}")
        st.stop()
    layout_label = layout_choice
    layout_hash = layout_fingerprint(spaces, ref_size)

st.sidebar.markdown('<div class="side-section">2. Model</div>', unsafe_allow_html=True)
weight_files = sorted(p.name for p in MODELS_DIR.glob("*.pt"))
if not weight_files:
    st.sidebar.error("No trained models found in models/.")
    st.stop()
# MobileNetV3 is the documented final model; start there instead of alphabetical cnn.pt.
PREFERRED_MODEL = "mobilenet_v3.pt"
default_model = weight_files.index(PREFERRED_MODEL) if PREFERRED_MODEL in weight_files else 0
choice = st.sidebar.selectbox("Model", weight_files, index=default_model, key="model",
                             label_visibility="collapsed")
try:
    classifier = get_classifier(str(MODELS_DIR / choice))
except Exception as e:  # corrupt or incompatible checkpoint
    st.sidebar.error(f"Could not load {choice}: {e}")
    st.stop()
if classifier.mode != "model":
    st.sidebar.error(f"{choice} is not a valid trained model.")
    st.stop()

val = classifier.metadata.get("val_report", {})
accuracy = f"{val['accuracy']:.1%}" if "accuracy" in val else "n/a"
model_rows = [
    ("Model", str(classifier.metadata.get("arch", choice))),
    ("Device", str(classifier.device).upper()),
    ("Validation", accuracy),
]
sidebar_layout = "Automatic" if layout_choice == AUTO_LAYOUT else layout_label
sidebar_bays = str(len(spaces)) if spaces is not None else "Auto"
st.sidebar.markdown(
    '<div class="status-card">'
    + "".join(
        f'<div class="status-row"><span>{escape(k)}</span><span>{escape(v)}</span></div>'
        for k, v in [("Layout", sidebar_layout), ("Bays", sidebar_bays)] + model_rows
    )
    + "</div>",
    unsafe_allow_html=True,
)

st.sidebar.markdown('<div class="side-section">3. Video sampling</div>', unsafe_allow_html=True)
sample_every = st.sidebar.slider("Seconds per frame", 0.5, 10.0, 1.0, 0.5)


# ----------------------------------------------------------------------- main
st.markdown(
    '<div class="app-kicker">Parking analytics</div>'
    '<div class="app-title">Parking occupancy detection</div>'
    '<p class="app-sub">Upload a parking-lot photo or video to detect bays and count '
    "occupancy automatically.</p>"
    '<div class="app-rule"></div>',
    unsafe_allow_html=True,
)

tab_img, tab_vid = st.tabs(["Image", "Video"])

# ----- Image -----
with tab_img:
    img_file = st.file_uploader("Upload a parking lot image", type=IMAGE_TYPES, key="img")

    if img_file is None:
        empty_state("No image selected", "Upload a JPG, PNG or BMP photo of a parking lot.")
    else:
        raw = img_file.getvalue()
        # decode_image applies the EXIF orientation, so a phone photo arrives upright
        # instead of being rejected by the layout check as the wrong shape.
        frame = decode_image(raw)
        if frame is None:
            banner("error", "Image could not be read",
                   " Upload a valid JPG, PNG or BMP file.")
        else:
            # Which camera view is this? Match the scene against every layout that has a
            # reference thumbnail, so a known view needs no selection at all.
            ranked = match_layouts(frame, ALL_LAYOUTS)
            found = best_from_ranked(ranked)
            auto_mode = layout_choice == AUTO_LAYOUT

            if auto_mode:
                result = None
                used_name = None
                if found is not None:
                    matched_spaces, matched_ref = load_spaces(ALL_LAYOUTS[found.name])
                    candidate = process_frame(frame, matched_spaces, matched_ref, classifier)
                    if candidate.layout_severity != "error":
                        result, used_name = candidate, found.name
                if result is not None:
                    match_caption(ranked, used_name)
                    metric_cards(result)
                    st.markdown('<div class="gap"></div>', unsafe_allow_html=True)
                    left, right = st.columns(2)
                    left.image(bgr_to_rgb(frame), caption="Original", width="stretch")
                    right.image(bgr_to_rgb(result.annotated), caption="Detection result",
                                width="stretch")
                    space_table(result)
                else:
                    auto_result, reason = cached_auto_detect(raw)
                    if auto_result is not None:
                        st.caption("Bays detected automatically.")
                        metric_cards(auto_result)
                        st.markdown('<div class="gap"></div>', unsafe_allow_html=True)
                        left, right = st.columns(2)
                        left.image(bgr_to_rgb(frame), caption="Original", width="stretch")
                        right.image(bgr_to_rgb(auto_result.annotated),
                                    caption="Automatic detection", width="stretch")
                        space_table(auto_result)
                    else:
                        banner("error", "Could not detect bays",
                               " " + reason + " Works best on overhead parking views.")
                        st.markdown('<div class="gap"></div>', unsafe_allow_html=True)
                        st.image(bgr_to_rgb(frame), caption="Original", width="stretch")
            else:
                result = process_frame(frame, spaces, ref_size, classifier)
                aspect_usable = layout_banner(result)
                scene_severity, scene_message = scene_status(ranked, layout_choice)
                if aspect_usable and scene_severity == "warn":
                    banner("warn", "Check that the boxes line up", " " + scene_message)
                if aspect_usable and scene_severity == "error":
                    banner("error", "This photo is not from this camera", " " + scene_message)
                usable = aspect_usable and scene_severity != "error"

                if usable:
                    match_caption(ranked, layout_choice)
                    metric_cards(result)
                    st.markdown('<div class="gap"></div>', unsafe_allow_html=True)
                    left, right = st.columns(2)
                    left.image(bgr_to_rgb(frame), caption="Original", width="stretch")
                    right.image(bgr_to_rgb(result.annotated), caption="Detection result",
                                width="stretch")
                    space_table(result)
                else:
                    # Keep unreliable layout results hidden instead of showing wrong numbers.
                    banner("info", "No reliable result for this photo",
                           " The selected layout does not fit this view. Choose Automatic to "
                           "detect bays instead.")
                    st.markdown('<div class="gap"></div>', unsafe_allow_html=True)
                    st.image(bgr_to_rgb(frame), caption="Original", width="stretch")

# ----- Video -----
with tab_vid:
    vid_file = st.file_uploader("Upload a recorded parking lot video", type=VIDEO_TYPES,
                                key="vid")

    if vid_file is None:
        empty_state("No video selected", "Upload an MP4, AVI, MOV or MKV file, then press "
                   "Analyse video.")
    else:
        # Written once per distinct upload, then reused: see core.video.cache_upload.
        raw = vid_file.getvalue()
        video_id = content_id(raw)
        tmp_path = cache_upload(raw, vid_file.name)

        try:
            info = video_info(str(tmp_path))
        except ValueError:
            banner("error", "Video could not be opened",
                   " Upload a valid MP4, AVI, MOV or MKV file.")
            tmp_path.unlink(missing_ok=True)
            st.stop()

        st.caption(f"{info['width']}×{info['height']} · {info['fps']:.1f} fps · "
                   f"{info['frame_count']} frames")

        cap = cv2.VideoCapture(str(tmp_path))
        ok, first_frame = cap.read()
        cap.release()

        auto_mode = layout_choice == AUTO_LAYOUT
        video_plan = "layout"
        plan_label = layout_label
        plan_spaces, plan_ref, plan_hash = spaces, ref_size, layout_hash
        plan_issue = ""
        ranked: list[LayoutMatch] = []

        if auto_mode:
            found = None
            if ok:
                ranked = match_layouts(first_frame, ALL_LAYOUTS)
                found = best_from_ranked(ranked)
            if found is not None:
                matched_spaces, matched_ref = load_spaces(ALL_LAYOUTS[found.name])
                fit = check_layout_fit(matched_ref, (info["width"], info["height"]))
                if fit.severity != "error":
                    plan_label = found.name
                    plan_spaces, plan_ref = matched_spaces, matched_ref
                    plan_hash = layout_fingerprint(plan_spaces, plan_ref)
                else:
                    found = None
            if found is None:
                video_plan = "auto"
                plan_label = "Automatic detection"
                plan_spaces, plan_ref, plan_hash = [], None, "auto"
                if not ok:
                    plan_issue = "The first frame could not be read."
                else:
                    try:
                        _, plan_issue = detect_frame(first_frame)
                    except DetectorUnavailable as e:
                        plan_issue = str(e)

        # Old results must not survive a change of video, layout, geometry, model or plan.
        signature = analysis_signature(
            video_id, plan_label, choice, sample_every,
            len(plan_spaces) if video_plan == "layout" else 0,
            layout_hash=plan_hash,
        )
        if st.session_state.get("video_signature") != signature:
            st.session_state["video_results"] = None
            st.session_state["video_signature"] = signature

        if video_plan == "layout":
            video_fit = check_layout_fit(plan_ref, (info["width"], info["height"]))
            if video_fit.severity == "error":
                banner("error", "This layout does not fit this video", " " + video_fit.message)
            elif video_fit.severity == "warn":
                banner("warn", "Check the layout before analysing", " " + video_fit.message)

            video_scene = ("ok", "")
            if not auto_mode:
                if not ok:
                    video_scene = ("error", "The first frame could not be read.")
                else:
                    if not ranked:
                        ranked = match_layouts(first_frame, ALL_LAYOUTS)
                    video_scene = scene_status(ranked, plan_label)
            if video_scene[0] == "warn" and video_fit.severity != "error":
                banner("warn", "Check that the boxes line up", " " + video_scene[1])
            elif video_scene[0] == "error":
                banner("error", "This video is not from this camera", " " + video_scene[1])
            can_analyse = video_fit.severity != "error" and video_scene[0] != "error"
        else:
            if plan_issue:
                banner("error", "Could not detect bays in this video",
                       " " + plan_issue + " Works best on overhead views.")
            else:
                st.caption("Bays will be detected automatically in each sampled frame.")
            can_analyse = not plan_issue

        if st.button("Analyse video", type="primary", disabled=not can_analyse):
            results: list[tuple[float, FrameResult]] = []
            expected = max(int(info["frame_count"] / max(info["fps"], 1) / sample_every), 1)
            progress = st.progress(0.0, text="Processing frames…")
            preview = st.empty()

            for _, t, frame in iter_frames(tmp_path, sample_every, MAX_VIDEO_FRAMES):
                if video_plan == "layout":
                    r = process_frame(frame, plan_spaces, plan_ref, classifier)
                else:
                    try:
                        r, _ = detect_frame(frame)
                    except DetectorUnavailable:
                        r = None
                    if r is None:
                        continue
                results.append((t, r))
                preview.image(bgr_to_rgb(r.annotated), caption=f"t = {t:.1f}s",
                              width="stretch")
                progress.progress(min(len(results) / expected, 1.0),
                                  text=f"Processed {len(results)} frames")

            progress.empty()
            preview.empty()

            if not results:
                banner("error", "No frames could be read",
                       " No frame in this video could be decoded reliably.")
            else:
                st.session_state["video_results"] = results

        results = st.session_state.get("video_results")
        if results and can_analyse:
            if video_plan == "layout" and ranked:
                match_caption(ranked, plan_label)
            elif video_plan == "auto":
                st.caption("Bays detected automatically.")
            idx = st.slider("Frame", 0, len(results) - 1, len(results) - 1,
                            format="%d") if len(results) > 1 else 0
            t, r = results[idx]
            if r.layout_severity == "error":
                banner("error", "This video is not from this camera", " " + r.layout_message)
            else:
                if r.layout_severity == "warn":
                    banner("warn", "Check that the boxes line up", " " + r.layout_message)
                metric_cards(r)
                st.image(bgr_to_rgb(r.annotated), caption=f"t = {t:.1f}s",
                         width="stretch")
                if r.layout_severity == "ok":
                    space_table(r)

                st.markdown('<div class="section-label">Occupancy over time</div>',
                            unsafe_allow_html=True)
                df = pd.DataFrame({
                    "Time (s)": [t for t, _ in results],
                    "Occupied": [r.n_occupied for _, r in results],
                    "Available": [r.n_available for _, r in results],
                }).set_index("Time (s)")
                st.line_chart(df, color=["#dc2626", "#15803d"])

                avg_ms = np.mean([r.inference_ms for _, r in results])
                verb = "detection" if r.method == "auto" else "classification"
                st.caption(f"Average {verb} time per frame: {avg_ms:.0f} ms")
