"""Parking Occupancy Detection - Streamlit dashboard.

Run with:
    streamlit run app.py

Design: clean light theme in road-signage colours (theme in .streamlit/config.toml).
The one bold element is the blue "parking guidance sign" showing the free-space count,
like the signs at real car-park entrances. Everything else stays quiet.
"""

import html
import json
import tempfile
from dataclasses import dataclass
from pathlib import Path

import altair as alt
import cv2
import numpy as np
import pandas as pd
import streamlit as st
import torch

from core.auto_detect import DetectorUnavailable, detect_frame
from core.classify import OccupancyClassifier
from core.config import CONFIG_DIR, MODELS_DIR, ROOT
from core.cars import CarDetections, CarDetector, draw_cars, draw_guesses, outside_spaces
from core.gaps import guess_free_spaces
from core.layout_match import load_refs, match_layout
from core.pipeline import FrameResult, process_frame
from core.spaces import load_spaces, parse_spaces, scale_spaces
from core.video import iter_frames, video_info


ROOT = CONFIG_DIR.parent
IMAGE_TYPES = ["jpg", "jpeg", "png", "bmp"]
VIDEO_TYPES = ["mp4", "avi", "mov", "mkv"]
MAX_VIDEO_FRAMES = 300
DEMO_VIDEO_DIR = ROOT / "data" / "videos"
DEMO_PHOTO_DIR = ROOT / "data" / "samples"

DEFAULT_MODEL = "mobilenet_v3.pt"
MODEL_NAMES = {"mobilenet_v3.pt": "MobileNetV3 Small", "cnn.pt": "Baseline CNN"}
HEURISTIC = "Placeholder (no trained model)"
LAYOUT_NAMES = {
    "ufpr04.json": "UFPR04 camera, December 2012",
    "ufpr04_dec28.json": "UFPR04 camera, 28–29 December 2012",
    "ufpr04_jan2013.json": "UFPR04 camera, January 2013",
    "ufpr05.json": "UFPR05 camera",
    "pucpr.json": "PUCPR camera",
    "sample_spaces.json": "Example layout (for testing)",
}
DEMO_CAMERAS = {
    "ufpr04-dec": "UFPR04 (Dec)", "ufpr04-dec28": "UFPR04 (28 Dec)", "ufpr04-jan": "UFPR04 (Jan)",
    "ufpr05": "UFPR05", "pucpr": "PUCPR",
}

# Colours (must match .streamlit/config.toml)
BLUE, GREEN, RED, INK, MUTED, LINE = "#1550C8", "#17904F", "#CF3B33", "#1D2733", "#5B6673", "#D9DEE4"

st.set_page_config(page_title="Parking occupancy", page_icon="🅿️", layout="wide", initial_sidebar_state="collapsed")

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
.bays-more {{ display: flex; align-items: center; gap: 10px; margin-top: 8px;
              font-size: 0.88rem; color: {MUTED}; }}
.bays-more .bay {{ height: 30px; padding: 0 10px; }}
.legend {{ display: flex; gap: 18px; margin-top: 10px; font-size: 0.88rem; color: {MUTED}; }}
.legend span::before {{ content: ""; display: inline-block; width: 12px; height: 12px;
                       border-radius: 3px; margin-right: 6px; vertical-align: -1px; }}
.legend .lf::before {{ border: 2px solid {GREEN}; background: #fff; }}
.legend .lt::before {{ background: {RED}; }}
.timing {{ margin-top: 14px; font-size: 0.85rem; color: {MUTED}; }}
.cars-line {{ margin-top: 10px; font-size: 0.9rem; color: {MUTED}; padding-left: 10px;
             border-left: 3px solid {RED}; }}
.cars-line b {{ color: {INK}; }}
.note {{ margin-top: 14px; font-size: 0.92rem; color: {MUTED}; line-height: 1.45; }}

/* Empty states */
.empty {{ border: 2px dashed {LINE}; border-radius: 10px; padding: 34px 24px; color: {MUTED};
         text-align: center; background: #fff; }}
.empty b {{ color: {INK}; display: block; font-size: 1.05rem; margin-bottom: 4px; }}
</style>
"""
st.markdown(STYLE, unsafe_allow_html=True)


# ---------------------------------------------------------------- helpers

# -------------------------------------------------------------------- helpers
@st.cache_resource
def get_classifier(weights_path: str | None) -> OccupancyClassifier:
    return OccupancyClassifier(weights_path)


@st.cache_resource
def get_car_detector() -> CarDetector | None:
    """None when the detector file is missing: the app then works without car boxes."""
    try:
        return CarDetector()
    except (FileNotFoundError, ImportError):
        return None


@st.cache_resource
def get_layout_refs() -> dict[str, np.ndarray]:
    return load_refs()


@st.cache_resource
def get_layout(name: str):
    return load_spaces(CONFIG_DIR / name)


def demo_photo_name(file: str) -> str:
    """pucpr_sunny_busy_83of100.jpg -> 'PUCPR · sunny · busy (83 of 100 taken)'"""
    if file == "None":
        return "None"
    try:
        camera, weather, level, counts = file.rsplit(".", 1)[0].split("_")
        occupied, total = counts.split("of")
    except ValueError:  # a photo someone added by hand
        return file
    return f"{DEMO_CAMERAS.get(camera, camera)} · {weather} · {level} ({occupied} of {total} taken)"


def bgr_to_rgb(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def counts(r: FrameResult | None, cars: CarDetections | None) -> tuple[int, int, int]:
    """(free, occupied, total) for the whole picture.

    Mapped spaces come from the classifier. Cars outside the map count as occupied spaces,
    and guessed gaps between cars (core/gaps.py) count as free spaces.
    """
    guessed = len(cars.free_guesses) if cars is not None and cars.free_guesses is not None else 0
    if r is None:
        occupied = cars.count if cars is not None else 0
        return guessed, occupied, guessed + occupied
    outside = (cars.n_outside or 0) if cars is not None else 0
    return r.n_available + guessed, r.n_occupied + outside, r.total + outside + guessed


def show_summary(r: FrameResult, cars: CarDetections | None = None) -> None:
    """Right-hand panel: guidance sign, occupancy bar, bay map, timing.

    Cars the detector found outside the mapped spaces are parked too, so they count as
    occupied spaces. Free spaces can only be seen inside the map, so that number is unchanged.
    """
    n_free, n_occ, total = counts(r, cars)
    extra = (cars.n_outside or 0) if cars else 0
    guessed = n_free - r.n_available
    pct = n_occ / total * 100 if total else 0.0
    if n_free:
        sign_text = (f'<div><div class="pg-free">{n_free}</div>'
                     f'<div class="pg-label">free of {total} spaces</div></div>')
    else:
        sign_text = f'<div><div class="pg-full">Full</div><div class="pg-label">all {total} spaces taken</div></div>'

    tiles = "".join(
        f'<div class="bay {"taken" if occ else "free"}" '
        f'title="Space {sid}: {"occupied" if occ else "free"}">{sid}</div>'
        for sid, occ in zip(r.space_ids, r.occupied)
    )
    more = (f'<div class="bays-more"><span class="bay taken num">+{extra}</span>'
            f'more occupied, found outside the mapped spaces</div>') if extra else ""
    if guessed:
        more += (f'<div class="bays-more"><span class="bay free num">+{guessed}</span>'
                 f'more free, guessed from gaps between cars</div>')
    st.markdown(f"""
<div class="pg-sign" role="img" aria-label="{n_free} of {total} spaces free">
  <div class="pg-p">P</div>{sign_text}
</div>
<div class="occ">
  <div class="occ-row"><span><b class="num">{pct:.0f}%</b> full</span>
       <span class="num">{n_occ} occupied</span></div>
  <div class="occ-bar"><div class="occ-fill" style="width:{pct:.1f}%"></div></div>
</div>
<div class="bays-title">Spaces</div>
<div class="bays">{tiles}</div>
{more}
<div class="legend"><span class="lf">Free</span><span class="lt">Occupied</span></div>
<div class="timing num">Classified {r.total} spaces in {r.inference_ms:.0f} ms</div>
{cars_line(cars, r)}
""", unsafe_allow_html=True)


@dataclass
class Moment:
    """One analysed moment of a video."""
    t: float                       # seconds into the video
    result: FrameResult | None     # None for a car park the app has no map for
    cars: CarDetections | None     # None when the car detector is missing
    shown: np.ndarray              # the image to display, with spaces and car boxes drawn


def time_chart(df: pd.DataFrame, field: str, colour: str, ymax: int) -> alt.Chart:
    """A fixed (non-zoomable) area chart, so scrolling the page never zooms it by accident."""
    return (
        alt.Chart(df)
        .mark_area(line={"color": colour, "strokeWidth": 2}, color=colour, opacity=0.12)
        .encode(
            x=alt.X("Time (s):Q", title="Time in video (s)"),
            y=alt.Y(f"{field}:Q", scale=alt.Scale(domain=[0, ymax]), title=field),
            tooltip=["Time (s)", field],
        )
        .properties(height=240)
        .configure_axis(labelColor=MUTED, titleColor=MUTED, gridColor="#E6EAEE", domainColor=LINE)
        .configure_view(strokeWidth=0)
    )


def empty_state(title: str, text: str) -> None:
    st.markdown(f'<div class="empty"><b>{html.escape(title)}</b>{html.escape(text)}</div>',
                unsafe_allow_html=True)


# ---------------------------------------------------------------- sidebar (closed by default)
# Every setting defaults to automatic, so the app works without opening the sidebar.

AUTO = "Automatic (recommended)"
st.sidebar.header("Setup")

st.sidebar.subheader("Camera layout")
layout_files = sorted(p.name for p in CONFIG_DIR.glob("*.json"))
layout_choice = st.sidebar.selectbox(
    "Where the spaces are in the picture", [AUTO] + layout_files,
    format_func=lambda f: f if f == AUTO else LAYOUT_NAMES.get(f, f),
    help="Automatic recognises which camera position the photo comes from. "
         "Pick a layout yourself only to override it.",
)
spaces_upload = st.sidebar.file_uploader("Or upload a layout file", type=["json"])
manual_layout = None  # (spaces, ref_size, label) when the user overrides the automatic choice
try:
    if spaces_upload is not None:
        manual_layout = (*parse_spaces(json.load(spaces_upload)), spaces_upload.name)
    elif layout_choice != AUTO:
        manual_layout = (*get_layout(layout_choice), LAYOUT_NAMES.get(layout_choice, layout_choice))
except (ValueError, KeyError, json.JSONDecodeError) as e:
    st.sidebar.error(f"This layout file can't be read: {e}. Choose another file.")
    st.stop()

st.sidebar.subheader("Model")
weight_files = sorted(p.name for p in MODELS_DIR.glob("*.pt"))
options = weight_files + [HEURISTIC]
choice = st.sidebar.selectbox(
    "Classifier", options,
    index=options.index(DEFAULT_MODEL) if DEFAULT_MODEL in options else 0,
    format_func=lambda f: MODEL_NAMES.get(f, f),
)
try:
    classifier = get_classifier(str(MODELS_DIR / choice) if choice in weight_files else None)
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

try:
    layout_refs = get_layout_refs()
except FileNotFoundError:
    layout_refs = None
    if manual_layout is None:
        st.error("The camera references are missing. Run: python -m scripts.make_layout_refs, "
                 "or choose a layout in the sidebar.")
        st.stop()


def analyse(frame: np.ndarray, find_cars: bool = True
            ) -> tuple[FrameResult | None, str, CarDetections | None, np.ndarray]:
    """Classify the mapped spaces and find every car in the frame.

    Returns (result, layout label, cars, image to show). result is None for a camera the app
    doesn't know; cars is None when the car detector is off or missing. Cars inside a
    mapped space are already drawn as spaces, so only the other cars get a red box.
    """
    detector = get_car_detector() if find_cars else None
    cars = detector.detect(frame) if detector else None

    if manual_layout is not None:
        spaces, ref_size, label = manual_layout
    else:
        match = match_layout(frame, layout_refs)
        if match.layout is None:
            if not cars:
                return None, "", cars, frame
            cars.free_guesses = guess_free_spaces(cars.boxes)
            return None, "", cars, draw_guesses(draw_cars(frame, cars.boxes), cars.free_guesses)
        spaces, ref_size = get_layout(match.layout)
        label = LAYOUT_NAMES.get(match.layout, match.layout)

    result = process_frame(frame, spaces, ref_size, classifier)
    shown = result.annotated
    if cars:
        h, w = frame.shape[:2]
        scaled = scale_spaces(spaces, ref_size, (w, h))
        outside = outside_spaces(cars, scaled)
        cars.n_outside = int(outside.sum())
        # Guess free spaces from gaps between ALL cars (mapped rows help measure the spacing),
        # then keep only guesses outside the map: inside it the model already decided.
        guesses = guess_free_spaces(cars.boxes)
        cars.free_guesses = guesses[outside_spaces(CarDetections(guesses, 0.0), scaled)]
        shown = draw_guesses(draw_cars(shown, cars.boxes[outside]), cars.free_guesses)
    return result, label, cars, shown


def cars_line(cars: CarDetections | None, r: FrameResult | None = None) -> str:
    if cars is None:
        return ""
    extra = f", {cars.n_outside} of them outside the mapped spaces" if cars.n_outside is not None else ""
    return (f'<div class="cars-line"><b class="num">{cars.count}</b> cars in the whole picture{extra}. '
            f'<span class="num">Found in {cars.inference_ms:.0f} ms.</span></div>')


def show_cars_only(cars: CarDetections) -> None:
    """Right-hand panel for a photo of a car park the app has no map for."""
    n_free, n_occ, total = counts(None, cars)
    pct = n_occ / total * 100 if total else 0.0
    st.markdown(f"""
<div class="pg-sign" role="img" aria-label="about {n_free} free spaces, {n_occ} cars">
  <div class="pg-p">P</div>
  <div><div class="pg-free">~{n_free}</div><div class="pg-label">free spaces (guessed)</div></div>
</div>
<div class="occ">
  <div class="occ-row"><span><b class="num">{pct:.0f}%</b> full</span>
       <span class="num">{n_occ} cars found</span></div>
  <div class="occ-bar"><div class="occ-fill" style="width:{pct:.1f}%"></div></div>
</div>
<div class="note">The app has no map of this car park. Red boxes are the cars it found.
Green boxes are guesses: car-sized gaps between parked cars in a row. Free spaces at the end
of a row or in an empty row can't be guessed, so the real number of free spaces may be higher.</div>
<div class="timing num">Found in {cars.inference_ms:.0f} ms</div>
""", unsafe_allow_html=True)


def unknown_camera() -> None:
    empty_state("This photo isn't from a camera the app knows",
                "For now the app only knows the three PKLot car park cameras (UFPR04, UFPR05 and PUCPR). "
                "Photos of other car parks will work once the space detector is trained.")


# ---------------------------------------------------------------- header

st.markdown(f"""
<div class="app-head"><div class="p-mark">P</div><h1>Parking occupancy</h1></div>
<p class="app-sub">Red spaces are occupied, green spaces are free.
Model <b>{html.escape(model_label)}</b>. {'The camera position is detected automatically.' if manual_layout is None else 'Layout <b>' + html.escape(manual_layout[2]) + '</b>.'}</p>
""", unsafe_allow_html=True)

tab_img, tab_vid = st.tabs(["Photo", "Video"])

# ---------------------------------------------------------------- photo
with tab_img:
    demo_photos = sorted(p.name for p in DEMO_PHOTO_DIR.glob("*.jpg")) if DEMO_PHOTO_DIR.exists() else []
    src_col, up_col = st.columns(2, gap="large")
    demo_photo = src_col.selectbox("Parking lot photos", ["None"] + demo_photos, format_func=demo_photo_name)
    img_file = up_col.file_uploader("Or upload a photo of the car park", type=IMAGE_TYPES, key="img")

    frame = None
    if img_file is not None:
        frame = cv2.imdecode(np.frombuffer(img_file.read(), dtype=np.uint8), cv2.IMREAD_COLOR)
        if frame is None:
            st.error("This file isn't a readable image. Upload a JPG, PNG or BMP file.")
    elif demo_photo != "None":
        frame = cv2.imread(str(DEMO_PHOTO_DIR / demo_photo))

    if frame is None and img_file is None:
        empty_state("No photo yet", "Pick a parking lot photo or upload a JPG or PNG to see which spaces are free.")
    elif frame is not None:
        with st.spinner("Looking for cars…"):
            result, layout_label, cars, shown = analyse(frame)
        if result is None and cars is None:
            unknown_camera()
            st.image(bgr_to_rgb(frame), width="stretch")
        else:
            left, right = st.columns([2.3, 1], gap="large")
            with left:
                st.image(bgr_to_rgb(shown), width="stretch")
                st.caption(f"Camera position: {layout_label}" if result else
                           "Unknown car park: red boxes are cars, green boxes are guessed free spaces")
                with st.expander("Compare with the original photo"):
                    st.image(bgr_to_rgb(frame), width="stretch")
            with right:
                if result:
                    show_summary(result, cars)
                else:
                    show_cars_only(cars)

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
        run_key = (video_name, choice, layout_choice, spaces_upload and spaces_upload.name, sample_every,
                   get_car_detector() is not None)
        if st.session_state.get("video_key") != run_key:
            st.session_state.pop("video_results", None)

        if st.button("Analyse video", type="primary"):
            moments: list[Moment] = []
            unreadable = 0  # unknown camera and no car detector: nothing to show
            expected = max(int(duration / sample_every), 1)
            progress = st.progress(0.0, text="Analysing…")
            for _, t, frame in iter_frames(video_path, sample_every, MAX_VIDEO_FRAMES):
                result, _, cars, shown = analyse(frame)
                if result is None and cars is None:
                    unreadable += 1
                else:
                    if result is not None:
                        result.annotated = shown  # keep one image per moment, not two
                    moments.append(Moment(t, result, cars, shown))
                progress.progress(min((len(moments) + unreadable) / expected, 1.0),
                                  text=f"Analysed {len(moments) + unreadable} of about {expected} moments")
            progress.empty()
            if moments:
                st.session_state["video_results"] = moments
                st.session_state["video_key"] = run_key
                if unreadable:
                    st.info(f"{unreadable} moments were skipped because the camera view wasn't recognised.")
            elif unreadable:
                unknown_camera()
            else:
                st.error("No frames could be read from this video. Try another file.")
        if tmp_path:
            Path(tmp_path).unlink(missing_ok=True)

        moments = st.session_state.get("video_results")
        if moments:
            idx = (st.select_slider("Moment in the video", options=list(range(len(moments))),
                                    value=len(moments) - 1,
                                    format_func=lambda i: f"{moments[i].t:.0f} s")
                   if len(moments) > 1 else 0)
            m = moments[idx]
            left, right = st.columns([2.3, 1], gap="large")
            left.image(bgr_to_rgb(m.shown), width="stretch")
            if m.result is None:
                left.caption("Unknown car park: red boxes are cars, green boxes are guessed free spaces")
            with right:
                if m.result is not None:
                    show_summary(m.result, m.cars)
                else:
                    show_cars_only(m.cars)

            st.subheader("Free spaces over time")
            totals = [counts(x.result, x.cars) for x in moments]
            st.altair_chart(time_chart(
                pd.DataFrame({"Time (s)": [x.t for x in moments], "Free spaces": [f for f, _, _ in totals]}),
                "Free spaces", GREEN, max(t for _, _, t in totals) or 1), width="stretch")
            counted = [x for x in moments if x.cars is not None]
            if counted:
                st.subheader("Cars in the whole picture over time")
                st.altair_chart(time_chart(
                    pd.DataFrame({"Time (s)": [x.t for x in counted],
                                  "Cars": [x.cars.count for x in counted]}),
                    "Cars", RED, max(x.cars.count for x in counted) or 1), width="stretch")
            avg_ms = np.mean([(x.result.inference_ms if x.result else 0) + (x.cars.inference_ms if x.cars else 0)
                              for x in moments])
            st.caption(f"{len(moments)} moments analysed, {avg_ms:.0f} ms per moment on average")
        elif video_path:
            st.caption("Press Analyse video to check every space and find every car through the recording.")
