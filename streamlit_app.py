import hashlib
from html import escape
import os
from pathlib import Path

import cv2
import numpy as np
import streamlit as st

from app import (
    MAX_IMAGE_DIMENSION,
    MAX_UPLOAD_BYTES,
    MODEL_PATH,
    _create_face_cascade,
    _load_compatible_model,
    _recognize_frame,
)


st.set_page_config(
    page_title="Face / Found — A face recognition demo",
    page_icon="✳",
    layout="wide",
    initial_sidebar_state="collapsed",
)

appearance_mode = st.session_state.get("appearance_mode", "System")
dark_theme = """
:root {
  color-scheme:dark;
  --ink:#f7f5ed;
  --blue:#4b8fff;
  --blue-deep:#2870e8;
  --paper:#0d1533;
  --surface:#151f40;
  --muted:#b8c4de;
  --subtle:#c5cee2;
  --hero-copy:#30384f;
  --deep:#0d1533;
  --deep-grid:#111a38;
  --disabled-bg:#253252;
  --disabled-border:#41577e;
  --disabled-text:#d5def5;
  --surface-shadow:rgba(0,0,0,.28);
}
"""
theme_css = (
    dark_theme
    if appearance_mode == "Dark"
    else f"@media (prefers-color-scheme: dark) {{{dark_theme}}}"
    if appearance_mode == "System"
    else ""
)

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Mono:wght@400;500&family=DM+Sans:wght@400;500;600;700&family=Playfair+Display:wght@500;600&display=swap');
    :root {
      --ink:#0d1533;
      --blue:#0864e8;
      --blue-deep:#064eb6;
      --yellow:#f5ff00;
      --paper:#f7f5ed;
      --surface:#fffdf6;
      --muted:#656b7d;
      --subtle:#454b5e;
      --hero-copy:#3b4050;
      --deep:#0d1533;
      --deep-grid:#111a38;
      --disabled-bg:#e4ebf8;
      --disabled-border:#b9c9e8;
      --disabled-text:#52617d;
      --surface-shadow:rgba(8,100,232,.12);
      color-scheme:light;
    }
    *, *::before, *::after { box-sizing:border-box; }
    html { scroll-behavior:smooth; }
    body, [data-testid="stAppViewContainer"] {
      background:var(--paper);
      color:var(--ink);
      font-family:'DM Sans',sans-serif;
    }
    [data-testid="stHeader"], [data-testid="stToolbar"], footer { visibility:hidden; height:0; }
    .block-container { max-width:1160px; padding:1.2rem 1.5rem 3rem; }
    [data-testid="stAppViewContainer"] p,
    [data-testid="stAppViewContainer"] label,
    [data-testid="stAppViewContainer"] input,
    [data-testid="stAppViewContainer"] button { color:var(--ink); font-family:'DM Sans',sans-serif; }
    [data-testid="stWidgetLabel"] p { color:var(--ink)!important; }
    [data-testid="stAppViewContainer"] h1,
    [data-testid="stAppViewContainer"] h2,
    [data-testid="stAppViewContainer"] h3 { color:var(--ink); }
    .brandbar {
      display:flex;
      align-items:center;
      justify-content:space-between;
      gap:1rem;
      padding:.25rem 0 1rem;
      border-bottom:2px solid var(--blue);
      font:600 14px 'DM Sans',sans-serif;
    }
    .brand-name { display:flex; align-items:center; gap:9px; }
    .brand-mark { width:20px; height:20px; display:inline-block; background:var(--blue); transform:rotate(45deg); box-shadow:8px 0 0 -3px var(--yellow),0 8px 0 -3px var(--yellow); }
    .brand-slash { color:var(--blue); }
    .brand-links { display:flex; gap:1.6rem; color:var(--subtle); font:11px 'DM Sans',sans-serif; }
    .brand-links a { color:inherit; text-decoration:none; }
    .brand-links a:hover { color:var(--blue); text-decoration:underline; text-underline-offset:4px; }
    .appearance-label { margin:0 0 .35rem; color:var(--blue); text-align:right; font:9px 'DM Mono',monospace; letter-spacing:1px; }
    [data-testid="stButtonGroup"] { display:flex!important; justify-content:flex-end!important; }
    [data-testid^="stBaseButton-segmented_control"] { border-radius:2px!important; color:var(--ink)!important; background:var(--surface)!important; font:600 10px 'DM Sans',sans-serif!important; }
    [data-testid^="stBaseButton-segmented_control"] p { color:inherit!important; font:inherit!important; }
    [data-testid="stBaseButton-segmented_controlActive"] { color:var(--yellow)!important; background:var(--blue)!important; }
    .hero { display:grid; grid-template-columns:1.05fr .95fr; align-items:center; gap:2.4rem; margin:0 -1.5rem 0; padding:3.3rem 10%; background:var(--yellow); }
    .eyebrow { margin:0 0 1rem; font:10px 'DM Mono',monospace; letter-spacing:1px; }
    .hero .eyebrow { color:var(--deep); }
    .hero h1 { margin:0; color:var(--deep); font:600 clamp(45px,6vw,74px)/.98 'DM Sans',sans-serif; letter-spacing:-4px; }
    .hero h1 em { color:var(--blue); font:500 italic 1em/1 'Playfair Display',Georgia,serif; }
    .hero-copy { max-width:390px; margin:1.2rem 0; color:var(--hero-copy); font:14px/1.7 'DM Sans',sans-serif; }
    .hero-art { min-height:310px; display:grid; place-items:center; position:relative; overflow:hidden; background:var(--blue); box-shadow:8px 8px 0 var(--deep); }
    .hero-art:before,.hero-art:after { content:''; position:absolute; width:250px; height:250px; border:1px solid rgba(245,255,0,.4); border-radius:50%; }
    .hero-art:after { width:320px; height:320px; border-color:rgba(255,255,255,.18); }
    .hero-art svg { z-index:1; width:min(73%,240px); margin-top:1.8rem; }
    .art-label { position:absolute; top:14px; left:16px; z-index:2; color:#fff; font:8px 'DM Mono',monospace; letter-spacing:.8px; }
    .hero-strip { margin:0 -1.5rem 3rem; padding:.85rem 10%; color:var(--yellow); background:var(--blue); font:9px 'DM Mono',monospace; letter-spacing:1.4px; }
    .section-label { color:var(--blue); font:10px 'DM Mono',monospace; letter-spacing:1px; }
    .section-title { margin:.4rem 0 1.3rem; color:var(--ink); font:500 clamp(26px,3vw,36px)/1.1 'DM Sans',sans-serif; letter-spacing:-1.3px; }
    [data-testid="stColumn"] > [data-testid="stVerticalBlockBorderWrapper"]:has([data-testid="stFileUploader"]),
    [data-testid="stColumn"] > [data-testid="stVerticalBlockBorderWrapper"]:has(.readout) {
      border:1px solid var(--blue)!important;
      border-radius:3px!important;
      background:var(--surface)!important;
      box-shadow:5px 5px 0 var(--surface-shadow);
    }
    .panel-title { padding-bottom:.7rem; color:var(--blue); font:9px 'DM Mono',monospace; letter-spacing:1px; }
    .preview-empty { min-height:245px; display:grid; place-content:center; text-align:center; color:#c2c8d8; background-color:var(--deep-grid); background-image:linear-gradient(rgba(255,255,255,.035) 1px,transparent 1px),linear-gradient(90deg,rgba(255,255,255,.035) 1px,transparent 1px); background-size:28px 28px; border:1px solid var(--blue); }
    .preview-empty strong { color:white; font:20px 'Playfair Display',Georgia,serif; }
    .preview-empty span { margin-top:.5rem; font:10px 'DM Sans',sans-serif; }
    [data-testid="stFileUploader"] { padding:.25rem; border:0; background:transparent; }
    [data-testid="stFileUploaderDropzone"] { border:1px dashed var(--yellow)!important; border-radius:3px!important; background:var(--deep)!important; }
    [data-testid="stFileUploaderDropzone"] * { color:#fff!important; }
    [data-testid="stFileUploaderDropzone"] button { border:1px solid var(--yellow)!important; color:var(--deep)!important; background:var(--yellow)!important; font-weight:700!important; }
    [data-testid="stFileUploaderDropzone"] button:hover { border-color:#fff!important; background:#fff!important; }
    [data-testid="stFileUploader"] ul { color:var(--ink); }
    [data-testid="stCameraInput"] { border:1px solid var(--blue); background:var(--deep); }
    [data-testid="stCameraInput"] button { border:1px solid var(--yellow)!important; color:var(--deep)!important; background:var(--yellow)!important; }
    [data-testid="stRadio"] label p { color:var(--ink)!important; font:600 12px 'DM Sans',sans-serif!important; }
    [data-testid="stRadio"] input { accent-color:var(--blue); }
    input[type="radio"], input[type="checkbox"] { accent-color:var(--blue); }
    .stButton > button {
      min-height:44px;
      border:1px solid var(--blue)!important;
      border-radius:3px!important;
      color:var(--yellow)!important;
      background:var(--blue)!important;
      box-shadow:4px 4px 0 rgba(13,21,51,.14);
      font:700 12px 'DM Sans',sans-serif!important;
      transition:transform .15s ease,background .15s ease,box-shadow .15s ease;
    }
    .stButton > button:hover { border-color:var(--blue)!important; color:var(--yellow)!important; background:var(--blue-deep)!important; transform:translateY(-1px); box-shadow:4px 5px 0 rgba(13,21,51,.18); }
    .stButton > button:disabled { border-color:var(--disabled-border)!important; color:var(--disabled-text)!important; background:var(--disabled-bg)!important; box-shadow:none; }
    button:focus-visible, input:focus-visible { outline:3px solid var(--yellow)!important; outline-offset:2px; }
    [data-testid="stAlert"] { border-left:4px solid var(--blue)!important; border-radius:2px!important; }
    [data-testid="stImage"] img { border:1px solid var(--blue); }
    .readout { min-height:260px; padding:1rem; border:1px solid var(--blue); background:var(--blue); box-shadow:inset 0 0 0 4px rgba(245,255,0,.12); }
    .readout h3 { margin:.7rem 0; color:var(--yellow); font:20px 'Playfair Display',Georgia,serif; }
    .readout p { color:#fff; font:12px/1.7 'DM Sans',sans-serif; }
    .readout-item { padding:.75rem 0; border-bottom:1px solid rgba(245,255,0,.45); color:#fff; font:14px 'Playfair Display',Georgia,serif; }
    .readout-score { float:right; color:var(--yellow); font:600 11px 'DM Mono',monospace; }
    .readout .section-label { color:var(--yellow); }
    .meter { height:5px; margin:.6rem 0; background:rgba(255,255,255,.28); }
    .meter-fill { height:100%; background:var(--yellow); }
    .small-note { margin-top:1rem; padding:.8rem; border:1px solid var(--blue); color:var(--deep); background:var(--yellow); font:11px/1.6 'DM Sans',sans-serif; }
    .small-note strong { color:var(--blue); }
    .steps { display:grid; grid-template-columns:repeat(3,1fr); gap:.8rem; margin:1.5rem 0 3rem; }
    .step { min-height:145px; padding:1rem; border:1px solid var(--blue); border-top:4px solid var(--yellow); background:var(--deep); box-shadow:4px 4px 0 rgba(8,100,232,.2); }
    .step-num { color:var(--yellow); font:10px 'DM Mono',monospace; }
    .step h3 { margin:.8rem 0 .4rem; color:#fff; font:18px 'Playfair Display',Georgia,serif; }
    .step p { margin:0; color:#d5def5; font:11px/1.65 'DM Sans',sans-serif; }
    .privacy { margin:0 -1.5rem; padding:1.8rem 10%; display:flex; gap:1.5rem; align-items:center; color:white; background:var(--deep); border-top:5px solid var(--yellow); }
    .privacy .section-label { color:var(--yellow); }
    .privacy h3 { margin:.1rem 0; color:var(--yellow); font:23px 'Playfair Display',Georgia,serif; }
    .privacy p { max-width:460px; margin:0; color:#c3c8d6; font:10px/1.7 'DM Sans',sans-serif; }
    .site-foot { margin:0 -1.5rem; padding:1rem 10%; display:flex; justify-content:space-between; gap:1rem; border-top:1px solid rgba(245,255,0,.35); color:#d5def5; background:var(--deep); font:9px 'DM Mono',monospace; letter-spacing:.6px; }
    @media(max-width:700px) {
      body, [data-testid="stApp"], [data-testid="stAppViewContainer"], [data-testid="stMain"] { width:100vw!important; max-width:100vw!important; overflow-x:hidden; }
      .block-container { width:calc(100vw - 24px)!important; max-width:calc(100vw - 24px)!important; min-width:0!important; padding:1rem .75rem 2rem!important; }
      [data-testid="stHorizontalBlock"] { width:100%!important; flex-direction:column!important; align-items:stretch!important; gap:1rem!important; }
      [data-testid="stColumn"] { width:100%!important; min-width:0!important; flex:1 1 100%!important; }
      [data-testid="stColumn"] > div { width:100%!important; min-width:0!important; }
      .brandbar { align-items:flex-start; flex-direction:column; }
      .brand-links { flex-wrap:wrap; gap:.9rem; font-size:9px; }
      .hero { width:auto; grid-template-columns:minmax(0,1fr); gap:1.4rem; margin:0 -.75rem; padding:2.5rem 1rem; }
      .hero h1 { font-size:clamp(40px,11vw,58px); letter-spacing:-2.5px; }
      .hero-art { min-height:250px; box-shadow:5px 5px 0 var(--deep); }
      .hero-strip { margin:0 -.75rem 2rem; padding:.7rem 1rem; }
      .steps { grid-template-columns:1fr; }
      .step { min-height:120px; }
      .privacy { margin:0 -.75rem; padding:1.5rem 1rem; display:block; }
      .privacy p { margin-top:.8rem; }
      .site-foot { margin:0 -.75rem; padding:1rem; flex-direction:column; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(f"<style>{theme_css}</style>", unsafe_allow_html=True)

header_brand, header_appearance = st.columns([2.4, 1], gap="medium", vertical_alignment="center")
with header_brand:
    st.markdown(
        '<div class="brandbar"><div class="brand-name"><span class="brand-mark"></span>'
        '<span>face<span class="brand-slash">/</span>found</span></div>'
        '<nav class="brand-links"><a href="#studio">THE STUDIO</a>'
        '<a href="#method">HOW IT WORKS</a><a href="#privacy">PRIVACY</a></nav></div>',
        unsafe_allow_html=True,
    )
with header_appearance:
    st.markdown('<div class="appearance-label">APPEARANCE</div>', unsafe_allow_html=True)
    st.segmented_control(
        "Appearance",
        options=("System", "Light", "Dark"),
        default=appearance_mode,
        key="appearance_mode",
        label_visibility="collapsed",
    )

st.markdown(
    """
    <section class="hero">
      <div>
        <p class="eyebrow">✳ &nbsp; A SMALL COMPUTER VISION EXPERIMENT</p>
        <h1>A face is more<br>than <em>a data point.</em></h1>
        <p class="hero-copy">A thoughtful little demo in face detection and recognition. Drop in a photo or use your camera to see the model at work.</p>
        <p class="eyebrow">IMAGES PROCESSED FOR THIS DEMO · NOT SAVED</p>
      </div>
      <div class="hero-art">
        <span class="art-label">FIG. 01 &nbsp; / &nbsp; THE HUMAN SIGNAL</span>
        <svg viewBox="0 0 220 270" fill="none" xmlns="http://www.w3.org/2000/svg">
          <path d="M37 260c5-41 27-62 73-62s68 21 73 62" fill="#F5FF00"/>
          <path d="M63 150c0-45 16-70 47-70s47 25 47 70v40c0 25-18 43-47 43s-47-18-47-43v-40Z" fill="#F7F1DE"/>
          <path d="M50 133c-1-51 20-84 61-84s63 33 60 84" stroke="#0D1533" stroke-width="8" stroke-linecap="round"/>
          <path d="M78 151h1m61 0h1" stroke="#0D1533" stroke-width="8" stroke-linecap="round"/>
          <path d="M87 176c15 13 38 13 53-2" stroke="#0D1533" stroke-width="4" stroke-linecap="round"/>
          <path d="M103 201c7 5 15 5 22 0" stroke="#0864E8" stroke-width="4" stroke-linecap="round"/>
        </svg>
      </div>
    </section>
    <div class="hero-strip">DETECTION &nbsp; × &nbsp; RECOGNITION &nbsp; × &nbsp; RESPONSIBILITY</div>
    """,
    unsafe_allow_html=True,
)

st.markdown('<div id="studio" class="section-label">01 / THE STUDIO</div><div class="section-title">Let’s see what’s in the frame.</div>', unsafe_allow_html=True)


@st.cache_resource(show_spinner="Warming up the recognition model...")
def load_runtime():
    loaded_model = _load_compatible_model(MODEL_PATH)
    labels = os.environ.get("FACE_LABELS", "Asu,Ronit")
    names = [name.strip() for name in labels.split(",") if name.strip()]
    if len(names) != int(loaded_model.output_shape[-1]):
        raise ValueError(
            "FACE_LABELS must contain one name per model output, in training order."
        )
    if tuple(loaded_model.input_shape[1:]) != (100, 100, 1):
        raise ValueError(f"Unexpected model input shape: {loaded_model.input_shape}")
    return loaded_model, _create_face_cascade(), names


try:
    model, detector, class_names = load_runtime()
except Exception as error:
    st.error(f"The recognition model could not start: {error}")
    st.stop()

left, right = st.columns([1.45, 0.8], gap="medium", vertical_alignment="top")
with left, st.container(border=True):
    st.markdown('<div class="panel-title">✳ &nbsp; LIVE VIEWFINDER</div>', unsafe_allow_html=True)
    input_mode = st.radio(
        "Choose an input",
        ("Upload a photo", "Use camera"),
        horizontal=True,
        label_visibility="collapsed",
    )
    image_file = (
        st.camera_input("Take a picture")
        if input_mode == "Use camera"
        else st.file_uploader(
            "Drop a JPG, PNG or WebP here, or browse",
            type=("jpg", "jpeg", "png", "webp"),
            help="Maximum image size: 5 MB",
        )
    )

    image_bytes = image_file.getvalue() if image_file else b""
    if image_bytes:
        if len(image_bytes) > MAX_UPLOAD_BYTES:
            st.error("Image must be 5 MB or smaller.")
            image_bytes = b""
        else:
            decoded = cv2.imdecode(np.frombuffer(image_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
            if decoded is None:
                st.error("This image could not be decoded.")
                image_bytes = b""
            elif max(decoded.shape[:2]) > MAX_IMAGE_DIMENSION:
                st.error("Image dimensions must not exceed 4096 px.")
                image_bytes = b""

    image_key = hashlib.sha256(image_bytes).hexdigest() if image_bytes else ""
    if st.session_state.get("image_key") != image_key:
        st.session_state.pop("scan_result", None)
        st.session_state["image_key"] = image_key

    if st.button("Find faces  →", type="primary", disabled=not image_bytes, use_container_width=True):
        try:
            frame = cv2.imdecode(np.frombuffer(image_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
            st.session_state["scan_result"] = _recognize_frame(
                frame, detector, model, class_names
            )
        except Exception as error:
            st.error(f"The scan could not be completed: {error}")

    result = st.session_state.get("scan_result")
    if result and image_bytes:
        annotated = cv2.imdecode(np.frombuffer(image_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
        for face in result["faces"]:
            box = face["box"]
            x, y = box["x"], box["y"]
            w, h = box["width"], box["height"]
            label = f'{face["name"]} - {round(face["match_score"] * 100)}%'
            cv2.rectangle(annotated, (x, y), (x + w, y + h), (0, 255, 245), 3)
            cv2.putText(
                annotated,
                label,
                (x, max(24, y - 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 245),
                2,
                cv2.LINE_AA,
            )
        st.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), use_container_width=True)
    elif image_bytes:
        st.image(image_bytes, use_container_width=True)
    else:
        st.markdown(
            '<div class="preview-empty"><strong>Your canvas is ready.</strong><span>Choose an image or switch on your camera.</span></div>',
            unsafe_allow_html=True,
        )

with right, st.container(border=True):
    st.markdown('<div class="panel-title section-label">02 / READOUT</div>', unsafe_allow_html=True)
    if not result:
        st.markdown(
            '<div class="readout"><h3>Nothing in the frame just yet.</h3><p>As soon as you scan an image, the model’s readout will appear here.</p></div>',
            unsafe_allow_html=True,
        )
    elif not result["faces"]:
        st.markdown(
            '<div class="readout"><h3>No faces found.</h3><p>Try a brighter, front-facing photo with faces clearly in view.</p></div>',
            unsafe_allow_html=True,
        )
    else:
        entries = []
        for index, face in enumerate(result["faces"], start=1):
            score = max(0, min(100, round(face["match_score"] * 100)))
            name = escape(face["name"])
            entries.append(
                f'<div class="readout-item">Face {index} · {name}'
                f'<span class="readout-score">{score}%</span>'
                f'<div class="meter"><div class="meter-fill" style="width:{score}%"></div></div>'
                f'<span class="section-label">MODEL MATCH SCORE · {face["box"]["width"]} × {face["box"]["height"]} PX</span></div>'
            )
        st.markdown(
            '<div class="readout">' + "".join(entries) + "</div>",
            unsafe_allow_html=True,
        )
    st.markdown(
        '<div class="small-note"><strong>A note on match scores.</strong><br>They’re the model’s best guess—not proof of identity. This is a learning demo, not a security tool.</div>',
        unsafe_allow_html=True,
    )

st.markdown('<div id="method" class="section-label" style="margin-top:3rem">A LITTLE ABOUT THE PROCESS</div><div class="section-title">From pixels to possibility.</div>', unsafe_allow_html=True)
step_columns = st.columns(3)
steps = (
    ("01", "Find a face", "OpenCV looks for face-shaped regions in your selected frame."),
    ("02", "Read the pattern", "A small CNN compares each crop with the classes it learned."),
    ("03", "Show the result", "See the model’s top match and score. Nothing is stored as a gallery."),
)
for column, (number, title, description) in zip(step_columns, steps):
    with column:
        st.markdown(
            f'<div class="step"><span class="step-num">{number}</span><h3>{title}</h3><p>{description}</p></div>',
            unsafe_allow_html=True,
        )

st.markdown(
    '<div id="privacy" class="privacy"><div><div class="section-label">BUILT WITH CARE</div><h3>Your face stays yours.</h3></div><p>Images are sent to the app server for inference, held for this session, and never written to disk by the app. Use images only with permission.</p></div>'
    '<div class="site-foot"><span>face/found · A TINY EXPERIMENT IN SEEING DIFFERENTLY</span><span>MADE FOR LEARNING · NOT FOR SURVEILLANCE</span></div>',
    unsafe_allow_html=True,
)
