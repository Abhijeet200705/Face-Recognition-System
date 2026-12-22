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

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Mono:wght@400;500&family=DM+Sans:wght@400;500;600;700&family=Playfair+Display:wght@500;600&display=swap');
    :root { --ink:#0d1533; --blue:#0864e8; --yellow:#f5ff00; --paper:#f7f5ed; --muted:#656b7d; }
    [data-testid="stAppViewContainer"] { background:var(--paper); color:var(--ink); }
    [data-testid="stHeader"], [data-testid="stToolbar"], footer { visibility:hidden; height:0; }
    .block-container { max-width:1120px; padding:1.2rem 1.5rem 3rem; }
    .brandbar { display:flex; align-items:center; justify-content:space-between; padding:.25rem 0 1rem; border-bottom:1px solid rgba(13,21,51,.16); font:600 14px 'DM Sans',sans-serif; }
    .brand-name { display:flex; align-items:center; gap:9px; }
    .brand-mark { width:20px; height:20px; display:inline-block; background:var(--blue); transform:rotate(45deg); box-shadow:8px 0 0 -3px var(--yellow),0 8px 0 -3px var(--yellow); }
    .brand-slash { color:var(--blue); }
    .brand-links { display:flex; gap:1.6rem; color:#454b5e; font:11px 'DM Sans',sans-serif; }
    .brand-links a { color:inherit; text-decoration:none; }
    .brand-links a:hover { color:var(--blue); }
    .hero { display:grid; grid-template-columns:1.05fr .95fr; align-items:center; gap:2.4rem; margin:0 -1.5rem 0; padding:3.3rem 10%; background:var(--yellow); }
    .eyebrow { margin:0 0 1rem; font:10px 'DM Mono',monospace; letter-spacing:1px; }
    .hero h1 { margin:0; color:var(--ink); font:600 clamp(45px,6vw,74px)/.98 'DM Sans',sans-serif; letter-spacing:-4px; }
    .hero h1 em { color:var(--blue); font:500 italic 1em/1 'Playfair Display',Georgia,serif; }
    .hero-copy { max-width:390px; margin:1.2rem 0; color:#3b4050; font:14px/1.7 'DM Sans',sans-serif; }
    .hero-art { min-height:310px; display:grid; place-items:center; position:relative; overflow:hidden; background:var(--blue); }
    .hero-art:before,.hero-art:after { content:''; position:absolute; width:250px; height:250px; border:1px solid rgba(245,255,0,.4); border-radius:50%; }
    .hero-art:after { width:320px; height:320px; border-color:rgba(255,255,255,.18); }
    .hero-art svg { z-index:1; width:min(73%,240px); margin-top:1.8rem; }
    .art-label { position:absolute; top:14px; left:16px; z-index:2; color:#fff; font:8px 'DM Mono',monospace; letter-spacing:.8px; }
    .hero-strip { margin:0 -1.5rem 3rem; padding:.75rem 10%; border-top:1px solid rgba(13,21,51,.18); background:var(--yellow); font:8px 'DM Mono',monospace; letter-spacing:1.2px; }
    .section-label { color:var(--blue); font:10px 'DM Mono',monospace; letter-spacing:1px; }
    .section-title { margin:.4rem 0 1.3rem; color:var(--ink); font:500 clamp(26px,3vw,36px)/1.1 'DM Sans',sans-serif; letter-spacing:-1.3px; }
    .panel { min-height:460px; padding:1rem; border:1px solid rgba(13,21,51,.16); background:#fbfaf6; }
    .panel-title { padding-bottom:.7rem; color:var(--ink); font:9px 'DM Mono',monospace; letter-spacing:.9px; }
    .preview-empty { min-height:245px; display:grid; place-content:center; text-align:center; color:#c2c8d8; background-color:#111a38; background-image:linear-gradient(rgba(255,255,255,.035) 1px,transparent 1px),linear-gradient(90deg,rgba(255,255,255,.035) 1px,transparent 1px); background-size:28px 28px; }
    .preview-empty strong { color:white; font:20px 'Playfair Display',Georgia,serif; }
    .preview-empty span { margin-top:.5rem; font:10px 'DM Sans',sans-serif; }
    [data-testid="stFileUploader"] { padding:.3rem; border:1px dashed rgba(13,21,51,.25); background:#f7f5ed; }
    [data-testid="stCameraInput"] { border:1px solid rgba(13,21,51,.16); }
    .stButton button[kind="primary"] { min-height:42px; border:0; border-radius:3px; color:white; background:var(--blue); font:600 11px 'DM Sans',sans-serif; }
    .stButton button[kind="primary"]:hover { color:white; background:#064eb6; }
    .readout { min-height:260px; padding:1rem; border:1px solid rgba(13,21,51,.16); background:#f1efe6; }
    .readout h3 { margin:.7rem 0; color:var(--ink); font:20px 'Playfair Display',Georgia,serif; }
    .readout p { color:var(--muted); font:11px/1.7 'DM Sans',sans-serif; }
    .readout-item { padding:.65rem 0; border-bottom:1px solid rgba(13,21,51,.14); font:13px 'Playfair Display',Georgia,serif; }
    .readout-score { float:right; color:var(--blue); font:10px 'DM Mono',monospace; }
    .meter { height:3px; margin:.5rem 0; background:#d8d6cd; }
    .meter-fill { height:100%; background:var(--blue); }
    .small-note { margin-top:1rem; padding:.8rem; border:1px solid rgba(13,21,51,.16); color:var(--muted); font:10px/1.6 'DM Sans',sans-serif; }
    .steps { display:grid; grid-template-columns:repeat(3,1fr); gap:.8rem; margin:1.5rem 0 3rem; }
    .step { min-height:145px; padding:1rem; border:1px solid rgba(13,21,51,.16); background:#efece1; }
    .step-num { color:var(--blue); font:9px 'DM Mono',monospace; }
    .step h3 { margin:.8rem 0 .4rem; color:var(--ink); font:17px 'Playfair Display',Georgia,serif; }
    .step p { margin:0; color:var(--muted); font:10px/1.6 'DM Sans',sans-serif; }
    .privacy { margin:0 -1.5rem; padding:1.8rem 10%; display:flex; gap:1.5rem; align-items:center; color:white; background:var(--ink); }
    .privacy h3 { margin:.1rem 0; color:white; font:23px 'Playfair Display',Georgia,serif; }
    .privacy p { max-width:460px; margin:0; color:#c3c8d6; font:10px/1.7 'DM Sans',sans-serif; }
    .site-foot { padding:1rem 0; display:flex; justify-content:space-between; gap:1rem; color:var(--muted); font:8px 'DM Mono',monospace; letter-spacing:.6px; }
    @media(max-width:700px) {
      .block-container { padding:1rem 1rem 2rem; }
      .brand-links { gap:.7rem; font-size:9px; }
      .hero { grid-template-columns:minmax(0,1fr); gap:1.4rem; margin:0 -1rem; padding:2.5rem 1.5rem; }
      .hero h1 { font-size:clamp(42px,11vw,58px); letter-spacing:-3px; }
      .hero-art { min-height:250px; }
      .hero-strip { margin:0 -1rem 2rem; padding:.7rem 1.5rem; }
      .steps { grid-template-columns:1fr; }
      .step { min-height:120px; }
      .privacy { margin:0 -1rem; padding:1.5rem; display:block; }
      .privacy p { margin-top:.8rem; }
      .site-foot { flex-direction:column; }
    }
    </style>
    <div class="brandbar">
      <div class="brand-name"><span class="brand-mark"></span><span>face<span class="brand-slash">/</span>found</span></div>
      <nav class="brand-links"><a href="#studio">THE STUDIO</a><a href="#method">HOW IT WORKS</a><a href="#privacy">PRIVACY</a></nav>
    </div>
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
            cv2.rectangle(annotated, (x, y), (x + w, y + h), (0, 100, 245), 3)
            cv2.putText(
                annotated,
                label,
                (x, max(24, y - 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 100, 245),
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
