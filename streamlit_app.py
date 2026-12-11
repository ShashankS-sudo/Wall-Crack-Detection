"""CRACK VISION - Streamlit Web Application (Traditional DIP + PDF Mathematical Formulas)."""

from __future__ import annotations

import numpy as np
import streamlit as st
from PIL import Image

from app.report_generator import (
    build_regions_dataframe,
    encode_image_png,
    generate_csv_report,
)
from app.results import create_highlighted_overlay, render_metrics_and_formulas
from app.ui import DEMO_SAMPLE_NAMES, generate_demo_image, render_pipeline_sidebar
from image_processing.crack_detector import detect_cracks_detailed
from measurement.calibration import rectify_image_perspective
from measurement.crack_measurement import measure_cracks
from steger_detection.detector import detect_cracks_steger

st.set_page_config(
    page_title="CRACK VISION | DIP Crack Detection & Measurement",
    page_icon="🔍",
    layout="wide",
)

st.title("CRACK VISION — Multi-Surface Crack Detection & Measurement")
st.caption(
    "Pure Traditional Digital Image Processing + Mathematical Geometric Measurement "
    "(Liu 2022, Eqs. 16–22). No AI/ML models are active in this phase."
)

source_mode = st.radio(
    "Image Source",
    ["Upload Image", "Built-in Test Sample"],
    horizontal=True,
)

image_rgb: np.ndarray | None = None
image_name = "sample"

if source_mode == "Upload Image":
    uploaded = st.file_uploader(
        "Upload a concrete, wall, asphalt, or structural surface image",
        type=["png", "jpg", "jpeg", "bmp", "tif", "tiff"],
    )
    if uploaded is not None:
        try:
            pil_img = Image.open(uploaded).convert("RGB")
            image_rgb = np.array(pil_img, dtype=np.uint8)
            image_name = uploaded.name
        except Exception as exc:
            st.error(f"Could not read uploaded image: {exc}")
else:
    sample_choice = st.selectbox("Choose a synthetic test surface", DEMO_SAMPLE_NAMES)
    image_rgb = generate_demo_image(sample_choice)
    image_name = sample_choice.lower().replace(" ", "_")

if image_rgb is None:
    st.info("Upload an image above or switch to **Built-in Test Sample** to begin.")
    st.stop()

detector_method, cfg, calibration, skeleton_method, view_opts = render_pipeline_sidebar(
    image_shape=image_rgb.shape[:2]
)

working_image_rgb = image_rgb
perspective_cal = view_opts.get("perspective_cal")
if perspective_cal is not None:
    working_image_rgb = rectify_image_perspective(image_rgb, perspective_cal, is_mask=False)
    st.info(
        f"Applied 4-point perspective rectification → {working_image_rgb.shape[1]}×"
        f"{working_image_rgb.shape[0]} px (uniform μ = {calibration.scale:.4f} mm/px)."
    )

with st.spinner("Running traditional DIP preprocessing, detection, and measurements..."):
    try:
        if detector_method == "steger":
            steger_res = detect_cracks_steger(working_image_rgb, config=cfg, color_space="RGB")
            mask = steger_res.mask
        else:
            detection = detect_cracks_detailed(working_image_rgb, config=cfg, color_space="RGB")
            mask = detection.mask

        summary = measure_cracks(
            mask,
            calibration=calibration,
            skeleton_method=skeleton_method,
        )
        overlay_rgb = create_highlighted_overlay(
            working_image_rgb,
            mask,
            summary=summary,
            show_skeleton=bool(view_opts["show_skeleton"]),
            show_width_lines=bool(view_opts["show_width_lines"]),
            show_bboxes=bool(view_opts["show_bboxes"]),
        )
    except Exception as exc:
        st.error(f"Processing failed: {exc}")
        st.stop()

st.subheader("Detection & Measurement Summary")
render_metrics_and_formulas(summary)

if summary.crack_count == 0:
    st.success(
        "No genuine cracks detected (negative / undamaged surface or shadows suppressed)."
    )

tab_main, tab_steps, tab_table = st.tabs(
    ["Visual Results", "Traditional DIP Pipeline Steps", "Per-Crack Table & Exports"]
)

with tab_main:
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown("**Working Image**" if perspective_cal is None else "**Rectified Image**")
        st.image(working_image_rgb, width="stretch")
    with col2:
        st.markdown("**Binary Segmentation Mask (0 / 255)**")
        st.image(mask, clamp=True, width="stretch")
    with col3:
        st.markdown("**Crack-Highlighted Overlay & Width Lines**")
        st.image(overlay_rgb, width="stretch")

with tab_steps:
    if detector_method == "steger":
        p1, p2, p3, p4 = st.columns(4)
        with p1:
            st.markdown("**Grayscale**")
            st.image(steger_res.gray, clamp=True, width="stretch")
        with p2:
            st.markdown("**Integral-Image Local Contrast**")
            st.image(
                steger_res.integral_contrast_map,
                clamp=True,
                width="stretch",
            )
        with p3:
            st.markdown("**Steger Valley Saliency**")
            st.image(steger_res.saliency_map, clamp=True, width="stretch")
        with p4:
            st.markdown("**Minimal-Path Linked Centerline**")
            st.image(steger_res.centerline_mask, clamp=True, width="stretch")
    else:
        p1, p2, p3, p4 = st.columns(4)
        with p1:
            st.markdown("**Grayscale**")
            st.image(detection.preprocessed.gray, clamp=True, width="stretch")
        with p2:
            st.markdown("**Illumination Normalized**")
            st.image(
                detection.preprocessed.illumination_corrected,
                clamp=True,
                width="stretch",
            )
        with p3:
            st.markdown("**CLAHE Enhanced**")
            st.image(detection.preprocessed.enhanced, clamp=True, width="stretch")
        with p4:
            st.markdown("**Multiscale DIP Response**")
            st.image(detection.response_map, clamp=True, width="stretch")

    s1, s2 = st.columns(2)
    with s1:
        st.markdown("**Lantuéjoul Skeleton — PDF Eqs. (16)–(18)**")
        st.image(summary.lantuejoul_skeleton_mask, clamp=True, width="stretch")
    with s2:
        st.markdown("**Active Measurement Skeleton**")
        st.image(summary.skeleton_mask, clamp=True, width="stretch")

with tab_table:
    regions_df = build_regions_dataframe(summary)
    st.dataframe(regions_df, width="stretch")

    csv_text = generate_csv_report(summary, image_name=image_name)
    overlay_bytes = encode_image_png(overlay_rgb)
    mask_bytes = encode_image_png(mask)

    d1, d2, d3 = st.columns(3)
    d1.download_button(
        "Download CSV Report",
        data=csv_text,
        file_name=f"{image_name}_crack_report.csv",
        mime="text/csv",
    )
    d2.download_button(
        "Download Highlighted Overlay (PNG)",
        data=overlay_bytes,
        file_name=f"{image_name}_overlay.png",
        mime="image/png",
    )
    d3.download_button(
        "Download Binary Mask (PNG)",
        data=mask_bytes,
        file_name=f"{image_name}_mask.png",
        mime="image/png",
    )
