"""CRACK VISION - Streamlit Web Application (Traditional DIP + PDF Mathematical Formulas)."""

from __future__ import annotations

import cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

from analysis.incipient_risk import analyze_incipient_damage
from analysis.propagation import analyze_crack_propagation
from analysis.temporal_growth import compare_temporal_inspections
from app.report_generator import (
    build_regions_dataframe,
    encode_image_png,
    generate_csv_report,
)
from app.results import (
    create_highlighted_overlay,
    create_potential_development_overlay,
    render_metrics_and_formulas,
)
from app.ui import (
    DEMO_SAMPLE_NAMES,
    generate_demo_image,
    generate_temporal_followup_demo,
    render_pipeline_sidebar,
)
from image_processing.crack_detector import detect_cracks_detailed
from image_processing.postprocessing import extract_skeleton
from image_processing.preprocessing import compute_chromatic_stain_gate, to_grayscale
from measurement.calibration import rectify_image_perspective
from measurement.crack_measurement import enrich_development_risk, measure_cracks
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

with st.spinner("Running traditional DIP detection, measurements, and potential-crack analysis..."):
    try:
        if detector_method == "steger":
            steger_res = detect_cracks_steger(working_image_rgb, config=cfg, color_space="RGB")
            mask = steger_res.mask
            sub_resp = steger_res.valley.integral_contrast
        else:
            detection = detect_cracks_detailed(working_image_rgb, config=cfg, color_space="RGB")
            mask = detection.mask
            sub_resp = detection.blackhat_map

        summary = measure_cracks(
            mask,
            calibration=calibration,
            skeleton_method=skeleton_method,
        )

        # Run Part B incipient & propagation analysis at working resolution matching sub_resp
        work_h, work_w = sub_resp.shape[:2]
        orig_h, orig_w = working_image_rgb.shape[:2]
        if (work_h, work_w) != (orig_h, orig_w):
            ana_rgb = cv2.resize(working_image_rgb, (work_w, work_h), interpolation=cv2.INTER_AREA)
            ana_mask = cv2.resize(mask, (work_w, work_h), interpolation=cv2.INTER_NEAREST)
            ana_skel = extract_skeleton(ana_mask, method="refined").skeleton_mask
            ana_labels = None
        else:
            ana_rgb = working_image_rgb
            ana_mask = mask
            ana_skel = summary.skeleton_mask
            ana_labels = summary.labels_map

        ana_gray = to_grayscale(ana_rgb, color_space="RGB")
        ana_chroma = compute_chromatic_stain_gate(ana_rgb, color_space="RGB")
        incipient_res = analyze_incipient_damage(
            ana_gray,
            confirmed_mask=ana_mask,
            subthreshold_response=sub_resp,
            chromatic_gate=ana_chroma,
        )
        combined_precursor = np.maximum(
            incipient_res.proto_crack_heatmap,
            incipient_res.crazing_density_map * 0.45,
        )
        propagation_res = analyze_crack_propagation(
            crack_mask=ana_mask,
            skeleton_mask=ana_skel,
            precursor_heatmap=combined_precursor,
            labels_map=ana_labels,
        )
        enrich_development_risk(summary, incipient_res=incipient_res, propagation_res=propagation_res)

        overlay_rgb = create_highlighted_overlay(
            working_image_rgb,
            mask,
            summary=summary,
            show_skeleton=bool(view_opts["show_skeleton"]),
            show_width_lines=bool(view_opts["show_width_lines"]),
            show_bboxes=bool(view_opts["show_bboxes"]),
        )
        dev_overlay_rgb = create_potential_development_overlay(
            ana_rgb,
            ana_mask,
            incipient_res=incipient_res,
            propagation_res=propagation_res,
        )
    except Exception as exc:
        st.error(f"Processing failed: {exc}")
        st.stop()

st.subheader("Detection & Measurement Summary")
render_metrics_and_formulas(summary)

if summary.crack_count == 0 and incipient_res.proto_crack_pixel_count == 0:
    st.success(
        "No genuine cracks or significant proto-crack precursors detected (shadows/stains suppressed)."
    )
elif summary.crack_count == 0 and incipient_res.proto_crack_pixel_count > 0:
    st.warning(
        f"No full cracks detected yet, but {incipient_res.proto_crack_pixel_count} incipient "
        f"proto-crack pixels were flagged — inspect the Potential Crack Development tab."
    )

tab_main, tab_dev, tab_temporal, tab_steps, tab_table = st.tabs(
    [
        "Visual Results",
        "Potential Crack Development",
        "Temporal Growth (T1 → T2)",
        "Traditional DIP Pipeline Steps",
        "Per-Crack Table & Exports",
    ]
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

with tab_dev:
    d_c1, d_c2, d_c3, d_c4, d_c5 = st.columns(5)
    d_c1.metric(
        "Overall Risk",
        f"{summary.development_risk_level} ({summary.development_risk_score:.0f}/100)",
    )
    d_c2.metric("Proto-Crack Pixels", f"{incipient_res.proto_crack_pixel_count:,}")
    d_c3.metric("Crazing Zone %", f"{incipient_res.crazing_zone_percent:.2f}%")
    d_c4.metric("Tip Extensions", f"{len(propagation_res.trajectories)}")
    d_c5.metric("Coalescence Alerts", f"{len(propagation_res.coalescence_alerts)}")

    st.caption(
        "Legend: Crimson = Confirmed Cracks | Amber = Incipient Proto-Cracks | "
        "Magenta = Spalling Halos | Cyan Arrows = Forward Propagation Cones | "
        "Yellow = Coalescence Risk"
    )
    v1, v2, v3 = st.columns(3)
    with v1:
        st.markdown("**Potential Crack Development Overlay**")
        st.image(dev_overlay_rgb, width="stretch")
    with v2:
        st.markdown("**Incipient Proto-Crack Heatmap**")
        st.image(
            np.clip(incipient_res.proto_crack_heatmap * 255.0, 0, 255).astype(np.uint8),
            clamp=True,
            width="stretch",
        )
    with v3:
        st.markdown("**Surface Crazing Density Map**")
        st.image(
            np.clip(incipient_res.crazing_density_map * 255.0, 0, 255).astype(np.uint8),
            clamp=True,
            width="stretch",
        )

    if propagation_res.coalescence_alerts:
        st.markdown("**Coalescence Risk Alerts**")
        coal_df = pd.DataFrame(
            [
                {
                    "crack_a": a.crack_id_a,
                    "crack_b": a.crack_id_b,
                    "gap_px": round(a.gap_px, 1),
                    "precursor_score": round(a.mean_precursor_score, 3),
                    "coalescence_risk": round(a.risk_score, 3),
                }
                for a in propagation_res.coalescence_alerts
            ]
        )
        st.dataframe(coal_df, width="stretch")

    if propagation_res.trajectories:
        st.markdown("**Predicted Crack-Tip Propagation Paths**")
        traj_df = pd.DataFrame(
            [
                {
                    "crack_id": t.crack_id,
                    "tip_xy": str(t.tip_xy),
                    "predicted_ext_px": round(t.predicted_length_px, 1),
                    "tip_taper_px": round(t.tip_taper_px, 2),
                    "precursor_score": round(t.mean_precursor_score, 3),
                    "confidence": round(t.confidence, 3),
                    "coalesces_with": t.coalesces_with_crack_id,
                }
                for t in propagation_res.trajectories
            ]
        )
        st.dataframe(traj_df, width="stretch")

with tab_temporal:
    st.markdown(
        "Compare the active **Baseline (T1)** image above against a **Follow-Up (T2)** "
        "inspection image using AKAZE/ORB + RANSAC homography alignment."
    )
    t2_mode = st.radio(
        "Follow-Up (T2) Source",
        ["Built-in Synthetic T2 Growth Demo", "Upload Follow-Up Image (T2)"],
        horizontal=True,
    )
    t2_rgb: np.ndarray | None = None
    if t2_mode == "Built-in Synthetic T2 Growth Demo":
        t2_rgb = generate_temporal_followup_demo(working_image_rgb)
    else:
        t2_upload = st.file_uploader(
            "Upload Follow-Up (T2) image of the same surface",
            type=["png", "jpg", "jpeg", "bmp", "tif", "tiff"],
            key="t2_uploader",
        )
        if t2_upload is not None:
            t2_rgb = np.array(Image.open(t2_upload).convert("RGB"), dtype=np.uint8)

    if t2_rgb is not None:
        if detector_method == "steger":
            t2_mask = detect_cracks_steger(t2_rgb, config=cfg, color_space="RGB").mask
        else:
            t2_mask = detect_cracks_detailed(t2_rgb, config=cfg, color_space="RGB").mask

        growth = compare_temporal_inspections(
            baseline_rgb=working_image_rgb,
            followup_rgb=t2_rgb,
            baseline_mask=mask,
            followup_mask=t2_mask,
            calibration=calibration,
            color_space="RGB",
        )
        g1, g2, g3, g4, g5 = st.columns(5)
        g1.metric("Alignment", f"{growth.alignment_mode} ({growth.inlier_matches} inliers)")
        g2.metric("New Crack Pixels", f"{growth.new_crack_pixels:,}")
        g3.metric("Area Growth %", f"{growth.growth_percent_area:+.1f}%")
        g4.metric("Δ Arc Length", f"{growth.delta_length_calibrated:+.2f} {growth.unit}")
        g5.metric("Δ Max Width", f"{growth.delta_max_width_calibrated:+.2f} {growth.unit}")

        tc1, tc2, tc3 = st.columns(3)
        with tc1:
            st.markdown("**Baseline (T1)**")
            st.image(working_image_rgb, width="stretch")
        with tc2:
            st.markdown("**Aligned Follow-Up (T2)**")
            st.image(growth.aligned_followup_rgb, width="stretch")
        with tc3:
            st.markdown("**Growth Overlay (Green=Stable, Red=New, Amber=Precursor)**")
            st.image(growth.growth_overlay_rgb, width="stretch")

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
