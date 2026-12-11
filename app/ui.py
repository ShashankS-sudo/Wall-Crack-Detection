"""Sidebar configuration and built-in synthetic test sample generator."""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import cv2
import numpy as np
import streamlit as st

from image_processing.crack_detector import DetectorConfig, get_surface_preset
from image_processing.postprocessing import SkeletonMethod
from steger_detection.detector import StegerConfig, get_steger_preset
from measurement.calibration import (
    PAPER_DEFAULT_MU_MM_PER_PX,
    CalibrationInfo,
    PerspectiveCalibration,
    calibrate_from_ruler,
    calibrate_from_scale,
    calibrate_perspective_quad,
    paper_default_calibration,
    uncalibrated,
)

DEMO_SAMPLE_NAMES = [
    "Concrete Linear Crack",
    "Branched Network Crack",
    "Thin Hairline Plaster Crack",
    "Incipient Pre-Crack & Coalescing Tips",
    "Shadow & Stain Only (Negative Sample)",
    "Asphalt Road Crack + Reference Ruler",
]


def generate_demo_image(sample_name: str) -> np.ndarray:
    """Create reproducible synthetic surface images (RGB uint8) for testing."""
    rng = np.random.default_rng(42)
    h, w = 480, 640

    if sample_name == "Concrete Linear Crack":
        base = rng.normal(185, 8, (h, w)).astype(np.float32)
        # Mild uneven illumination gradient
        x_grad = np.linspace(0.85, 1.05, w, dtype=np.float32)[None, :]
        img = np.clip(base * x_grad, 0, 255).astype(np.uint8)
        rgb = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
        pts = np.array(
            [[60, 120], [180, 155], [310, 210], [450, 275], [580, 340]], np.int32
        )
        cv2.polylines(rgb, [pts], False, (35, 35, 35), thickness=6, lineType=cv2.LINE_AA)
        return rgb

    if sample_name == "Branched Network Crack":
        base = rng.normal(175, 10, (h, w)).astype(np.uint8)
        rgb = cv2.cvtColor(base, cv2.COLOR_GRAY2RGB)
        main_pts = np.array([[70, 240], [220, 220], [360, 245], [560, 230]], np.int32)
        branch1 = np.array([[220, 220], [280, 120], [340, 60]], np.int32)
        branch2 = np.array([[360, 245], [430, 350], [510, 420]], np.int32)
        cv2.polylines(rgb, [main_pts], False, (30, 30, 30), thickness=5, lineType=cv2.LINE_AA)
        cv2.polylines(rgb, [branch1], False, (40, 40, 40), thickness=3, lineType=cv2.LINE_AA)
        cv2.polylines(rgb, [branch2], False, (40, 40, 40), thickness=4, lineType=cv2.LINE_AA)
        return rgb

    if sample_name == "Thin Hairline Plaster Crack":
        base = rng.normal(215, 4, (h, w)).astype(np.uint8)
        rgb = cv2.cvtColor(base, cv2.COLOR_GRAY2RGB)
        pts = np.array(
            [[100, 80], [190, 140], [270, 230], [330, 320], [420, 410]], np.int32
        )
        cv2.polylines(rgb, [pts], False, (65, 65, 65), thickness=2, lineType=cv2.LINE_AA)
        return rgb

    if sample_name == "Incipient Pre-Crack & Coalescing Tips":
        base = rng.normal(188, 5, (h, w)).astype(np.uint8)
        rgb = cv2.cvtColor(base, cv2.COLOR_GRAY2RGB)
        # Left crack propagating rightward toward a faint precursor & right crack tip
        cv2.line(rgb, (50, 230), (235, 235), (35, 35, 35), thickness=5, lineType=cv2.LINE_AA)
        cv2.line(rgb, (235, 235), (290, 238), (156, 156, 156), thickness=2, lineType=cv2.LINE_AA)
        # Right crack approaching left crack (coalescence hazard)
        cv2.line(rgb, (315, 240), (570, 245), (35, 35, 35), thickness=5, lineType=cv2.LINE_AA)
        # Faint sub-threshold micro-fissure elsewhere on the wall
        cv2.polylines(
            rgb,
            [np.array([[130, 95], [220, 115], [320, 130]], np.int32)],
            False,
            (158, 158, 158),
            thickness=2,
            lineType=cv2.LINE_AA,
        )
        return rgb

    if sample_name == "Shadow & Stain Only (Negative Sample)":
        base = rng.normal(190, 6, (h, w)).astype(np.float32)
        yy, xx = np.mgrid[0:h, 0:w]
        # Broad soft diagonal shadow
        shadow = 1.0 - 0.35 * (1.0 / (1.0 + np.exp(-(xx + yy - 560) / 35.0)))
        img = base * shadow
        # Circular surface stain
        stain_dist = np.hypot(xx - 210, yy - 180)
        img -= 32.0 * np.exp(-(stain_dist**2) / (2 * 38.0**2))
        img_u8 = np.clip(img, 0, 255).astype(np.uint8)
        return cv2.cvtColor(img_u8, cv2.COLOR_GRAY2RGB)

    # Asphalt Road Crack + Reference Ruler
    base = rng.normal(125, 11, (h, w)).astype(np.uint8)
    rgb = cv2.cvtColor(base, cv2.COLOR_GRAY2RGB)
    pts = np.array([[90, 360], [210, 290], [340, 250], [490, 160]], np.int32)
    cv2.polylines(rgb, [pts], False, (20, 20, 20), thickness=7, lineType=cv2.LINE_AA)
    # Draw a visual 100 px reference bar at bottom-left representing e.g. 50 mm
    cv2.rectangle(rgb, (40, 420), (240, 445), (235, 220, 60), -1)
    cv2.line(rgb, (40, 432), (240, 432), (20, 20, 20), 2)
    cv2.putText(
        rgb,
        "100 mm ref (200 px)",
        (45, 412),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (235, 220, 60),
        2,
    )
    return rgb


def generate_temporal_followup_demo(baseline_rgb: np.ndarray) -> np.ndarray:
    """Create a synthetic T2 follow-up showing tip elongation, widening, and slight camera shift."""
    h, w = baseline_rgb.shape[:2]
    t2 = baseline_rgb.copy()
    # Elongate existing crack & add a new secondary branch + emerging pre-crack darkening
    cv2.line(t2, (int(w * 0.48), int(h * 0.50)), (int(w * 0.72), int(h * 0.54)), (32, 32, 32), thickness=6, lineType=cv2.LINE_AA)
    cv2.line(t2, (int(w * 0.35), int(h * 0.45)), (int(w * 0.42), int(h * 0.25)), (38, 38, 38), thickness=3, lineType=cv2.LINE_AA)
    cv2.line(t2, (int(w * 0.72), int(h * 0.54)), (int(w * 0.85), int(h * 0.58)), (148, 148, 148), thickness=2, lineType=cv2.LINE_AA)
    # Apply slight camera shift + rotation to exercise homography registration
    mat = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), 1.2, 1.01)
    mat[0, 2] += 6.0
    mat[1, 2] -= 4.0
    return cv2.warpAffine(t2, mat, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def _render_calibration_controls(
    image_shape: Optional[Tuple[int, int]] = None,
) -> Tuple[CalibrationInfo, Optional[PerspectiveCalibration]]:
    """Render calibration sidebar controls supporting ruler and 4-point homography."""
    st.sidebar.header("3. Spatial Calibration")
    cal_mode = st.sidebar.radio(
        "Calibration Mode",
        [
            "Uncalibrated (Pixels)",
            f"Paper Default ({PAPER_DEFAULT_MU_MM_PER_PX} mm/px)",
            "Manual Scale (mm/px)",
            "Manual 2-Point Ruler Calibration",
            "4-Point Perspective Rectification",
        ],
        index=0,
    )

    if cal_mode == "Uncalibrated (Pixels)":
        return uncalibrated(), None
    if cal_mode.startswith("Paper Default"):
        return paper_default_calibration(), None
    if cal_mode == "Manual Scale (mm/px)":
        mu_val = st.sidebar.number_input(
            "Scale factor μ (mm per pixel)",
            min_value=0.001,
            max_value=100.0,
            value=0.92,
            step=0.01,
            format="%.4f",
        )
        return calibrate_from_scale(mu_val), None
    if cal_mode == "Manual 2-Point Ruler Calibration":
        max_h, max_w = image_shape if image_shape else (480, 640)
        c1, c2 = st.sidebar.columns(2)
        x1 = c1.number_input("Ruler X1", 0, max_w - 1, min(40, max_w - 1))
        y1 = c2.number_input("Ruler Y1", 0, max_h - 1, min(432, max_h - 1))
        x2 = c1.number_input("Ruler X2", 0, max_w - 1, min(240, max_w - 1))
        y2 = c2.number_input("Ruler Y2", 0, max_h - 1, min(432, max_h - 1))
        real_mm = st.sidebar.number_input(
            "Known Ruler Length (mm)", min_value=0.1, max_value=10000.0, value=100.0
        )
        try:
            cal = calibrate_from_ruler((x1, y1), (x2, y2), real_mm)
            st.sidebar.info(
                f"Computed μ = {cal.scale:.4f} mm/px ({cal.ruler_distance_px:.1f} px)"
            )
            return cal, None
        except ValueError as exc:
            st.sidebar.error(str(exc))
            return uncalibrated(), None

    max_h, max_w = image_shape if image_shape else (480, 640)
    st.sidebar.caption("Enter 4 corners of a known rectangular card/sheet on the surface:")
    p_cols = st.sidebar.columns(2)
    tl_x = p_cols[0].number_input("TL X", 0, max_w - 1, int(max_w * 0.2))
    tl_y = p_cols[1].number_input("TL Y", 0, max_h - 1, int(max_h * 0.2))
    tr_x = p_cols[0].number_input("TR X", 0, max_w - 1, int(max_w * 0.7))
    tr_y = p_cols[1].number_input("TR Y", 0, max_h - 1, int(max_h * 0.2))
    br_x = p_cols[0].number_input("BR X", 0, max_w - 1, int(max_w * 0.75))
    br_y = p_cols[1].number_input("BR Y", 0, max_h - 1, int(max_h * 0.6))
    bl_x = p_cols[0].number_input("BL X", 0, max_w - 1, int(max_w * 0.15))
    bl_y = p_cols[1].number_input("BL Y", 0, max_h - 1, int(max_h * 0.6))
    d_cols = st.sidebar.columns(2)
    ref_w_mm = d_cols[0].number_input("Ref Width (mm)", 1.0, 10000.0, 210.0)
    ref_h_mm = d_cols[1].number_input("Ref Height (mm)", 1.0, 10000.0, 297.0)
    try:
        pcal = calibrate_perspective_quad(
            [(tl_x, tl_y), (tr_x, tr_y), (br_x, br_y), (bl_x, bl_y)],
            real_width_mm=ref_w_mm,
            real_height_mm=ref_h_mm,
            image_shape=(max_h, max_w),
        )
        st.sidebar.info(
            f"Rectified canvas {pcal.output_size[0]}×{pcal.output_size[1]} px "
            f"(μ = {pcal.calibration_info.scale:.4f} mm/px)"
        )
        return pcal.calibration_info, pcal
    except ValueError as exc:
        st.sidebar.error(str(exc))
        return uncalibrated(), None


def render_sidebar(
    image_shape: Optional[Tuple[int, int]] = None,
) -> Tuple[DetectorConfig, CalibrationInfo, SkeletonMethod, Dict[str, object]]:
    """Render sidebar controls and return pipeline config, calibration, and view options."""
    st.sidebar.header("1. Surface & DIP Settings")
    preset_name = st.sidebar.selectbox(
        "Surface Category",
        [
            "General",
            "Concrete",
            "Building Wall / Plaster",
            "Road / Asphalt",
            "Structural (Beam/Column/Bridge)",
        ],
    )
    cfg = get_surface_preset(preset_name)

    with st.sidebar.expander("Preprocessing & Detection Tuning", expanded=False):
        cfg.preprocessing.max_dimension = st.slider(
            "Working Resolution Max Side (px)",
            640,
            2400,
            int(cfg.preprocessing.max_dimension or 1400),
            100,
        )
        cfg.preprocessing.normalize_illumination = st.checkbox(
            "Illumination Normalization (Shadow Suppression)",
            value=cfg.preprocessing.normalize_illumination,
        )
        if cfg.preprocessing.normalize_illumination:
            cfg.preprocessing.illumination_method = st.selectbox(
                "Illumination Method",
                ["morphological", "retinex"],
                index=0,
            )  # type: ignore[assignment]
        cfg.preprocessing.clamp_specular = st.checkbox(
            "Clamp Specular Glare (Wet/Glossy Surfaces)",
            value=cfg.preprocessing.clamp_specular,
        )
        cfg.preprocessing.denoise_method = st.selectbox(
            "Noise Reduction",
            ["bilateral", "gaussian", "median", "none"],
            index=0,
        )  # type: ignore[assignment]
        cfg.preprocessing.apply_clahe = st.checkbox(
            "CLAHE Contrast Enhancement", value=cfg.preprocessing.apply_clahe
        )
        cfg.preprocessing.clahe_clip_limit = st.slider(
            "CLAHE Clip Limit", 1.0, 5.0, float(cfg.preprocessing.clahe_clip_limit), 0.1
        )
        cfg.use_frangi = st.checkbox(
            "Multiscale Hessian / Frangi Filter", value=cfg.use_frangi
        )
        cfg.use_phase_congruency = st.checkbox(
            "Log-Gabor Phase Congruency Fusion", value=cfg.use_phase_congruency
        )
        cfg.use_local_snr = st.checkbox(
            "Local Texture SNR Normalization", value=cfg.use_local_snr
        )
        cfg.use_chromatic_stain_veto = st.checkbox(
            "Chromatic Stain / Rust Veto (CIELAB)", value=cfg.use_chromatic_stain_veto
        )
        cfg.use_directional_anisotropy = st.checkbox(
            "Directional Anisotropy Filter",
            value=cfg.use_directional_anisotropy,
        )
        cfg.use_bilateral_symmetry = st.checkbox(
            "Dual-Sided Valley Symmetry (Step-Edge Rejection)",
            value=cfg.use_bilateral_symmetry,
        )
        cfg.suppress_periodic_joints = st.checkbox(
            "Suppress Periodic Masonry / Tile Joints",
            value=cfg.suppress_periodic_joints,
        )
        cfg.suppress_soft_shadows = st.checkbox(
            "Reject Cast / Relief Shadows (Sharpness Gate)",
            value=cfg.suppress_soft_shadows,
        )
        if cfg.suppress_soft_shadows:
            cfg.shadow_sharpness_ratio = st.slider(
                "Shadow Sharpness Ratio Gate",
                0.15,
                0.65,
                float(cfg.shadow_sharpness_ratio),
                0.02,
            )
        cfg.enable_gap_bridging = st.checkbox(
            "Reconnect Collinear Crack Gaps",
            value=cfg.enable_gap_bridging,
        )
        if cfg.enable_gap_bridging:
            cfg.max_gap_bridge_px = st.slider(
                "Max Gap Bridge Distance (px)",
                5,
                40,
                int(cfg.max_gap_bridge_px),
                1,
            )
        cfg.min_crack_contrast = st.slider(
            "Min Crack Contrast Threshold",
            8.0,
            60.0,
            float(cfg.min_crack_contrast),
            1.0,
        )
        cfg.min_crack_area = st.slider(
            "Min Crack Area (pixels)", 10, 300, int(cfg.min_crack_area), 5
        )
        cfg.filter_round_blobs = st.checkbox(
            "Reject Round Stains / Blobs", value=cfg.filter_round_blobs
        )

    st.sidebar.header("2. Skeleton & Measurement")
    skel_choice = st.sidebar.radio(
        "Skeletonization Mode",
        ["Refined Single-Pixel (Eqs. 16–18 + Thinning)", "Pure Lantuéjoul (Eqs. 16–18)"],
        index=0,
    )
    skeleton_method: SkeletonMethod = (
        "refined" if skel_choice.startswith("Refined") else "lantuejoul"
    )

    calibration, perspective_cal = _render_calibration_controls(image_shape)

    st.sidebar.header("4. Overlay Display")
    view_opts: Dict[str, object] = {
        "show_skeleton": st.sidebar.checkbox("Show Skeleton", value=True),
        "show_width_lines": st.sidebar.checkbox(
            "Show Eq. (19) Width Lines", value=True
        ),
        "show_bboxes": st.sidebar.checkbox("Show Eq. (22) Bounding Boxes", value=True),
        "perspective_cal": perspective_cal,
    }

    return cfg, calibration, skeleton_method, view_opts


def render_pipeline_sidebar(
    image_shape: Optional[Tuple[int, int]] = None,
) -> Tuple[str, object, CalibrationInfo, SkeletonMethod, Dict[str, object]]:
    """Render sidebar with detector-method switcher (Black-Hat vs Steger)."""
    st.sidebar.header("0. Detection Technique")
    method_label = st.sidebar.radio(
        "Traditional DIP Method",
        [
            "Multiscale Black-Hat + Frangi (Original)",
            "Steger + Bounded Minimal-Path (New)",
        ],
        index=0,
    )

    if method_label.startswith("Multiscale"):
        cfg, calibration, skeleton_method, view_opts = render_sidebar(image_shape)
        return "blackhat", cfg, calibration, skeleton_method, view_opts

    st.sidebar.header("1. Surface & Steger Settings")
    preset_name = st.sidebar.selectbox(
        "Surface Category",
        [
            "General",
            "Concrete",
            "Building Wall / Plaster",
            "Road / Asphalt",
            "Structural (Beam/Column/Bridge)",
        ],
    )
    scfg: StegerConfig = get_steger_preset(preset_name)

    with st.sidebar.expander("Steger & Minimal-Path Tuning", expanded=False):
        scfg.max_dimension = st.slider(
            "Working Resolution Max Side (px)",
            640,
            2400,
            int(scfg.max_dimension or 1400),
            100,
        )
        scfg.shadow_sharpness_floor = st.slider(
            "Shadow Penumbra Rejection Floor",
            6.0,
            25.0,
            float(scfg.shadow_sharpness_floor),
            0.5,
        )
        scfg.min_saliency = st.slider(
            "Min Steger Valley Saliency",
            4.0,
            40.0,
            float(scfg.min_saliency),
            0.5,
        )
        scfg.min_integral_contrast = st.slider(
            "Min Integral-Image Contrast",
            5.0,
            45.0,
            float(scfg.min_integral_contrast),
            1.0,
        )
        scfg.max_link_gap = st.slider(
            "Minimal-Path Max Link Gap (px)",
            0,
            80,
            int(scfg.max_link_gap),
            2,
        )
        scfg.min_path_pixels = st.slider(
            "Min Crack Path Length (px)",
            8,
            120,
            int(scfg.min_path_pixels),
            2,
        )
        scfg.max_half_width = st.slider(
            "Max Crack Half-Width Search (px)",
            4.0,
            32.0,
            float(scfg.max_half_width),
            1.0,
        )
        scfg.use_local_snr = st.checkbox(
            "Local Texture SNR Normalization", value=scfg.use_local_snr
        )
        scfg.use_chromatic_stain_veto = st.checkbox(
            "Chromatic Stain / Rust Veto (CIELAB)", value=scfg.use_chromatic_stain_veto
        )
        scfg.suppress_periodic_joints = st.checkbox(
            "Suppress Periodic Masonry / Tile Joints",
            value=scfg.suppress_periodic_joints,
        )

    st.sidebar.header("2. Skeleton & Measurement")
    skel_choice = st.sidebar.radio(
        "Skeletonization Mode",
        ["Refined Single-Pixel (Eqs. 16–18 + Thinning)", "Pure Lantuéjoul (Eqs. 16–18)"],
        index=0,
    )
    skeleton_method: SkeletonMethod = (
        "refined" if skel_choice.startswith("Refined") else "lantuejoul"
    )

    calibration, perspective_cal = _render_calibration_controls(image_shape)

    st.sidebar.header("4. Overlay Display")
    view_opts: Dict[str, object] = {
        "show_skeleton": st.sidebar.checkbox("Show Skeleton", value=True),
        "show_width_lines": st.sidebar.checkbox(
            "Show Eq. (19) Width Lines", value=True
        ),
        "show_bboxes": st.sidebar.checkbox("Show Eq. (22) Bounding Boxes", value=True),
        "perspective_cal": perspective_cal,
    }

    return "steger", scfg, calibration, skeleton_method, view_opts
