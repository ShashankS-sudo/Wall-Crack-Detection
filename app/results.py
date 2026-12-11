"""Visualization and results rendering helpers for CRACK VISION."""

from __future__ import annotations

from typing import Optional

import cv2
import numpy as np
import streamlit as st

from measurement.crack_measurement import CrackMeasurementSummary


def create_highlighted_overlay(
    image_rgb: np.ndarray,
    segmentation_mask: np.ndarray,
    summary: Optional[CrackMeasurementSummary] = None,
    show_skeleton: bool = True,
    show_width_lines: bool = True,
    show_bboxes: bool = True,
    show_ruler: bool = True,
    alpha: float = 0.45,
) -> np.ndarray:
    """Render crack mask, skeleton, Eq. (19) normal width lines, and Eq. (22) bboxes."""
    if image_rgb.ndim == 2:
        base = cv2.cvtColor(image_rgb, cv2.COLOR_GRAY2RGB)
    else:
        base = image_rgb[:, :, :3].copy()

    overlay = base.copy()
    mask_bool = segmentation_mask > 0

    # Highlight segmented crack pixels in crimson-red
    overlay[mask_bool] = (235, 50, 50)
    blended = cv2.addWeighted(overlay, alpha, base, 1.0 - alpha, 0.0)

    if summary is None:
        return blended

    if show_skeleton and np.any(summary.skeleton_mask):
        # Dilate skeleton by 1px for crisp visibility on high-res images
        skel_vis = summary.skeleton_mask > 0
        blended[skel_vis] = (255, 230, 40)

    if show_width_lines and summary.width_samples:
        for sample in summary.width_samples:
            p1 = (int(round(sample.edge_p1[0])), int(round(sample.edge_p1[1])))
            p2 = (int(round(sample.edge_p2[0])), int(round(sample.edge_p2[1])))
            cv2.line(blended, p1, p2, (40, 235, 110), thickness=1, lineType=cv2.LINE_AA)

    if show_bboxes and summary.regions:
        unit = summary.calibration.length_unit
        for region in summary.regions:
            cv2.rectangle(
                blended,
                (region.bbox_X1, region.bbox_Y1),
                (region.bbox_X2, region.bbox_Y2),
                (255, 180, 0),
                thickness=1,
            )
            label = (
                f"#{region.crack_id} ({region.crack_type}) "
                f"L={region.length_calibrated:.1f}{unit}"
            )
            text_y = max(14, region.bbox_Y1 - 5)
            cv2.putText(
                blended,
                label,
                (region.bbox_X1, text_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                (255, 220, 80),
                1,
                cv2.LINE_AA,
            )

    if (
        show_ruler
        and summary.calibration.ruler_p1 is not None
        and summary.calibration.ruler_p2 is not None
    ):
        rp1 = (
            int(round(summary.calibration.ruler_p1[0])),
            int(round(summary.calibration.ruler_p1[1])),
        )
        rp2 = (
            int(round(summary.calibration.ruler_p2[0])),
            int(round(summary.calibration.ruler_p2[1])),
        )
        cv2.line(blended, rp1, rp2, (50, 160, 255), thickness=2, lineType=cv2.LINE_AA)
        cv2.circle(blended, rp1, 4, (50, 160, 255), -1)
        cv2.circle(blended, rp2, 4, (50, 160, 255), -1)

    return blended


def render_metrics_and_formulas(summary: CrackMeasurementSummary) -> None:
    """Display KPI cards and live PDF Eq. (16)-(22) mathematical breakdowns."""
    unit = summary.calibration.length_unit
    area_unit = summary.calibration.area_unit
    mu = summary.calibration.scale

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Detected Cracks", f"{summary.crack_count}")
    c2.metric(
        "Total Length (L = μ·l)",
        f"{summary.total_length_calibrated:.2f} {unit}",
        delta=f"Arc: {summary.total_euclidean_length_calibrated:.2f} {unit}",
        delta_color="off",
    )
    c3.metric("Average Width (d_avg)", f"{summary.avg_width_calibrated:.2f} {unit}")
    c4.metric("Max Width (d_max)", f"{summary.max_width_calibrated:.2f} {unit}")

    c5, c6, c7, c8 = st.columns(4)
    c5.metric("Min Width (d_min)", f"{summary.min_width_calibrated:.2f} {unit}")
    c6.metric("Crack Pixels (E)", f"{summary.total_pixel_count_E:,}")
    c7.metric(
        "Mesh Area (S)", f"{summary.overall_mesh_area_calibrated:.2f} {area_unit}"
    )
    c8.metric("Crack Rate (C_K)", f"{summary.crack_rate_percent:.3f} %")

    with st.expander("PDF Mathematical Formulas & Live Values (Liu 2022, Eqs. 16–22)"):
        x1, x2, y1, y2 = summary.overall_bbox
        st.markdown(
            f"""
**1. Morphological Skeletonization — Eqs. (16)–(18)**
$$S(A) = \\bigcup_{{k=1}}^{{K}} S_k(A), \\quad S_k(A) = (A \\ominus kB) - ((A \\ominus kB) \\circ B), \\quad K = \\max\\{{k \\mid A \\ominus kB \\neq \\emptyset\\}}$$
- Maximum erosion step $K = {summary.skeleton_iterations_K}$, refined skeleton pixel count $l = {summary.total_skeleton_pixels_l}$ px.

**2. Linear Crack Length**
$$L = \\mu \\cdot l$$
- Calibration scale $\\mu = {mu:.4f}$ `{unit}/px` $\\implies L = {mu:.4f} \\times {summary.total_skeleton_pixels_l} = {summary.total_length_calibrated:.3f}$ `{unit}`.

**3. Split-Skeleton Vertical Line Width — Eqs. (19)–(20)**
$$d = \\sqrt{{(x_1 - x_2)^2 + (y_1 - y_2)^2}}, \\quad d_{{\\min}} = \\min(d_i), \\quad d_{{\\max}} = \\max(d_i)$$
- Width samples collected: $n = {len(summary.width_samples)}$ perpendicular cross-sections.
- $d_{{\\min}} = {summary.min_width_calibrated:.3f}$ `{unit}`, $d_{{\\max}} = {summary.max_width_calibrated:.3f}$ `{unit}`.

**4. Unrefined Pixel Count & Average Width — Eq. (21)**
$$E = \\sum_{{x=1}}^{{M}} \\sum_{{y=1}}^{{N}} f(x, y), \\quad d_{{\\text{{avg, px}}}} = \\frac{{E}}{{l}}, \\quad d_{{\\text{{avg}}}} = \\mu \\cdot \\frac{{E}}{{l}}$$
- $E = {summary.total_pixel_count_E}$ px $\\implies d_{{\\text{{avg}}}} = {summary.avg_width_calibrated:.3f}$ `{unit}`.

**5. Mesh / Network Crack Circumscribed Area — Eq. (22)**
$$S = \\mu^2 (X_2 - X_1) \\times (Y_2 - Y_1)$$
- Overall bounds: $X_1={x1}, X_2={x2}, Y_1={y1}, Y_2={y2}$ $\\implies S = {summary.overall_mesh_area_calibrated:.2f}$ `{area_unit}`.
"""
        )
