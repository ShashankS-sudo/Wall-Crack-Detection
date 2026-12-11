"""Visualization and results rendering helpers for CRACK VISION."""

from __future__ import annotations

from typing import Any, Optional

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


def create_potential_development_overlay(
    image_rgb: np.ndarray,
    crack_mask: np.ndarray,
    incipient_res: Any = None,
    propagation_res: Any = None,
) -> np.ndarray:
    """Render confirmed cracks, proto-cracks, spalling halos, and tip propagation cones."""
    if image_rgb.ndim == 2:
        base = cv2.cvtColor(image_rgb, cv2.COLOR_GRAY2RGB)
    else:
        base = image_rgb[:, :, :3].copy()

    overlay = base.copy()

    # Warm amber wash on sub-threshold proto-crack & crazing hotspots
    if incipient_res is not None:
        heat = getattr(incipient_res, "proto_crack_heatmap", None)
        if heat is not None and heat.shape == base.shape[:2]:
            warm = np.clip((heat - 0.20) / 0.65, 0.0, 1.0)
            overlay[:, :, 0] = np.clip(overlay[:, :, 0].astype(np.float32) + warm * 110.0, 0, 255).astype(np.uint8)
            overlay[:, :, 1] = np.clip(overlay[:, :, 1].astype(np.float32) + warm * 55.0, 0, 255).astype(np.uint8)

        spall = getattr(incipient_res, "spalling_halo_mask", None)
        if spall is not None and spall.shape == base.shape[:2]:
            overlay[spall > 0] = (210, 65, 220)

        proto = getattr(incipient_res, "proto_crack_mask", None)
        if proto is not None and proto.shape == base.shape[:2]:
            overlay[proto > 0] = (255, 165, 20)

    # Subtle crimson on confirmed cracks
    overlay[crack_mask > 0] = (225, 45, 45)
    blended = cv2.addWeighted(overlay, 0.50, base, 0.50, 0.0)

    # Cyan forward-propagation trajectories & arrowheads
    if propagation_res is not None:
        for traj in getattr(propagation_res, "trajectories", []):
            pts = traj.predicted_path
            if len(pts) >= 2:
                pts_arr = np.array(pts, dtype=np.int32).reshape(-1, 1, 2)
                cv2.polylines(blended, [pts_arr], False, (30, 225, 255), thickness=2, lineType=cv2.LINE_AA)
                p_start = pts[max(0, len(pts) - 4)]
                p_end = pts[-1]
                cv2.arrowedLine(
                    blended,
                    p_start,
                    p_end,
                    (30, 225, 255),
                    thickness=2,
                    tipLength=0.45,
                    line_type=cv2.LINE_AA,
                )
                cv2.circle(blended, traj.tip_xy, 4, (255, 255, 255), -1)

        # Bright yellow coalescence risk bridges
        for alert in getattr(propagation_res, "coalescence_alerts", []):
            cv2.line(
                blended,
                alert.point_a_xy,
                alert.point_b_xy,
                (255, 235, 40),
                thickness=2,
                lineType=cv2.LINE_AA,
            )
            mid_x = (alert.point_a_xy[0] + alert.point_b_xy[0]) // 2
            mid_y = (alert.point_a_xy[1] + alert.point_b_xy[1]) // 2
            cv2.putText(
                blended,
                f"Coalesce {alert.risk_score:.0%}",
                (mid_x + 4, max(14, mid_y - 4)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                (255, 240, 80),
                1,
                cv2.LINE_AA,
            )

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
    c8.metric(
        "Dev Risk / Severity",
        f"{summary.development_risk_level} ({summary.development_risk_score:.0f}/100)",
        delta=f"Band: {summary.overall_severity_band} | C_K={summary.crack_rate_percent:.2f}%",
        delta_color="off",
    )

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
