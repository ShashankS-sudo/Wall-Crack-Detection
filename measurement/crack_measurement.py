"""Crack geometric measurement module implementing PDF mathematical formulas.

Implements the exact geometric formulas from Liu (2022), Section 3 (page 6):
  - Eqs. (16)-(18): Morphological skeleton extraction S(A) and iteration count K.
  - Linear crack length: L = mu * l (where l is skeleton pixel count).
  - Eqs. (19)-(20): Vertical/normal line method on split skeleton:
        d = sqrt((x1 - x2)^2 + (y1 - y2)^2)
        d_min = min(d_i), d_max = max(d_i)
  - Eq. (21): Unrefined crack pixel count & average width:
        E = sum_{x=1..M} sum_{y=1..N} f(x, y)
        Q_mm2 = mu^2 * E, d_avg = Q_mm2 / L = mu * (E / l)
        (Note: pixel average width d_avg_px = E / l.)
  - Eq. (22): Mesh / network crack minimum circumscribed rectangular area:
        S = mu^2 * (X2 - X1) * (Y2 - Y1)

No AI/ML is used anywhere in this module.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from image_processing.postprocessing import (
    SkeletonMethod,
    extract_skeleton,
    prune_skeleton_spurs,
)
from measurement.calibration import CalibrationInfo, CalibrationInput, resolve_calibration


@dataclass
class WidthSample:
    """Single perpendicular width measurement across a crack edge pair (Eq. 19)."""

    crack_id: int
    skeleton_xy: Tuple[int, int]
    edge_p1: Tuple[float, float]  # A(x1, y1)
    edge_p2: Tuple[float, float]  # B(x2, y2)
    width_px: float
    width_calibrated: float


@dataclass
class CrackRegionMetrics:
    """Measurements for a single connected crack region."""

    crack_id: int
    crack_type: str  # "linear" or "network"
    pixel_count_E: int  # Eq. (21) for this component
    skeleton_pixels_l: int
    length_px: float  # l
    length_calibrated: float  # L = mu * l
    min_width_px: float  # Eq. (20)
    max_width_px: float  # Eq. (20)
    avg_width_px: float  # E / l
    min_width_calibrated: float
    max_width_calibrated: float
    avg_width_calibrated: float
    mean_sampled_width_px: float
    mean_sampled_width_calibrated: float
    actual_area_px2: float
    actual_area_calibrated: float  # mu^2 * E
    bbox_X1: int
    bbox_X2: int
    bbox_Y1: int
    bbox_Y2: int
    mesh_area_px2: float  # (X2 - X1) * (Y2 - Y1)
    mesh_area_calibrated: float  # Eq. (22): mu^2 * (X2 - X1) * (Y2 - Y1)
    skeleton_iterations_K: int  # Eq. (18)
    junction_count: int
    euclidean_length_px: float = 0.0
    euclidean_length_calibrated: float = 0.0
    severity_band: str = "Hairline"
    development_risk_score: float = 0.0
    development_risk_level: str = "Low"
    width_samples: List[WidthSample] = field(default_factory=list)


@dataclass
class CrackMeasurementSummary:
    """Complete crack measurement report matching the Module Integration Contract."""

    crack_count: int
    image_shape: Tuple[int, int]
    calibration: CalibrationInfo
    total_pixel_count_E: int  # Eq. (21)
    total_skeleton_pixels_l: int
    total_length_px: float
    total_length_calibrated: float  # L = mu * l
    min_width_px: float  # Eq. (20)
    max_width_px: float  # Eq. (20)
    avg_width_px: float  # E / l
    min_width_calibrated: float
    max_width_calibrated: float
    avg_width_calibrated: float
    total_actual_area_px2: float
    total_actual_area_calibrated: float
    overall_bbox: Tuple[int, int, int, int]  # (X1, X2, Y1, Y2)
    overall_mesh_area_px2: float
    overall_mesh_area_calibrated: float  # Eq. (22)
    crack_rate_percent: float  # C_K = (E / (M * N)) * 100
    skeleton_iterations_K: int  # Eq. (18)
    skeleton_mask: np.ndarray
    lantuejoul_skeleton_mask: np.ndarray
    labels_map: np.ndarray
    total_euclidean_length_px: float = 0.0
    total_euclidean_length_calibrated: float = 0.0
    overall_severity_band: str = "None"
    development_risk_score: float = 0.0
    development_risk_level: str = "Low"
    regions: List[CrackRegionMetrics] = field(default_factory=list)
    width_samples: List[WidthSample] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        """Serialize summary metrics (without large arrays) to a plain dictionary."""
        return {
            "crack_count": self.crack_count,
            "unit": self.calibration.length_unit,
            "area_unit": self.calibration.area_unit,
            "mu_mm_per_px": self.calibration.scale,
            "is_calibrated": self.calibration.is_calibrated,
            "total_pixel_count_E": self.total_pixel_count_E,
            "total_skeleton_pixels_l": self.total_skeleton_pixels_l,
            "total_length_px": round(self.total_length_px, 3),
            "total_length_calibrated": round(self.total_length_calibrated, 3),
            "total_euclidean_length_px": round(self.total_euclidean_length_px, 3),
            "total_euclidean_length_calibrated": round(
                self.total_euclidean_length_calibrated, 3
            ),
            "min_width_px": round(self.min_width_px, 3),
            "max_width_px": round(self.max_width_px, 3),
            "avg_width_px": round(self.avg_width_px, 3),
            "min_width_calibrated": round(self.min_width_calibrated, 3),
            "max_width_calibrated": round(self.max_width_calibrated, 3),
            "avg_width_calibrated": round(self.avg_width_calibrated, 3),
            "total_actual_area_px2": round(self.total_actual_area_px2, 3),
            "total_actual_area_calibrated": round(self.total_actual_area_calibrated, 3),
            "overall_bbox": self.overall_bbox,
            "overall_mesh_area_px2": round(self.overall_mesh_area_px2, 3),
            "overall_mesh_area_calibrated": round(self.overall_mesh_area_calibrated, 3),
            "crack_rate_percent": round(self.crack_rate_percent, 4),
            "skeleton_iterations_K": self.skeleton_iterations_K,
            "overall_severity_band": self.overall_severity_band,
            "development_risk_score": round(self.development_risk_score, 1),
            "development_risk_level": self.development_risk_level,
        }


def classify_width_severity(width_value: float, is_calibrated: bool) -> str:
    """Classify crack width into standard structural inspection severity bands."""
    if width_value <= 0.0:
        return "None"
    if is_calibrated:
        # Aligned with ACI 224R / Eurocode 2 surface crack width thresholds (mm)
        if width_value < 0.2:
            return "Hairline"
        if width_value < 0.4:
            return "Fine"
        if width_value < 1.0:
            return "Moderate"
        return "Severe"
    if width_value < 2.5:
        return "Hairline"
    if width_value < 5.0:
        return "Fine"
    if width_value < 12.0:
        return "Moderate"
    return "Severe"


def _risk_level_from_score(score: float) -> str:
    if score >= 75.0:
        return "Critical"
    if score >= 50.0:
        return "High"
    if score >= 25.0:
        return "Watch"
    return "Low"


def enrich_development_risk(
    summary: CrackMeasurementSummary,
    incipient_res: Any = None,
    propagation_res: Any = None,
) -> CrackMeasurementSummary:
    """Update regional and overall Crack Development Risk Scores (0..100, no AI/ML).

    Combines geometric severity (width, branching junctions) with classical precursor
    indicators (tip propagation trajectories, coalescence alerts, spalling halo, crazing).
    """
    is_cal = summary.calibration.is_calibrated
    width_ref = 1.0 if is_cal else 12.0

    traj_by_crack: Dict[int, List[Any]] = {}
    coal_by_crack: Dict[int, float] = {}
    if propagation_res is not None:
        for t in getattr(propagation_res, "trajectories", []):
            traj_by_crack.setdefault(t.crack_id, []).append(t)
        for c in getattr(propagation_res, "coalescence_alerts", []):
            coal_by_crack[c.crack_id_a] = max(coal_by_crack.get(c.crack_id_a, 0.0), c.risk_score)
            coal_by_crack[c.crack_id_b] = max(coal_by_crack.get(c.crack_id_b, 0.0), c.risk_score)

    spalling_ratio = float(getattr(incipient_res, "spalling_halo_ratio", 0.0)) if incipient_res is not None else 0.0
    crazing_pct = float(getattr(incipient_res, "crazing_zone_percent", 0.0)) if incipient_res is not None else 0.0
    proto_px = int(getattr(incipient_res, "proto_crack_pixel_count", 0)) if incipient_res is not None else 0

    max_region_risk = 0.0
    for r in summary.regions:
        w_val = r.max_width_calibrated if is_cal else r.max_width_px
        r.severity_band = classify_width_severity(w_val, is_cal)
        w_score = min(1.0, w_val / width_ref) * 35.0
        j_score = min(1.0, float(r.junction_count) / 3.0) * 18.0
        len_score = min(1.0, r.euclidean_length_px / 350.0) * 12.0

        trajs = traj_by_crack.get(r.crack_id, [])
        prop_conf = max((t.confidence for t in trajs), default=0.0)
        prop_score = prop_conf * 20.0
        coal_score = coal_by_crack.get(r.crack_id, 0.0) * 15.0
        halo_score = min(1.0, spalling_ratio * 2.5) * 10.0

        total = float(np.clip(w_score + j_score + len_score + prop_score + coal_score + halo_score, 0.0, 100.0))
        r.development_risk_score = round(total, 1)
        r.development_risk_level = _risk_level_from_score(total)
        max_region_risk = max(max_region_risk, total)

    if summary.crack_count == 0:
        # Even with 0 confirmed cracks, incipient proto-cracks & crazing can raise Watch risk
        proto_factor = min(1.0, float(proto_px) / 400.0) * 25.0
        craz_factor = min(1.0, crazing_pct / 20.0) * 20.0
        overall_risk = float(np.clip(proto_factor + craz_factor, 0.0, 100.0))
        summary.overall_severity_band = "None"
    else:
        w_overall = summary.max_width_calibrated if is_cal else summary.max_width_px
        summary.overall_severity_band = classify_width_severity(w_overall, is_cal)
        craz_bonus = min(10.0, crazing_pct * 0.5)
        overall_risk = float(np.clip(max_region_risk + craz_bonus * 0.4, 0.0, 100.0))

    summary.development_risk_score = round(overall_risk, 1)
    summary.development_risk_level = _risk_level_from_score(overall_risk)
    return summary


def _count_8_neighbors(binary_01: np.ndarray) -> np.ndarray:
    """Count 8-connected foreground neighbors for every pixel."""
    kernel = np.array([[1, 1, 1], [1, 0, 1], [1, 1, 1]], dtype=np.uint8)
    counts = cv2.filter2D(
        binary_01.astype(np.uint8), ddepth=-1, kernel=kernel, borderType=cv2.BORDER_CONSTANT
    )
    return counts * binary_01


def _compute_euclidean_skeleton_length(skel_mask: np.ndarray) -> float:
    """Compute diagonal-aware 8-connected Euclidean arc length of a 1-px skeleton.

    Counts horizontal/vertical steps as 1.0 px and unbridged diagonal steps as
    sqrt(2) px, eliminating the ~29.3% underestimation on 45-degree cracks.
    """
    skel_01 = skel_mask > 0
    n_px = int(np.count_nonzero(skel_01))
    if n_px == 0:
        return 0.0
    if n_px == 1:
        return 1.0

    h_edges = int(np.count_nonzero(skel_01[:, :-1] & skel_01[:, 1:]))
    v_edges = int(np.count_nonzero(skel_01[:-1, :] & skel_01[1:, :]))
    # Exclude diagonal pairs already connected via a 4-connected corner
    d1 = int(
        np.count_nonzero(
            skel_01[:-1, :-1] & skel_01[1:, 1:] & (~skel_01[:-1, 1:]) & (~skel_01[1:, :-1])
        )
    )
    d2 = int(
        np.count_nonzero(
            skel_01[:-1, 1:] & skel_01[1:, :-1] & (~skel_01[:-1, :-1]) & (~skel_01[1:, 1:])
        )
    )
    arc = float(h_edges + v_edges) + math.sqrt(2.0) * float(d1 + d2)
    # Add 1.0 endpoint pixel span for open curves so a 100-px straight line measures ~100 px
    return max(1.0, arc + 1.0)


def _split_skeleton_branches(skel_mask: np.ndarray) -> Tuple[np.ndarray, int]:
    """Split a skeleton at junction points (pixels with >2 8-neighbors).

    Implements the "split skeleton" concept from PDF page 6 so tangent estimation
    and perpendicular width lines are computed cleanly along simple branches.
    """
    skel_01 = (skel_mask > 0).astype(np.uint8)
    neighbor_counts = _count_8_neighbors(skel_01)
    junctions = (skel_01 > 0) & (neighbor_counts > 2)
    junction_count = int(np.count_nonzero(junctions))

    split_01 = skel_01.copy()
    split_01[junctions] = 0
    return split_01, junction_count


def _estimate_local_tangent(
    branch_points_xy: np.ndarray,
    center_xy: Tuple[int, int],
    window_radius: int = 5,
) -> Tuple[float, float]:
    """Estimate unit tangent (tx, ty) at center_xy using local PCA on branch points."""
    dx = branch_points_xy[:, 0] - center_xy[0]
    dy = branch_points_xy[:, 1] - center_xy[1]
    local_mask = (dx * dx + dy * dy) <= (window_radius * window_radius)
    local_pts = branch_points_xy[local_mask]

    if len(local_pts) < 2:
        return (1.0, 0.0)

    centered = local_pts.astype(np.float64) - np.mean(local_pts, axis=0)
    cov = np.cov(centered.T)
    if cov.ndim == 0:
        return (1.0, 0.0)

    eigvals, eigvecs = np.linalg.eigh(cov)
    principal = eigvecs[:, int(np.argmax(eigvals))]
    norm = math.hypot(float(principal[0]), float(principal[1]))
    if norm < 1e-8:
        return (1.0, 0.0)
    return (float(principal[0] / norm), float(principal[1] / norm))


def _ray_exit_edge(
    comp_mask_bool: np.ndarray,
    x0: float,
    y0: float,
    nx: float,
    ny: float,
    step: float = 0.25,
    max_dist: float = 250.0,
) -> Tuple[float, float]:
    """March from (x0, y0) along unit normal (nx, ny) until leaving comp_mask_bool."""
    h, w = comp_mask_bool.shape
    last_in_x, last_in_y = x0, y0
    dist = step

    while dist <= max_dist:
        px = x0 + nx * dist
        py = y0 + ny * dist
        ix = int(round(px))
        iy = int(round(py))
        if ix < 0 or ix >= w or iy < 0 or iy >= h or not comp_mask_bool[iy, ix]:
            # Sub-pixel boundary midpoint between last foreground step and first outside step
            return (0.5 * (last_in_x + px), 0.5 * (last_in_y + py))
        last_in_x, last_in_y = px, py
        dist += step

    return (last_in_x, last_in_y)


def _sample_crack_widths(
    comp_mask: np.ndarray,
    comp_skel: np.ndarray,
    crack_id: int,
    mu: float,
    sample_step: int = 5,
    max_samples: int = 120,
) -> Tuple[List[WidthSample], int]:
    """Measure local crack widths using PDF Eq. (19) perpendicular line method."""
    comp_bool = comp_mask > 0
    split_01, junction_count = _split_skeleton_branches(comp_skel)

    # Fallback to unsplit skeleton if splitting removed all points (tiny junction-only blob)
    active_01 = split_01 if np.any(split_01) else (comp_skel > 0).astype(np.uint8)
    num_branches, branch_labels = cv2.connectedComponents(active_01, connectivity=8)

    candidate_points: List[Tuple[int, int, np.ndarray]] = []
    for b_id in range(1, num_branches):
        ys, xs = np.where(branch_labels == b_id)
        if xs.size == 0:
            continue
        pts_xy = np.column_stack((xs, ys))
        # Order roughly along main axis so sampling is evenly distributed
        order = np.lexsort((ys, xs))
        pts_xy = pts_xy[order]
        step = max(1, int(sample_step))
        for idx in range(0, len(pts_xy), step):
            px, py = int(pts_xy[idx, 0]), int(pts_xy[idx, 1])
            candidate_points.append((px, py, pts_xy))

    if not candidate_points:
        return [], junction_count

    if len(candidate_points) > max_samples:
        indices = np.linspace(0, len(candidate_points) - 1, max_samples, dtype=int)
        candidate_points = [candidate_points[i] for i in indices]

    samples: List[WidthSample] = []
    for px, py, branch_pts in candidate_points:
        tx, ty = _estimate_local_tangent(branch_pts, (px, py))
        # Perpendicular (normal) vector to crack tangent
        nx, ny = -ty, tx

        p1 = _ray_exit_edge(comp_bool, float(px), float(py), nx, ny)
        p2 = _ray_exit_edge(comp_bool, float(px), float(py), -nx, -ny)

        # Eq. (19): d = sqrt((x1 - x2)^2 + (y1 - y2)^2)
        d_px = math.hypot(p1[0] - p2[0], p1[1] - p2[1])
        d_px = max(d_px, 1.0)  # A foreground pixel has at least 1 px width
        samples.append(
            WidthSample(
                crack_id=crack_id,
                skeleton_xy=(px, py),
                edge_p1=p1,
                edge_p2=p2,
                width_px=d_px,
                width_calibrated=d_px * mu,
            )
        )

    return samples, junction_count


def measure_cracks(
    segmentation_mask: np.ndarray,
    calibration: CalibrationInput = None,
    skeleton_method: SkeletonMethod = "refined",
    width_sample_step: int = 5,
    min_component_area: int = 1,
    spur_prune_px: int = 4,
) -> CrackMeasurementSummary:
    """Measure crack length, width, pixel area, and mesh area from a binary mask.

    Satisfies the Module Integration Contract:
        measure_cracks(segmentation_mask, calibration=None)

    Args:
        segmentation_mask: 2D binary mask (0 = background, >0 = crack).
        calibration: None (pixel mode), float (mu mm/px), CalibrationInfo, or dict.
        skeleton_method: "refined" (Eq. 16-18 + 1px thinning) or "lantuejoul" (pure Eq. 16-18).
        width_sample_step: Step in skeleton pixels between Eq. (19) width samples.
        min_component_area: Minimum pixel area for an individual connected crack region.

    Returns:
        CrackMeasurementSummary containing overall totals and per-crack details.
    """
    if segmentation_mask is None or segmentation_mask.ndim != 2:
        raise ValueError("segmentation_mask must be a non-empty 2D numpy array.")

    cal = resolve_calibration(calibration)
    mu = cal.scale
    binary_mask = np.where(segmentation_mask > 0, np.uint8(255), np.uint8(0))
    height, width = binary_mask.shape

    if not np.any(binary_mask):
        empty = np.zeros_like(binary_mask)
        return CrackMeasurementSummary(
            crack_count=0,
            image_shape=(height, width),
            calibration=cal,
            total_pixel_count_E=0,
            total_skeleton_pixels_l=0,
            total_length_px=0.0,
            total_length_calibrated=0.0,
            min_width_px=0.0,
            max_width_px=0.0,
            avg_width_px=0.0,
            min_width_calibrated=0.0,
            max_width_calibrated=0.0,
            avg_width_calibrated=0.0,
            total_actual_area_px2=0.0,
            total_actual_area_calibrated=0.0,
            overall_bbox=(0, 0, 0, 0),
            overall_mesh_area_px2=0.0,
            overall_mesh_area_calibrated=0.0,
            crack_rate_percent=0.0,
            skeleton_iterations_K=0,
            skeleton_mask=empty,
            lantuejoul_skeleton_mask=empty,
            labels_map=np.zeros((height, width), dtype=np.int32),
            regions=[],
            width_samples=[],
        )

    num_labels, raw_labels, stats, _ = cv2.connectedComponentsWithStats(
        binary_mask, connectivity=8
    )

    regions: List[CrackRegionMetrics] = []
    all_samples: List[WidthSample] = []
    full_skeleton = np.zeros_like(binary_mask)
    full_lantuejoul = np.zeros_like(binary_mask)
    label_remap = np.zeros(num_labels, dtype=np.int32)
    max_K = 0

    crack_idx = 0
    for label_id in range(1, num_labels):
        comp_area = int(stats[label_id, cv2.CC_STAT_AREA])
        if comp_area < min_component_area:
            continue

        crack_idx += 1
        label_remap[label_id] = crack_idx

        bx = int(stats[label_id, cv2.CC_STAT_LEFT])
        by = int(stats[label_id, cv2.CC_STAT_TOP])
        bw = int(stats[label_id, cv2.CC_STAT_WIDTH])
        bh = int(stats[label_id, cv2.CC_STAT_HEIGHT])

        # Operate on tight bounding-box ROI + 1px zero border for huge speedups
        roi_labels = raw_labels[by : by + bh, bx : bx + bw]
        roi_mask = np.where(roi_labels == label_id, np.uint8(255), np.uint8(0))
        padded_mask = cv2.copyMakeBorder(
            roi_mask, 1, 1, 1, 1, borderType=cv2.BORDER_CONSTANT, value=0
        )

        # Eqs. (16)-(18): Skeletonization on compact ROI
        skel_res = extract_skeleton(padded_mask, method=skeleton_method)
        active_skel = (
            prune_skeleton_spurs(skel_res.skeleton_mask, max_spur_length=spur_prune_px)
            if (skeleton_method == "refined" and spur_prune_px > 0)
            else skel_res.skeleton_mask
        )
        skel_inner = active_skel[1:-1, 1:-1]
        lant_inner = skel_res.lantuejoul_mask[1:-1, 1:-1]

        full_skeleton[by : by + bh, bx : bx + bw] = cv2.bitwise_or(
            full_skeleton[by : by + bh, bx : bx + bw], skel_inner
        )
        full_lantuejoul[by : by + bh, bx : bx + bw] = cv2.bitwise_or(
            full_lantuejoul[by : by + bh, bx : bx + bw], lant_inner
        )
        max_K = max(max_K, skel_res.iterations_K)

        # Eq. (21): Unrefined crack pixel count E
        E_comp = comp_area
        l_comp_raw = int(np.count_nonzero(active_skel))
        l_comp = max(1, l_comp_raw)
        length_px = float(l_comp)
        length_cal = mu * length_px  # L = mu * l
        euclid_px = _compute_euclidean_skeleton_length(active_skel)
        euclid_cal = mu * euclid_px

        # Eqs. (19)-(20): Vertical/normal line widths along split skeleton in ROI
        samples_roi, junction_count = _sample_crack_widths(
            comp_mask=padded_mask,
            comp_skel=active_skel,
            crack_id=crack_idx,
            mu=mu,
            sample_step=width_sample_step,
        )
        off_x = bx - 1
        off_y = by - 1
        samples = [
            WidthSample(
                crack_id=s.crack_id,
                skeleton_xy=(s.skeleton_xy[0] + off_x, s.skeleton_xy[1] + off_y),
                edge_p1=(s.edge_p1[0] + off_x, s.edge_p1[1] + off_y),
                edge_p2=(s.edge_p2[0] + off_x, s.edge_p2[1] + off_y),
                width_px=s.width_px,
                width_calibrated=s.width_calibrated,
            )
            for s in samples_roi
        ]
        all_samples.extend(samples)

        # Average width from Eq. (21): d_avg_px = E / l, d_avg_cal = mu * (E / l)
        avg_w_px = float(E_comp) / float(l_comp)
        avg_w_cal = mu * avg_w_px

        if samples:
            widths_px = [s.width_px for s in samples]
            min_w_px = float(min(widths_px))  # Eq. (20)
            max_w_px = float(max(widths_px))  # Eq. (20)
            mean_sampled_px = float(np.mean(widths_px))
        else:
            min_w_px = avg_w_px
            max_w_px = avg_w_px
            mean_sampled_px = avg_w_px

        # Eq. (22): Minimum circumscribed rectangular area S = mu^2 * (X2 - X1) * (Y2 - Y1)
        X1 = bx
        X2 = bx + bw - 1
        Y1 = by
        Y2 = by + bh - 1
        mesh_px2 = float(max(1, X2 - X1) * max(1, Y2 - Y1))
        mesh_cal = (mu * mu) * mesh_px2

        actual_area_px2 = float(E_comp)
        actual_area_cal = (mu * mu) * actual_area_px2
        crack_type = "network" if junction_count > 0 else "linear"

        regions.append(
            CrackRegionMetrics(
                crack_id=crack_idx,
                crack_type=crack_type,
                pixel_count_E=E_comp,
                skeleton_pixels_l=l_comp_raw,
                length_px=length_px,
                length_calibrated=length_cal,
                min_width_px=min_w_px,
                max_width_px=max_w_px,
                avg_width_px=avg_w_px,
                min_width_calibrated=min_w_px * mu,
                max_width_calibrated=max_w_px * mu,
                avg_width_calibrated=avg_w_cal,
                mean_sampled_width_px=mean_sampled_px,
                mean_sampled_width_calibrated=mean_sampled_px * mu,
                actual_area_px2=actual_area_px2,
                actual_area_calibrated=actual_area_cal,
                bbox_X1=X1,
                bbox_X2=X2,
                bbox_Y1=Y1,
                bbox_Y2=Y2,
                mesh_area_px2=mesh_px2,
                mesh_area_calibrated=mesh_cal,
                skeleton_iterations_K=skel_res.iterations_K,
                junction_count=junction_count,
                euclidean_length_px=euclid_px,
                euclidean_length_calibrated=euclid_cal,
                width_samples=samples,
            )
        )

    clean_labels = label_remap[raw_labels]

    if not regions:
        empty = np.zeros_like(binary_mask)
        return CrackMeasurementSummary(
            crack_count=0,
            image_shape=(height, width),
            calibration=cal,
            total_pixel_count_E=0,
            total_skeleton_pixels_l=0,
            total_length_px=0.0,
            total_length_calibrated=0.0,
            min_width_px=0.0,
            max_width_px=0.0,
            avg_width_px=0.0,
            min_width_calibrated=0.0,
            max_width_calibrated=0.0,
            avg_width_calibrated=0.0,
            total_actual_area_px2=0.0,
            total_actual_area_calibrated=0.0,
            overall_bbox=(0, 0, 0, 0),
            overall_mesh_area_px2=0.0,
            overall_mesh_area_calibrated=0.0,
            crack_rate_percent=0.0,
            skeleton_iterations_K=0,
            skeleton_mask=empty,
            lantuejoul_skeleton_mask=empty,
            labels_map=clean_labels,
            regions=[],
            width_samples=[],
        )

    total_E = sum(r.pixel_count_E for r in regions)
    total_l = sum(r.skeleton_pixels_l for r in regions)
    total_length_px = float(total_l)
    total_length_cal = mu * total_length_px
    total_euclid_px = sum(r.euclidean_length_px for r in regions)
    total_euclid_cal = mu * total_euclid_px

    total_avg_w_px = float(total_E) / float(max(1, total_l))
    total_avg_w_cal = mu * total_avg_w_px

    global_min_w_px = min(r.min_width_px for r in regions)
    global_max_w_px = max(r.max_width_px for r in regions)

    all_X1 = min(r.bbox_X1 for r in regions)
    all_X2 = max(r.bbox_X2 for r in regions)
    all_Y1 = min(r.bbox_Y1 for r in regions)
    all_Y2 = max(r.bbox_Y2 for r in regions)
    overall_mesh_px2 = float(max(1, all_X2 - all_X1) * max(1, all_Y2 - all_Y1))
    overall_mesh_cal = (mu * mu) * overall_mesh_px2

    total_actual_area_px2 = float(total_E)
    total_actual_area_cal = (mu * mu) * total_actual_area_px2
    crack_rate_pct = (float(total_E) / float(max(1, height * width))) * 100.0

    summary = CrackMeasurementSummary(
        crack_count=len(regions),
        image_shape=(height, width),
        calibration=cal,
        total_pixel_count_E=total_E,
        total_skeleton_pixels_l=total_l,
        total_length_px=total_length_px,
        total_length_calibrated=total_length_cal,
        min_width_px=global_min_w_px,
        max_width_px=global_max_w_px,
        avg_width_px=total_avg_w_px,
        min_width_calibrated=global_min_w_px * mu,
        max_width_calibrated=global_max_w_px * mu,
        avg_width_calibrated=total_avg_w_cal,
        total_actual_area_px2=total_actual_area_px2,
        total_actual_area_calibrated=total_actual_area_cal,
        overall_bbox=(all_X1, all_X2, all_Y1, all_Y2),
        overall_mesh_area_px2=overall_mesh_px2,
        overall_mesh_area_calibrated=overall_mesh_cal,
        crack_rate_percent=crack_rate_pct,
        skeleton_iterations_K=max_K,
        skeleton_mask=full_skeleton,
        lantuejoul_skeleton_mask=full_lantuejoul,
        labels_map=clean_labels,
        total_euclidean_length_px=total_euclid_px,
        total_euclidean_length_calibrated=total_euclid_cal,
        regions=regions,
        width_samples=all_samples,
    )
    return enrich_development_risk(summary)
