"""Pure DIP multi-timestamp crack growth & pre-crack darkening analysis (T1 -> T2).

Registers a follow-up inspection image (T2) onto a baseline image (T1) using
classical feature matching (AKAZE/ORB + RANSAC homography), normalizes lighting,
and quantifies:
  1. New crack elongation & newly formed crack area (with registration tolerance).
  2. Average and maximum width expansion (Delta d_avg, Delta d_max).
  3. Emerging pre-crack darkening zones (coherent new darkening between visits).

Zero AI/ML is used anywhere in this module.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import cv2
import numpy as np

from analysis.incipient_risk import compute_structure_tensor_coherence
from image_processing.preprocessing import ColorSpace, to_grayscale
from measurement.calibration import CalibrationInput
from measurement.crack_measurement import CrackMeasurementSummary, measure_cracks


@dataclass
class TemporalGrowthResult:
    """Quantified geometric and photometric crack evolution from T1 to T2."""

    aligned_followup_rgb: np.ndarray
    aligned_followup_mask: np.ndarray
    new_crack_mask: np.ndarray  # Binary uint8 (0/255) newly formed crack pixels
    stable_crack_mask: np.ndarray  # Binary uint8 (0/255) unchanged crack pixels
    precursor_darkening_map: np.ndarray  # Float32 (0..1) coherent new darkening
    growth_overlay_rgb: np.ndarray  # Color-coded T1->T2 comparison overlay
    alignment_mode: str  # "homography_ransac" | "identity_fallback"
    inlier_matches: int
    summary_t1: CrackMeasurementSummary
    summary_t2: CrackMeasurementSummary
    new_crack_pixels: int
    delta_length_calibrated: float
    delta_avg_width_calibrated: float
    delta_max_width_calibrated: float
    growth_percent_area: float
    unit: str


def _is_valid_homography(h_mat: np.ndarray, src_shape: Tuple[int, int], dst_shape: Tuple[int, int]) -> bool:
    """Verify homography is non-degenerate and does not wildly distort scale."""
    if h_mat is None or h_mat.shape != (3, 3) or not np.all(np.isfinite(h_mat)):
        return False
    # Check projective linear part singular values
    sv = np.linalg.svd(h_mat[:2, :2], compute_uv=False)
    if sv[1] < 0.35 or sv[0] > 2.8 or (sv[0] / max(sv[1], 1e-6)) > 2.5:
        return False
    sh, sw = src_shape
    dh, dw = dst_shape
    corners = np.array(
        [[[0.0, 0.0]], [[float(sw), 0.0]], [[float(sw), float(sh)]], [[0.0, float(sh)]]],
        dtype=np.float32,
    )
    warped = cv2.perspectiveTransform(corners, h_mat).reshape(-1, 2)
    area = float(cv2.contourArea(warped.astype(np.float32)))
    return area > 0.25 * float(dh * dw) and area < 4.0 * float(dh * dw)


def _register_followup(
    gray_t1: np.ndarray,
    gray_t2: np.ndarray,
) -> Tuple[np.ndarray, str, int]:
    """Estimate homography mapping T2 coordinates into T1 coordinates."""
    h1, w1 = gray_t1.shape
    h2, w2 = gray_t2.shape

    detectors = []
    for attr, kwargs, norm_type in (
        ("AKAZE_create", {}, cv2.NORM_HAMMING),
        ("ORB_create", {"nfeatures": 1500}, cv2.NORM_HAMMING),
        ("SIFT_create", {"nfeatures": 1000}, cv2.NORM_L2),
    ):
        fn = getattr(cv2, attr, None)
        if fn is not None:
            detectors.append((fn, kwargs, norm_type))

    for detector_fn, kwargs, norm_type in detectors:
        try:
            det = detector_fn(**kwargs)
            kp1, des1 = det.detectAndCompute(gray_t1, None)
            kp2, des2 = det.detectAndCompute(gray_t2, None)
        except cv2.error:
            continue

        if des1 is None or des2 is None or len(kp1) < 8 or len(kp2) < 8:
            continue

        matcher = cv2.BFMatcher(norm_type, crossCheck=False)
        knn = matcher.knnMatch(des2, des1, k=2)
        good = []
        for pair in knn:
            if len(pair) == 2 and pair[0].distance < 0.75 * pair[1].distance:
                good.append(pair[0])

        if len(good) < 8:
            continue

        src_pts = np.float32([kp2[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
        dst_pts = np.float32([kp1[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
        h_mat, inliers = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 4.0)
        n_inliers = int(np.count_nonzero(inliers)) if inliers is not None else 0

        if n_inliers >= 8 and _is_valid_homography(h_mat, (h2, w2), (h1, w1)):
            return h_mat, "homography_ransac", n_inliers

    # Graceful fallback when surfaces lack textured keypoints (e.g., clean synthetic frames)
    sx = float(w1) / float(max(1, w2))
    sy = float(h1) / float(max(1, h2))
    fallback = np.array([[sx, 0.0, 0.0], [0.0, sy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return fallback, "identity_fallback", 0


def compare_temporal_inspections(
    baseline_rgb: np.ndarray,
    followup_rgb: np.ndarray,
    baseline_mask: np.ndarray,
    followup_mask: np.ndarray,
    calibration: CalibrationInput = None,
    color_space: ColorSpace = "RGB",
    registration_tolerance_px: int = 2,
) -> TemporalGrowthResult:
    """Align T2 onto T1 and quantify crack propagation, widening, and pre-crack darkening."""
    h1, w1 = baseline_rgb.shape[:2]
    gray_t1 = to_grayscale(baseline_rgb, color_space=color_space)
    gray_t2 = to_grayscale(followup_rgb, color_space=color_space)

    h_mat, align_mode, n_inliers = _register_followup(gray_t1, gray_t2)

    aligned_rgb = cv2.warpPerspective(
        followup_rgb,
        h_mat,
        (w1, h1),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )
    mask_t1_u8 = np.where(baseline_mask > 0, np.uint8(255), np.uint8(0))
    aligned_mask_raw = cv2.warpPerspective(
        np.where(followup_mask > 0, np.uint8(255), np.uint8(0)),
        h_mat,
        (w1, h1),
        flags=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    aligned_mask_u8 = np.where(aligned_mask_raw > 0, np.uint8(255), np.uint8(0))

    # Measure both timestamps in T1's metric coordinate frame
    summary_t1 = measure_cracks(mask_t1_u8, calibration=calibration)
    summary_t2 = measure_cracks(aligned_mask_u8, calibration=calibration)

    # Registration tolerance collar avoids 1-2 px boundary jitter inflating new growth
    tol_k = max(3, int(registration_tolerance_px) * 2 + 1)
    if tol_k % 2 == 0:
        tol_k += 1
    t1_dil = cv2.dilate(mask_t1_u8, np.ones((tol_k, tol_k), dtype=np.uint8)) > 0
    t2_bool = aligned_mask_u8 > 0
    t1_bool = mask_t1_u8 > 0

    new_crack_bool = t2_bool & (~t1_dil)
    stable_crack_bool = t1_bool & (
        cv2.dilate(aligned_mask_u8, np.ones((tol_k, tol_k), dtype=np.uint8)) > 0
    )
    new_crack_mask = np.where(new_crack_bool, np.uint8(255), np.uint8(0))
    stable_crack_mask = np.where(stable_crack_bool, np.uint8(255), np.uint8(0))

    # Photometric gain/bias normalization over uncracked background
    aligned_gray_t2 = to_grayscale(aligned_rgb, color_space=color_space).astype(np.float32)
    g1_f = gray_t1.astype(np.float32)
    bg_mask = ~(t1_dil | t2_bool)
    if np.count_nonzero(bg_mask) > 100:
        med1 = float(np.median(g1_f[bg_mask]))
        med2 = float(np.median(aligned_gray_t2[bg_mask]))
        mad1 = max(2.0, float(np.median(np.abs(g1_f[bg_mask] - med1))) * 1.4826)
        mad2 = max(2.0, float(np.median(np.abs(aligned_gray_t2[bg_mask] - med2))) * 1.4826)
        norm_t2 = (aligned_gray_t2 - med2) * (mad1 / mad2) + med1
    else:
        norm_t2 = aligned_gray_t2

    darkening = np.maximum(0.0, g1_f - norm_t2)
    coherence_t2, _, _ = compute_structure_tensor_coherence(
        np.clip(norm_t2, 0, 255).astype(np.uint8)
    )
    precursor_darkening = (
        np.clip((darkening - 10.0) / 26.0, 0.0, 1.0)
        * np.clip((coherence_t2 - 0.25) / 0.45, 0.0, 1.0)
        * (~(t1_dil | t2_bool))
    ).astype(np.float32)

    # Render color-coded growth comparison overlay
    base_vis = (
        cv2.cvtColor(aligned_rgb[:, :, :3], cv2.COLOR_BGR2RGB)
        if color_space == "BGR" and aligned_rgb.ndim == 3
        else (
            aligned_rgb[:, :, :3].copy()
            if aligned_rgb.ndim == 3
            else cv2.cvtColor(aligned_rgb, cv2.COLOR_GRAY2RGB)
        )
    )
    overlay = base_vis.copy()
    # Amber highlight for emerging pre-crack darkening
    amber_mask = precursor_darkening >= 0.30
    overlay[amber_mask] = (255, 195, 30)
    # Green for stable pre-existing cracks
    overlay[stable_crack_bool] = (50, 210, 95)
    # Bright Crimson for newly grown / propagated cracks
    overlay[new_crack_bool] = (240, 45, 45)
    blended = cv2.addWeighted(overlay, 0.52, base_vis, 0.48, 0.0)

    new_px = int(np.count_nonzero(new_crack_mask))
    e1 = max(1, summary_t1.total_pixel_count_E)
    growth_pct = (float(new_px) / float(e1)) * 100.0 if summary_t1.total_pixel_count_E > 0 else (100.0 if new_px > 0 else 0.0)

    return TemporalGrowthResult(
        aligned_followup_rgb=aligned_rgb,
        aligned_followup_mask=aligned_mask_u8,
        new_crack_mask=new_crack_mask,
        stable_crack_mask=stable_crack_mask,
        precursor_darkening_map=precursor_darkening,
        growth_overlay_rgb=blended,
        alignment_mode=align_mode,
        inlier_matches=n_inliers,
        summary_t1=summary_t1,
        summary_t2=summary_t2,
        new_crack_pixels=new_px,
        delta_length_calibrated=(
            summary_t2.total_euclidean_length_calibrated - summary_t1.total_euclidean_length_calibrated
        ),
        delta_avg_width_calibrated=(
            summary_t2.avg_width_calibrated - summary_t1.avg_width_calibrated
        ),
        delta_max_width_calibrated=(
            summary_t2.max_width_calibrated - summary_t1.max_width_calibrated
        ),
        growth_percent_area=growth_pct,
        unit=summary_t2.calibration.length_unit,
    )
