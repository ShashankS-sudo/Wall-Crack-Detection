"""Pixel-to-millimetre spatial calibration utilities for CRACK VISION.

Supports:
  - Uncalibrated pixel measurements (mu = None -> px / px^2).
  - Paper default calibration (mu = 0.92 mm/px from Liu 2022, page 6).
  - Manual scale factor (mu in mm/px).
  - Two-point manual ruler calibration: mu = D_mm / sqrt((x1-x2)^2 + (y1-y2)^2).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping, Optional, Sequence, Tuple, Union

import cv2
import numpy as np

PAPER_DEFAULT_MU_MM_PER_PX: float = 0.92


@dataclass
class CalibrationInfo:
    """Calibration parameters converting pixel measurements to millimetres."""

    mu_mm_per_px: Optional[float] = None
    mode: str = "uncalibrated"
    ruler_p1: Optional[Tuple[float, float]] = None
    ruler_p2: Optional[Tuple[float, float]] = None
    ruler_distance_mm: Optional[float] = None
    ruler_distance_px: Optional[float] = None

    @property
    def is_calibrated(self) -> bool:
        return self.mu_mm_per_px is not None and self.mu_mm_per_px > 0

    @property
    def scale(self) -> float:
        """Return mu (mm/px) when calibrated, or 1.0 when uncalibrated."""
        return float(self.mu_mm_per_px) if self.is_calibrated else 1.0

    @property
    def length_unit(self) -> str:
        return "mm" if self.is_calibrated else "px"

    @property
    def area_unit(self) -> str:
        return "mm^2" if self.is_calibrated else "px^2"


def uncalibrated() -> CalibrationInfo:
    """Return an uncalibrated pixel-only CalibrationInfo instance."""
    return CalibrationInfo(mu_mm_per_px=None, mode="uncalibrated")


def paper_default_calibration() -> CalibrationInfo:
    """Return the PDF dataset calibration (mu = 0.92 mm/px)."""
    return CalibrationInfo(
        mu_mm_per_px=PAPER_DEFAULT_MU_MM_PER_PX,
        mode="paper_default",
    )


def calibrate_from_scale(
    mu_mm_per_px: float, mode: str = "manual_scale"
) -> CalibrationInfo:
    """Create CalibrationInfo from a known mm-per-pixel scale factor."""
    mu = float(mu_mm_per_px)
    if mu <= 0:
        raise ValueError("Scale factor mu (mm/px) must be greater than 0.")
    return CalibrationInfo(mu_mm_per_px=mu, mode=mode)


def calibrate_from_ruler(
    p1: Tuple[float, float],
    p2: Tuple[float, float],
    real_distance_mm: float,
) -> CalibrationInfo:
    """Compute mu (mm/px) from two reference ruler points and known real distance."""
    dist_mm = float(real_distance_mm)
    if dist_mm <= 0:
        raise ValueError("Known ruler distance (mm) must be greater than 0.")

    dx = float(p1[0]) - float(p2[0])
    dy = float(p1[1]) - float(p2[1])
    dist_px = math.hypot(dx, dy)
    if dist_px <= 1e-6:
        raise ValueError("Ruler endpoints must not coincide (pixel distance is 0).")

    mu = dist_mm / dist_px
    return CalibrationInfo(
        mu_mm_per_px=mu,
        mode="ruler_points",
        ruler_p1=(float(p1[0]), float(p1[1])),
        ruler_p2=(float(p2[0]), float(p2[1])),
        ruler_distance_mm=dist_mm,
        ruler_distance_px=dist_px,
    )


CalibrationInput = Optional[Union[CalibrationInfo, float, int, Mapping[str, Any]]]


def resolve_calibration(calibration: CalibrationInput = None) -> CalibrationInfo:
    """Normalize flexible calibration inputs into a CalibrationInfo instance."""
    if calibration is None:
        return uncalibrated()
    if isinstance(calibration, CalibrationInfo):
        return calibration
    if isinstance(calibration, (int, float)):
        return calibrate_from_scale(float(calibration))
    if isinstance(calibration, Mapping):
        if "p1" in calibration and "p2" in calibration and "distance_mm" in calibration:
            return calibrate_from_ruler(
                calibration["p1"],
                calibration["p2"],
                calibration["distance_mm"],
            )
        if "mu_mm_per_px" in calibration and calibration["mu_mm_per_px"] is not None:
            return calibrate_from_scale(float(calibration["mu_mm_per_px"]))
        return uncalibrated()
    raise TypeError(f"Unsupported calibration type: {type(calibration).__name__}")


@dataclass
class PerspectiveCalibration:
    """4-point homography calibration for rectifying oblique camera views."""

    homography: np.ndarray  # 3x3 float64 perspective transform matrix
    output_size: Tuple[int, int]  # (width, height) of rectified canvas
    calibration_info: CalibrationInfo
    src_quad: Tuple[Tuple[float, float], ...]
    real_width_mm: float
    real_height_mm: float


def _order_quad_points(pts: np.ndarray) -> np.ndarray:
    """Order 4 corner points consistently as (top-left, top-right, bottom-right, bottom-left)."""
    rect = np.zeros((4, 2), dtype=np.float32)
    s = pts.sum(axis=1)
    diff = np.diff(pts, axis=1)
    rect[0] = pts[int(np.argmin(s))]
    rect[2] = pts[int(np.argmax(s))]
    rect[1] = pts[int(np.argmin(diff))]
    rect[3] = pts[int(np.argmax(diff))]
    return rect


def calibrate_perspective_quad(
    src_points: Sequence[Tuple[float, float]],
    real_width_mm: float,
    real_height_mm: float,
    image_shape: Tuple[int, int],
    target_mu_mm_per_px: Optional[float] = None,
) -> PerspectiveCalibration:
    """Compute a perspective rectification homography from 4 coplanar reference points.

    The 4 image points represent the corners of a known physical rectangle of size
    `real_width_mm` x `real_height_mm` on the inspected surface. The resulting
    homography warps the full image onto a fronto-parallel plane with uniform scale.
    """
    if len(src_points) != 4:
        raise ValueError("Perspective calibration requires exactly 4 corner points.")
    w_mm = float(real_width_mm)
    h_mm = float(real_height_mm)
    if w_mm <= 0 or h_mm <= 0:
        raise ValueError("Reference rectangle dimensions (mm) must be positive.")

    src = _order_quad_points(np.asarray(src_points, dtype=np.float32))
    px_w_est = float(np.linalg.norm(src[1] - src[0]))
    px_h_est = float(np.linalg.norm(src[3] - src[0]))
    if px_w_est < 5.0 or px_h_est < 5.0:
        raise ValueError("Perspective reference quad is degenerate or too small.")

    if target_mu_mm_per_px is not None and target_mu_mm_per_px > 0:
        mu = float(target_mu_mm_per_px)
    else:
        mu = 0.5 * ((w_mm / px_w_est) + (h_mm / px_h_est))

    dst_quad_w = w_mm / mu
    dst_quad_h = h_mm / mu
    dst_base = np.array(
        [
            [0.0, 0.0],
            [dst_quad_w, 0.0],
            [dst_quad_w, dst_quad_h],
            [0.0, dst_quad_h],
        ],
        dtype=np.float32,
    )
    h_base = cv2.getPerspectiveTransform(src, dst_base)

    img_h, img_w = int(image_shape[0]), int(image_shape[1])
    corners = np.array(
        [[[0.0, 0.0]], [[float(img_w), 0.0]], [[float(img_w), float(img_h)]], [[0.0, float(img_h)]]],
        dtype=np.float32,
    )
    warped_corners = cv2.perspectiveTransform(corners, h_base).reshape(-1, 2)
    min_xy = np.min(warped_corners, axis=0)
    max_xy = np.max(warped_corners, axis=0)

    # Shift output origin to (0, 0) and cap output dimensions to avoid memory blowup
    tx = -float(min_xy[0])
    ty = -float(min_xy[1])
    out_w = max(16, int(math.ceil(float(max_xy[0] - min_xy[0]))))
    out_h = max(16, int(math.ceil(float(max_xy[1] - min_xy[1]))))
    max_canvas = 2800
    scale_cap = 1.0
    if max(out_w, out_h) > max_canvas:
        scale_cap = float(max_canvas) / float(max(out_w, out_h))
        mu = mu / scale_cap
        out_w = max(16, int(round(out_w * scale_cap)))
        out_h = max(16, int(round(out_h * scale_cap)))

    t_mat = np.array(
        [[scale_cap, 0.0, tx * scale_cap], [0.0, scale_cap, ty * scale_cap], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    h_full = t_mat @ h_base
    cal_info = calibrate_from_scale(mu, mode="perspective_quad")
    return PerspectiveCalibration(
        homography=h_full,
        output_size=(out_w, out_h),
        calibration_info=cal_info,
        src_quad=tuple((float(p[0]), float(p[1])) for p in src),
        real_width_mm=w_mm,
        real_height_mm=h_mm,
    )


def rectify_image_perspective(
    image: np.ndarray,
    perspective_cal: PerspectiveCalibration,
    is_mask: bool = False,
) -> np.ndarray:
    """Warp an image or binary mask to the fronto-parallel calibrated plane."""
    interp = cv2.INTER_NEAREST if is_mask else cv2.INTER_LINEAR
    warped = cv2.warpPerspective(
        image,
        perspective_cal.homography,
        perspective_cal.output_size,
        flags=interp,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    if is_mask:
        return np.where(warped > 0, np.uint8(255), np.uint8(0))
    return warped
