"""Steger differential-geometric ridge/valley detector & integral-image contrast.

Implements a pure Traditional DIP crack valley detector (zero AI/ML) using:
  1. O(1) per-pixel Integral-Image (box-filter) local mean & contrast normalization.
  2. Separable 1D Gaussian derivative convolutions for the 2D Hessian at multiple scales.
  3. Exact Steger sub-pixel zero-crossing & curvature eigenvalue evaluation.
  4. Dual-sided outer-wall brightness confirmation to reject step-edges and relief shadows.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter


@dataclass
class StegerValleyMap:
    """Outputs from multi-scale Steger differential-geometric crack valley analysis."""

    integral_contrast: np.ndarray  # Float32 local darkness drop (local_mean - gray)
    saliency_map: np.ndarray  # Float32 scale-normalized Steger valley saliency
    centerline_seeds: np.ndarray  # Bool mask of strict Steger zero-crossing centers
    normal_x: np.ndarray  # Float32 unit normal x-component (across crack)
    normal_y: np.ndarray  # Float32 unit normal y-component (across crack)
    best_sigma: np.ndarray  # Float32 winning Gaussian scale sigma at each pixel
    wall_drop_map: np.ndarray  # Float32 min opposing wall contrast min(I_+ - I, I_- - I)


def compute_integral_local_contrast(
    gray: np.ndarray,
    window_size: int = 51,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute O(1)/pixel local mean, local std, and local darkness contrast.

    Uses OpenCV box filtering (backed by integral-image / summed-area tables)
    so local illumination estimation is independent of window size.
    """
    k = max(11, int(window_size))
    if k % 2 == 0:
        k += 1

    gray_f = gray.astype(np.float32)
    local_mean = cv2.boxFilter(
        gray_f, ddepth=-1, ksize=(k, k), borderType=cv2.BORDER_REPLICATE
    )
    local_sq_mean = cv2.boxFilter(
        gray_f * gray_f, ddepth=-1, ksize=(k, k), borderType=cv2.BORDER_REPLICATE
    )
    local_var = np.maximum(0.0, local_sq_mean - local_mean * local_mean)
    local_std = np.sqrt(local_var)

    # Positive where pixel is darker than its local surface neighborhood
    local_darkness = np.maximum(0.0, local_mean - gray_f)
    return local_darkness, local_mean, local_std


def _hessian_eigen_2d(
    r_xx: np.ndarray,
    r_xy: np.ndarray,
    r_yy: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Closed-form eigenvalues & principal unit normal for 2x2 symmetric Hessians."""
    trace = r_xx + r_yy
    diff = r_xx - r_yy
    disc = np.sqrt(diff * diff + 4.0 * r_xy * r_xy)

    lam_pos = 0.5 * (trace + disc)
    lam_neg = 0.5 * (trace - disc)

    # Choose numerically stable branch for principal eigenvector of lam_pos
    choose_x = r_xx >= r_yy
    vx = np.where(choose_x, lam_pos - r_yy, r_xy)
    vy = np.where(choose_x, r_xy, lam_pos - r_xx)

    norm = np.sqrt(vx * vx + vy * vy)
    valid = norm > 1e-8
    nx = np.where(valid, vx / np.maximum(norm, 1e-8), 1.0)
    ny = np.where(valid, vy / np.maximum(norm, 1e-8), 0.0)
    return lam_pos, lam_neg, nx, ny


def _sample_bilinear(img: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Vectorized bilinear interpolation on a 2D float32 image with border clamping."""
    h, w = img.shape
    xc = np.clip(x, 0.0, float(w - 1))
    yc = np.clip(y, 0.0, float(h - 1))

    x0 = np.floor(xc).astype(np.int32)
    y0 = np.floor(yc).astype(np.int32)
    x1 = np.minimum(x0 + 1, w - 1)
    y1 = np.minimum(y0 + 1, h - 1)

    wx = xc - x0
    wy = yc - y0

    v00 = img[y0, x0]
    v10 = img[y0, x1]
    v01 = img[y1, x0]
    v11 = img[y1, x1]

    return (
        (1.0 - wx) * (1.0 - wy) * v00
        + wx * (1.0 - wy) * v10
        + (1.0 - wx) * wy * v01
        + wx * wy * v11
    )


def compute_steger_valley_response(
    gray: np.ndarray,
    sigmas: Tuple[float, ...] = (1.2, 2.2, 3.5),
    integral_window: int = 51,
    zero_cross_tol: float = 0.60,
) -> StegerValleyMap:
    """Extract multi-scale Steger dark-valley saliency, sub-pixel centers, and normals."""
    if gray.ndim != 2:
        raise ValueError(f"Expected 2D grayscale image, got shape {gray.shape}")

    local_darkness, _, _ = compute_integral_local_contrast(
        gray, window_size=integral_window
    )
    gray_f = gray.astype(np.float32)
    h, w = gray_f.shape

    best_saliency = np.zeros((h, w), dtype=np.float32)
    best_nx = np.ones((h, w), dtype=np.float32)
    best_ny = np.zeros((h, w), dtype=np.float32)
    best_sigma = np.full((h, w), float(sigmas[0]), dtype=np.float32)
    centerline_union = np.zeros((h, w), dtype=bool)

    for sigma in sigmas:
        s = float(sigma)
        r_x = gaussian_filter(gray_f, sigma=s, order=(0, 1), mode="nearest")
        r_y = gaussian_filter(gray_f, sigma=s, order=(1, 0), mode="nearest")
        r_xx = gaussian_filter(gray_f, sigma=s, order=(0, 2), mode="nearest")
        r_xy = gaussian_filter(gray_f, sigma=s, order=(1, 1), mode="nearest")
        r_yy = gaussian_filter(gray_f, sigma=s, order=(2, 0), mode="nearest")

        lam_pos, lam_neg, nx, ny = _hessian_eigen_2d(r_xx, r_xy, r_yy)

        # Directional 1st and 2nd derivatives along principal normal n
        d1 = r_x * nx + r_y * ny
        d2 = lam_pos

        # Sub-pixel valley center offset t along normal n: t = -d1 / d2
        valid_curv = d2 > 1e-4
        t = np.where(valid_curv, -d1 / np.maximum(d2, 1e-4), 999.0)
        px = t * nx
        py = t * ny

        is_center = (
            valid_curv
            & (np.abs(px) <= zero_cross_tol)
            & (np.abs(py) <= zero_cross_tol)
        )

        # Anisotropic dark-valley curvature (suppresses isotropic blobs where |lam_neg| ~ lam_pos)
        aniso_curv = np.maximum(0.0, lam_pos - 0.55 * np.abs(lam_neg))
        # Scale normalization: sigma^2 * curvature makes thin and thick cracks comparable
        center_proximity = np.exp(-(t * t) / (2.0 * 0.55 * 0.55))
        saliency = (s * s) * aniso_curv * center_proximity
        saliency = np.where(valid_curv, saliency, 0.0).astype(np.float32)

        better = saliency > best_saliency
        best_saliency = np.where(better, saliency, best_saliency)
        best_nx = np.where(better, nx, best_nx)
        best_ny = np.where(better, ny, best_ny)
        best_sigma = np.where(better, s, best_sigma)
        centerline_union |= is_center & (saliency > 0.0)

    # Dual-sided outer-wall brightness confirmation along Steger normal n
    yy_grid, xx_grid = np.mgrid[0:h, 0:w].astype(np.float32)
    wall_offset = np.clip(best_sigma * 2.6, 3.0, 12.0)
    smooth_ref = gaussian_filter(gray_f, sigma=0.8, mode="nearest")

    wall_pos = _sample_bilinear(
        smooth_ref, xx_grid + best_nx * wall_offset, yy_grid + best_ny * wall_offset
    )
    wall_neg = _sample_bilinear(
        smooth_ref, xx_grid - best_nx * wall_offset, yy_grid - best_ny * wall_offset
    )

    drop_pos = wall_pos - smooth_ref
    drop_neg = wall_neg - smooth_ref
    wall_drop_map = np.maximum(0.0, np.minimum(drop_pos, drop_neg)).astype(np.float32)
    wall_sym = wall_drop_map / np.maximum(1.0, np.maximum(drop_pos, drop_neg))

    # Gate saliency by dual-sided wall symmetry so step edges & relief shadows vanish
    sym_gate = np.clip((wall_drop_map - 5.0) / 14.0, 0.0, 1.0) * np.clip(
        (wall_sym - 0.20) / 0.28, 0.0, 1.0
    )
    gated_saliency = (best_saliency * sym_gate).astype(np.float32)

    return StegerValleyMap(
        integral_contrast=local_darkness.astype(np.float32),
        saliency_map=gated_saliency,
        centerline_seeds=centerline_union & (sym_gate > 0.15),
        normal_x=best_nx.astype(np.float32),
        normal_y=best_ny.astype(np.float32),
        best_sigma=best_sigma.astype(np.float32),
        wall_drop_map=wall_drop_map,
    )
