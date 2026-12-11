"""Steger differential-geometric ridge/valley detector & integral-image contrast.

Implements a pure Traditional DIP crack valley detector (zero AI/ML) using:
  1. O(1) per-pixel Integral-Image (box-filter) local mean & contrast normalization.
  2. Separable 1D Gaussian derivative convolutions for the 2D Hessian at multiple scales.
  3. Exact Steger sub-pixel zero-crossing & curvature eigenvalue evaluation.
  4. Dual-sided outer-wall brightness confirmation to reject step-edges and relief shadows.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import cv2
import numpy as np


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
    local_std: Optional[np.ndarray] = None  # Float32 integral local standard deviation
    local_snr: Optional[np.ndarray] = None  # Float32 local_darkness / max(local_std, 6)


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


def _gaussian_1d_kernels(sigma: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build exact 1D Gaussian, 1st-derivative, and 2nd-derivative kernels."""
    s = max(0.3, float(sigma))
    radius = max(2, int(round(3.5 * s)))
    x = np.arange(-radius, radius + 1, dtype=np.float32)
    g = np.exp(-(x * x) / (2.0 * s * s))
    g /= np.sum(g)
    g1 = -(x / (s * s)) * g
    g2 = ((x * x - s * s) / (s**4)) * g
    return g.astype(np.float32), g1.astype(np.float32), g2.astype(np.float32)


def compute_steger_valley_response(
    gray: np.ndarray,
    sigmas: Tuple[float, ...] = (1.2, 2.4, 4.0, 5.8),
    integral_window: int = 61,
    zero_cross_tol: float = 0.65,
    shadow_sharpness_floor: float = 13.0,
    use_local_snr: bool = True,
    chromatic_gate: Optional[np.ndarray] = None,
) -> StegerValleyMap:
    """Extract multi-scale Steger dark-valley saliency, sub-pixel centers, and normals."""
    if gray.ndim != 2:
        raise ValueError(f"Expected 2D grayscale image, got shape {gray.shape}")

    local_darkness, _, local_std = compute_integral_local_contrast(
        gray, window_size=integral_window
    )
    local_snr = (local_darkness / np.maximum(local_std, 6.0)).astype(np.float32)
    gray_f = gray.astype(np.float32)
    h, w = gray_f.shape

    best_saliency = np.zeros((h, w), dtype=np.float32)
    best_nx = np.ones((h, w), dtype=np.float32)
    best_ny = np.zeros((h, w), dtype=np.float32)
    best_sigma = np.full((h, w), float(sigmas[0]), dtype=np.float32)
    centerline_union = np.zeros((h, w), dtype=bool)

    for sigma in sigmas:
        s = float(sigma)
        g, g1, g2 = _gaussian_1d_kernels(s)
        # Separable OpenCV SIMD 1D convolutions (6-8x faster than scipy ndimage)
        r_x = cv2.sepFilter2D(gray_f, cv2.CV_32F, g1, g, borderType=cv2.BORDER_REPLICATE)
        r_y = cv2.sepFilter2D(gray_f, cv2.CV_32F, g, g1, borderType=cv2.BORDER_REPLICATE)
        r_xx = cv2.sepFilter2D(gray_f, cv2.CV_32F, g2, g, borderType=cv2.BORDER_REPLICATE)
        r_xy = cv2.sepFilter2D(gray_f, cv2.CV_32F, g1, g1, borderType=cv2.BORDER_REPLICATE)
        r_yy = cv2.sepFilter2D(gray_f, cv2.CV_32F, g, g2, borderType=cv2.BORDER_REPLICATE)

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

        # Anisotropic dark-valley curvature (0.35 weight keeps irregular/spalled cracks strong)
        aniso_curv = np.maximum(0.0, lam_pos - 0.35 * np.abs(lam_neg))
        # Scale normalization: sigma^2 * curvature makes thin and thick cracks comparable
        center_proximity = np.exp(-(t * t) / (2.0 * 0.60 * 0.60))
        saliency = (s * s) * aniso_curv * center_proximity
        saliency = np.where(valid_curv, saliency, 0.0).astype(np.float32)

        better = saliency > best_saliency
        best_saliency = np.where(better, saliency, best_saliency)
        best_nx = np.where(better, nx, best_nx)
        best_ny = np.where(better, ny, best_ny)
        best_sigma = np.where(better, s, best_sigma)
        centerline_union |= is_center & (saliency > 0.0)

    # Sharpness gate separates real cracks from smooth cast-shadow penumbras
    dog_sharp = np.maximum(
        0.0,
        cv2.GaussianBlur(gray_f, (0, 0), 4.0) - cv2.GaussianBlur(gray_f, (0, 0), 1.0),
    )
    sharp_env = cv2.dilate(
        dog_sharp * 1.4, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    )
    sharp_gate = np.clip((sharp_env - float(shadow_sharpness_floor)) / 14.0, 0.0, 1.0)

    # Dual-sided outer-wall brightness confirmation across multiple offsets (for thin & wide cracks)
    xs_1d = np.arange(w, dtype=np.float32)
    ys_1d = np.arange(h, dtype=np.float32)
    xx_grid, yy_grid = np.meshgrid(xs_1d, ys_1d)
    smooth_ref = cv2.GaussianBlur(gray_f, (0, 0), 0.8, borderType=cv2.BORDER_REPLICATE)

    wall_drop_map = np.zeros((h, w), dtype=np.float32)
    wall_sym = np.zeros((h, w), dtype=np.float32)
    for mult in (2.8, 4.5):
        wall_offset = np.clip(best_sigma * mult, 4.0, 24.0)
        dx_map = best_nx * wall_offset
        dy_map = best_ny * wall_offset
        wall_pos = cv2.remap(
            smooth_ref,
            (xx_grid + dx_map).astype(np.float32),
            (yy_grid + dy_map).astype(np.float32),
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
        wall_neg = cv2.remap(
            smooth_ref,
            (xx_grid - dx_map).astype(np.float32),
            (yy_grid - dy_map).astype(np.float32),
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
        drop_pos = wall_pos - smooth_ref
        drop_neg = wall_neg - smooth_ref
        drop = np.maximum(0.0, np.minimum(drop_pos, drop_neg))
        sym = drop / np.maximum(1.0, np.maximum(drop_pos, drop_neg))
        wall_drop_map = np.maximum(wall_drop_map, drop)
        wall_sym = np.maximum(wall_sym, sym)

    # Gate saliency by dual-sided wall symmetry & sharpness so step edges & soft shadows vanish
    sym_gate = np.clip((wall_drop_map - 5.0) / 14.0, 0.0, 1.0) * np.clip(
        (wall_sym - 0.20) / 0.28, 0.0, 1.0
    )
    snr_gate = (
        np.clip((local_snr - 0.45) / 0.90, 0.25, 1.0)
        if use_local_snr
        else np.ones((h, w), dtype=np.float32)
    )
    chroma_gate = (
        chromatic_gate.astype(np.float32)
        if chromatic_gate is not None
        else np.ones((h, w), dtype=np.float32)
    )
    combined_gate = sym_gate * sharp_gate * snr_gate * chroma_gate
    gated_saliency = (best_saliency * combined_gate).astype(np.float32)

    return StegerValleyMap(
        integral_contrast=(local_darkness * sym_gate * chroma_gate).astype(np.float32),
        saliency_map=gated_saliency,
        centerline_seeds=centerline_union & (sym_gate > 0.15) & (sharp_gate > 0.15),
        normal_x=best_nx.astype(np.float32),
        normal_y=best_ny.astype(np.float32),
        best_sigma=best_sigma.astype(np.float32),
        wall_drop_map=wall_drop_map.astype(np.float32),
        local_std=local_std.astype(np.float32),
        local_snr=local_snr,
    )
