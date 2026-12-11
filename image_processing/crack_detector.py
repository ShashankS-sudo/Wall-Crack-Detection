"""Traditional Multiscale DIP Crack Detector for CRACK VISION.

Provides purely mathematical, non-AI/non-DL crack segmentation using:
  1. Illumination normalization & edge-preserving denoising (preprocessing).
  2. Multiscale morphological Black-Hat transforms (dark valley extraction).
  3. Multiscale Hessian / Frangi ridge response (elongated crack enhancement).
  4. Robust MAD noise-floor + hysteresis thresholding.
  5. Morphological refinement & stain/blob rejection.

Exposes `predict(image) -> segmentation_mask` to satisfy the Module Integration
Contract (`predict(image) -> uint8 binary mask (0/255)`).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple

import cv2
import numpy as np

from image_processing.postprocessing import bridge_crack_gaps, morphological_refine
from image_processing.preprocessing import (
    ColorSpace,
    PreprocessedResult,
    PreprocessingConfig,
    preprocess_image,
)


@dataclass
class DetectorConfig:
    """Parameters for traditional multiscale DIP crack detection."""

    surface_preset: str = "General"
    preprocessing: PreprocessingConfig = field(default_factory=PreprocessingConfig)
    blackhat_scales: Tuple[int, ...] = (5, 9, 15, 25)
    frangi_sigmas: Tuple[float, ...] = (1.0, 2.0, 3.5)
    use_frangi: bool = True
    frangi_weight: float = 0.35
    suppress_soft_shadows: bool = True
    shadow_sharpness_floor: float = 18.0
    shadow_sharpness_ratio: float = 0.36
    use_bilateral_symmetry: bool = True
    use_directional_anisotropy: bool = True
    enable_gap_bridging: bool = True
    max_gap_bridge_px: int = 20
    min_crack_contrast: float = 22.0
    high_sigma: float = 4.5
    low_sigma: float = 2.5
    open_kernel_size: int = 3
    close_kernel_size: int = 3
    min_crack_area: int = 35
    filter_round_blobs: bool = True
    max_round_solidity: float = 0.78
    min_elongation: float = 2.0


@dataclass
class DetectionResult:
    """Detailed outputs from the traditional DIP crack detector."""

    mask: np.ndarray  # Binary uint8 (0 / 255) at original input resolution
    working_mask: np.ndarray  # Binary uint8 (0 / 255) at preprocessed working resolution
    response_map: np.ndarray  # Normalized multiscale response (uint8, 0..255)
    blackhat_map: np.ndarray  # Multiscale black-hat response (uint8, 0..255)
    preprocessed: PreprocessedResult


_SURFACE_PRESETS: Dict[str, Dict[str, object]] = {
    "General": {
        "blackhat_scales": (5, 9, 15, 25),
        "min_crack_contrast": 22.0,
        "high_sigma": 4.5,
        "low_sigma": 2.5,
        "min_crack_area": 35,
        "clahe_clip_limit": 2.5,
    },
    "Concrete": {
        "blackhat_scales": (5, 11, 19, 29),
        "min_crack_contrast": 24.0,
        "high_sigma": 4.8,
        "low_sigma": 2.6,
        "min_crack_area": 45,
        "clahe_clip_limit": 2.2,
    },
    "Building Wall / Plaster": {
        "blackhat_scales": (3, 7, 13, 21),
        "min_crack_contrast": 18.0,
        "high_sigma": 4.0,
        "low_sigma": 2.2,
        "min_crack_area": 30,
        "clahe_clip_limit": 2.8,
    },
    "Road / Asphalt": {
        "blackhat_scales": (7, 13, 21, 31),
        "min_crack_contrast": 26.0,
        "high_sigma": 5.0,
        "low_sigma": 2.8,
        "min_crack_area": 55,
        "clahe_clip_limit": 2.0,
    },
    "Structural (Beam/Column/Bridge)": {
        "blackhat_scales": (5, 9, 17, 27),
        "min_crack_contrast": 22.0,
        "high_sigma": 4.5,
        "low_sigma": 2.5,
        "min_crack_area": 40,
        "clahe_clip_limit": 2.5,
    },
}


def get_surface_preset(name: str = "General") -> DetectorConfig:
    """Build a DetectorConfig tuned for one of the four target surface categories."""
    preset = _SURFACE_PRESETS.get(name, _SURFACE_PRESETS["General"])
    pre_cfg = PreprocessingConfig(clahe_clip_limit=float(preset["clahe_clip_limit"]))
    return DetectorConfig(
        surface_preset=name if name in _SURFACE_PRESETS else "General",
        preprocessing=pre_cfg,
        blackhat_scales=tuple(preset["blackhat_scales"]),  # type: ignore[arg-type]
        min_crack_contrast=float(preset["min_crack_contrast"]),
        high_sigma=float(preset["high_sigma"]),
        low_sigma=float(preset["low_sigma"]),
        min_crack_area=int(preset["min_crack_area"]),
    )


def _multiscale_blackhat(gray: np.ndarray, scales: Tuple[int, ...]) -> np.ndarray:
    """Compute pixel-wise maximum morphological Black-Hat across multiple kernel sizes."""
    response = np.zeros(gray.shape, dtype=np.float32)
    for scale in scales:
        k = max(3, int(scale))
        if k % 2 == 0:
            k += 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        bh = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kernel).astype(np.float32)
        response = np.maximum(response, bh)
    return response


def _hysteresis_threshold(
    response: np.ndarray,
    t_low: float,
    t_high: float,
) -> np.ndarray:
    """Keep weak crack pixels only when 8-connected to strong core crack pixels."""
    strong = (response >= t_high).astype(np.uint8)
    if not np.any(strong):
        return np.zeros(response.shape, dtype=np.uint8)

    weak = (response >= t_low).astype(np.uint8)
    num_labels, labels = cv2.connectedComponents(weak, connectivity=8)
    strong_labels = np.unique(labels[strong > 0])
    strong_labels = strong_labels[strong_labels > 0]
    if strong_labels.size == 0:
        return np.zeros(response.shape, dtype=np.uint8)

    mask = np.isin(labels, strong_labels)
    return np.where(mask, np.uint8(255), np.uint8(0))


def _compute_shadow_suppression_gate(
    base_gray: np.ndarray,
    bh_all: np.ndarray,
    scales: Tuple[int, ...],
    sharpness_floor: float,
    min_ratio: float,
) -> np.ndarray:
    """Suppress broad, soft-edged relief/cast shadows while preserving sharp cracks.

    Genuine cracks exhibit steep, high-frequency valley edges (strong fine-scale
    Black-Hat and narrow DoG response) relative to their total Black-Hat depth.
    Wide cast shadows have smooth penumbras where large-scale Black-Hat is high
    but fine-scale valley sharpness and fine-to-coarse ratio remain low.
    """
    fine_scales = tuple(s for s in scales if s <= 11) or (min(scales),)
    bh_fine = _multiscale_blackhat(base_gray, fine_scales)

    base_f = base_gray.astype(np.float32)
    dog = np.maximum(
        0.0,
        cv2.GaussianBlur(base_f, (0, 0), 4.0) - cv2.GaussianBlur(base_f, (0, 0), 1.0),
    )
    sharp_local = 0.65 * bh_fine + 0.35 * (dog * 1.6)
    sharp_env = cv2.dilate(
        sharp_local, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    )

    sharp_gate = np.clip((sharp_env - float(sharpness_floor)) / 18.0, 0.0, 1.0)
    ratio = sharp_env / (bh_all + 5.0)
    ratio_gate = np.clip((ratio - float(min_ratio)) / 0.20, 0.0, 1.0)
    return sharp_gate * ratio_gate


def _compute_bilateral_valley_symmetry(
    base_gray: np.ndarray,
    radii: Tuple[int, ...] = (3, 6, 10),
) -> np.ndarray:
    """Reject step edges & asymmetric relief shadows via opposing-side valley symmetry.

    A genuine crack is darker than the surface on BOTH opposing normal sides
    (min(I_+ - I_0, I_- - I_0) is large and symmetric). Step edges and relief
    shadows have brightness drop on only one side or strong asymmetry.
    """
    base_f = base_gray.astype(np.float32)
    ref = cv2.GaussianBlur(base_f, (3, 3), 0.8)
    h, w = base_f.shape

    directions = ((1, 0), (0, 1), (1, 1), (1, -1))
    max_valley = np.zeros((h, w), dtype=np.float32)
    max_sym = np.zeros((h, w), dtype=np.float32)

    pad = max(radii)
    padded = cv2.copyMakeBorder(ref, pad, pad, pad, pad, borderType=cv2.BORDER_REPLICATE)

    for r in radii:
        for dx, dy in directions:
            ox, oy = dx * r, dy * r
            side_pos = padded[pad + oy : pad + oy + h, pad + ox : pad + ox + w]
            side_neg = padded[pad - oy : pad - oy + h, pad - ox : pad - ox + w]

            d_pos = side_pos - base_f
            d_neg = side_neg - base_f

            valley = np.maximum(0.0, np.minimum(d_pos, d_neg))
            stronger = np.maximum(1.0, np.maximum(d_pos, d_neg))
            sym = valley / stronger

            max_valley = np.maximum(max_valley, valley)
            max_sym = np.maximum(max_sym, sym)

    depth_gate = np.clip((max_valley - 6.0) / 14.0, 0.0, 1.0)
    sym_gate = np.clip((max_sym - 0.18) / 0.30, 0.0, 1.0)
    return depth_gate * sym_gate


def _build_line_kernel(length: int, angle_deg: float) -> np.ndarray:
    """Create a 2D binary linear structuring element rotated to angle_deg."""
    k = max(5, int(length))
    if k % 2 == 0:
        k += 1
    kernel = np.zeros((k, k), dtype=np.uint8)
    center = k // 2
    rad = np.deg2rad(angle_deg)
    dx = np.cos(rad) * (k / 2.0)
    dy = np.sin(rad) * (k / 2.0)
    p1 = (int(round(center - dx)), int(round(center - dy)))
    p2 = (int(round(center + dx)), int(round(center + dy)))
    cv2.line(kernel, p1, p2, 1, thickness=1)
    return kernel


def _compute_directional_anisotropy(
    base_gray: np.ndarray,
    line_length: int = 13,
) -> np.ndarray:
    """Boost linear crack structures and dampen isotropic circular pores/specks."""
    bh_dirs = []
    for angle in (0.0, 45.0, 90.0, 135.0):
        kern = _build_line_kernel(line_length, angle)
        bh_dirs.append(cv2.morphologyEx(base_gray, cv2.MORPH_BLACKHAT, kern).astype(np.float32))

    stacked = np.stack(bh_dirs, axis=0)
    bh_max = np.max(stacked, axis=0)
    bh_min = np.min(stacked, axis=0)
    anisotropy = (bh_max - bh_min) / (bh_max + 8.0)
    return 0.45 + 0.55 * np.clip(anisotropy / 0.45, 0.0, 1.0)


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


def _fast_frangi_dark_ridges(
    gray: np.ndarray,
    sigmas: Tuple[float, ...],
    beta: float = 0.5,
) -> np.ndarray:
    """Fast OpenCV+NumPy float32 2D Frangi dark-ridge filter (40x faster than skimage)."""
    img_f = gray.astype(np.float32) / 255.0
    max_resp = np.zeros_like(img_f)
    inv_2beta2 = 1.0 / (2.0 * beta * beta)

    for sigma in sigmas:
        s = float(sigma)
        g, g1, g2 = _gaussian_1d_kernels(s)
        # Scale-normalized Hessian derivatives (sigma^2)
        s2 = s * s
        r_xx = cv2.sepFilter2D(img_f, cv2.CV_32F, g2, g, borderType=cv2.BORDER_REPLICATE) * s2
        r_yy = cv2.sepFilter2D(img_f, cv2.CV_32F, g, g2, borderType=cv2.BORDER_REPLICATE) * s2
        r_xy = cv2.sepFilter2D(img_f, cv2.CV_32F, g1, g1, borderType=cv2.BORDER_REPLICATE) * s2

        trace = r_xx + r_yy
        diff = r_xx - r_yy
        disc = np.sqrt(diff * diff + 4.0 * r_xy * r_xy)
        lam_pos = 0.5 * (trace + disc)  # Largest eigenvalue (positive on dark valleys)
        lam_neg = 0.5 * (trace - disc)

        # Frangi (1998): |lambda_1| <= |lambda_2| -> choose principal curvature by magnitude
        use_pos = np.abs(lam_pos) >= np.abs(lam_neg)
        lam2 = np.where(use_pos, lam_pos, lam_neg)
        lam1 = np.where(use_pos, lam_neg, lam_pos)

        # Dark ridges require lam2 > 0
        valid = lam2 > 1e-5
        rb = np.where(valid, np.abs(lam1) / np.maximum(np.abs(lam2), 1e-6), 0.0)
        s_sq = lam1 * lam1 + lam2 * lam2
        max_s = float(np.sqrt(np.max(s_sq))) if np.any(valid) else 0.0
        c = max(1e-4, 0.5 * max_s)
        inv_2c2 = 1.0 / (2.0 * c * c)

        vessel = np.exp(-(rb * rb) * inv_2beta2) * (1.0 - np.exp(-s_sq * inv_2c2))
        vessel = np.where(valid, vessel, 0.0).astype(np.float32)
        max_resp = np.maximum(max_resp, vessel)

    return max_resp


def detect_cracks_detailed(
    image: np.ndarray,
    config: Optional[DetectorConfig] = None,
    color_space: ColorSpace = "BGR",
) -> DetectionResult:
    """Run traditional multiscale DIP crack detection and return detailed maps."""
    cfg = config or DetectorConfig()
    pre = preprocess_image(image, config=cfg.preprocessing, color_space=color_space)

    # Use illumination-normalized + denoised grayscale for stable physical valley depth
    # without CLAHE background noise amplification.
    base_gray = pre.denoised
    bh_raw = _multiscale_blackhat(base_gray, cfg.blackhat_scales)

    if cfg.use_frangi and np.max(bh_raw) > cfg.min_crack_contrast * 0.5:
        # Compute Hessian-based dark tubular/crack response (pure math, no AI/ML).
        # Modulate bh_raw rather than scaling by per-image max(frangi), so flat/shadow
        # images cannot be artificially boosted above the physical contrast floor.
        frangi_resp = _fast_frangi_dark_ridges(base_gray, sigmas=cfg.frangi_sigmas)
        ridge_factor = np.clip(frangi_resp * 3.0, 0.0, 1.0)
        w = float(np.clip(cfg.frangi_weight, 0.0, 0.5))
        combined = bh_raw * ((1.0 - w) + w * ridge_factor)
    else:
        combined = bh_raw

    if cfg.use_directional_anisotropy:
        combined = combined * _compute_directional_anisotropy(base_gray)

    if cfg.use_bilateral_symmetry:
        combined = combined * _compute_bilateral_valley_symmetry(base_gray)

    if cfg.suppress_soft_shadows:
        combined = combined * _compute_shadow_suppression_gate(
            base_gray=base_gray,
            bh_all=bh_raw,
            scales=cfg.blackhat_scales,
            sharpness_floor=cfg.shadow_sharpness_floor,
            min_ratio=cfg.shadow_sharpness_ratio,
        )

    # Robust noise-floor estimation via Median Absolute Deviation (MAD)
    median_val = float(np.median(combined))
    mad = float(np.median(np.abs(combined - median_val))) * 1.4826
    noise_scale = max(mad, 2.0)

    t_high = max(cfg.min_crack_contrast, median_val + cfg.high_sigma * noise_scale)
    t_low = max(
        cfg.min_crack_contrast * 0.55, median_val + cfg.low_sigma * noise_scale
    )
    t_low = min(t_low, t_high)

    raw_mask = _hysteresis_threshold(combined, t_low=t_low, t_high=t_high)
    working_mask = morphological_refine(
        raw_mask,
        open_kernel_size=cfg.open_kernel_size,
        close_kernel_size=cfg.close_kernel_size,
        min_area=cfg.min_crack_area,
        filter_round_blobs=cfg.filter_round_blobs,
        max_round_solidity=cfg.max_round_solidity,
        min_elongation=cfg.min_elongation,
    )

    if cfg.enable_gap_bridging:
        working_mask = bridge_crack_gaps(
            working_mask,
            max_gap=cfg.max_gap_bridge_px,
            response_map=np.clip(combined, 0, 255).astype(np.uint8),
            min_gap_response=t_low * 0.30,
        )

    orig_h, orig_w = image.shape[:2]
    work_h, work_w = working_mask.shape[:2]
    if (orig_h, orig_w) != (work_h, work_w):
        final_mask = cv2.resize(
            working_mask, (orig_w, orig_h), interpolation=cv2.INTER_NEAREST
        )
    else:
        final_mask = working_mask.copy()

    return DetectionResult(
        mask=final_mask,
        working_mask=working_mask,
        response_map=np.clip(combined, 0, 255).astype(np.uint8),
        blackhat_map=np.clip(bh_raw, 0, 255).astype(np.uint8),
        preprocessed=pre,
    )


def predict(
    image: np.ndarray,
    config: Optional[DetectorConfig] = None,
    color_space: ColorSpace = "BGR",
) -> np.ndarray:
    """Module Integration Contract: predict(image) -> binary segmentation_mask (0/255)."""
    return detect_cracks_detailed(image, config=config, color_space=color_space).mask
