"""Traditional image preprocessing pipeline for CRACK VISION.

Handles resizing, grayscale conversion, illumination normalization,
noise reduction, and CLAHE contrast enhancement without any AI/ML models.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Optional, Tuple

import cv2
import numpy as np

DenoiseMethod = Literal["bilateral", "gaussian", "median", "none"]
IlluminationMethod = Literal["morphological", "retinex"]
ColorSpace = Literal["BGR", "RGB", "GRAY"]


@dataclass
class PreprocessingConfig:
    """Configuration for traditional image preprocessing."""

    max_dimension: Optional[int] = 1400
    normalize_illumination: bool = True
    illumination_method: IlluminationMethod = "morphological"
    illumination_kernel_size: int = 51
    clamp_specular: bool = False
    denoise_method: DenoiseMethod = "bilateral"
    bilateral_d: int = 7
    bilateral_sigma_color: float = 50.0
    bilateral_sigma_space: float = 50.0
    gaussian_kernel_size: int = 5
    median_kernel_size: int = 5
    apply_clahe: bool = True
    clahe_clip_limit: float = 2.5
    clahe_tile_grid_size: Tuple[int, int] = (8, 8)


@dataclass
class PreprocessedResult:
    """Container holding intermediate and final preprocessed images."""

    original: np.ndarray
    resized: np.ndarray
    gray: np.ndarray
    illumination_corrected: np.ndarray
    denoised: np.ndarray
    enhanced: np.ndarray
    scale_factor: float


def _ensure_odd(value: int, minimum: int = 3) -> int:
    val = max(int(value), minimum)
    return val if val % 2 == 1 else val + 1


def resize_image(
    image: np.ndarray, max_dimension: Optional[int] = 1024
) -> Tuple[np.ndarray, float]:
    """Resize image preserving aspect ratio when max(H, W) exceeds max_dimension.

    Returns:
        Tuple of (resized_image, scale_factor) where scale_factor = new / old.
    """
    if image is None or image.size == 0:
        raise ValueError("Input image is empty or None.")

    height, width = image.shape[:2]
    if max_dimension is None or max_dimension <= 0:
        return image.copy(), 1.0

    longest = max(height, width)
    if longest <= max_dimension:
        return image.copy(), 1.0

    scale = max_dimension / float(longest)
    new_w = max(1, int(round(width * scale)))
    new_h = max(1, int(round(height * scale)))
    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)
    return resized, scale


def to_grayscale(image: np.ndarray, color_space: ColorSpace = "BGR") -> np.ndarray:
    """Convert an input image (GRAY, BGR, RGB, or BGRA/RGBA) to uint8 grayscale."""
    if image is None or image.size == 0:
        raise ValueError("Input image is empty or None.")

    if image.ndim == 2:
        gray = image
    elif image.ndim == 3:
        channels = image.shape[2]
        if channels == 1:
            gray = image[:, :, 0]
        elif channels == 3:
            code = cv2.COLOR_RGB2GRAY if color_space == "RGB" else cv2.COLOR_BGR2GRAY
            gray = cv2.cvtColor(image, code)
        elif channels == 4:
            code = cv2.COLOR_RGBA2GRAY if color_space == "RGB" else cv2.COLOR_BGRA2GRAY
            gray = cv2.cvtColor(image, code)
        else:
            raise ValueError(f"Unsupported channel count: {channels}")
    else:
        raise ValueError(f"Unsupported image dimensions: {image.ndim}")

    if gray.dtype != np.uint8:
        gray = np.clip(gray, 0, 255).astype(np.uint8)
    return gray


def normalize_illumination(gray: np.ndarray, kernel_size: int = 51) -> np.ndarray:
    """Normalize uneven lighting and broad shadows via morphological background division.

    Uses a large elliptical morphological closing to estimate the local surface
    illumination envelope, then divides the grayscale intensity by that envelope.
    """
    k = _ensure_odd(kernel_size, minimum=15)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    background = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, kernel).astype(np.float32)
    gray_f = gray.astype(np.float32)

    # Suppress broad shading while preserving dark narrow crack valleys
    corrected = (gray_f / (background + 1.0)) * 255.0
    return np.clip(corrected, 0, 255).astype(np.uint8)


def clamp_specular_glare(
    gray: np.ndarray, kernel_size: int = 41, max_excess: float = 28.0
) -> np.ndarray:
    """Clamp bright specular reflections on wet/glossy surfaces to local median envelope."""
    k = _ensure_odd(kernel_size, minimum=15)
    gray_f = gray.astype(np.float32)
    local_bg = cv2.boxFilter(
        gray_f, ddepth=-1, ksize=(k, k), borderType=cv2.BORDER_REPLICATE
    )
    clamped = np.minimum(gray_f, local_bg + float(max_excess))
    return np.clip(clamped, 0, 255).astype(np.uint8)


def normalize_illumination_retinex(
    gray: np.ndarray,
    sigmas: Tuple[float, ...] = (15.0, 45.0, 95.0),
) -> np.ndarray:
    """Multi-scale Retinex-style ratio illumination normalization (zero AI/ML).

    Divides intensity by a multi-scale Gaussian illumination estimate and rescales
    to preserve the surface's median reflectance while flattening harsh sun/shadow ramps.
    """
    gray_f = np.maximum(gray.astype(np.float32), 1.0)
    log_img = np.log1p(gray_f)
    acc = np.zeros_like(gray_f)
    for sigma in sigmas:
        illum = np.maximum(
            cv2.GaussianBlur(gray_f, (0, 0), float(sigma), borderType=cv2.BORDER_REPLICATE),
            1.0,
        )
        acc += log_img - np.log1p(illum)
    retinex = acc / float(max(1, len(sigmas)))

    # Map centered log-reflectance back to uint8 around bright concrete/wall baseline (~205)
    target_mean = min(220.0, max(165.0, float(np.percentile(gray_f, 75))))
    restored = target_mean * np.exp(retinex)
    return np.clip(restored, 0, 255).astype(np.uint8)


def compute_chromatic_stain_gate(
    image: np.ndarray,
    color_space: ColorSpace = "BGR",
    window_size: int = 51,
) -> np.ndarray:
    """Compute a [0.22, 1.0] gate suppressing high-chroma stains/rust/paint vs cracks.

    Genuine structural cracks are dark, low-chroma crevices (strong L* drop with
    minimal a*/b* shift relative to local surface color). Rust runs, water stains,
    algae, and colored markings exhibit large local chromaticity excursions.
    """
    h, w = image.shape[:2]
    if image.ndim < 3 or image.shape[2] < 3 or color_space == "GRAY":
        return np.ones((h, w), dtype=np.float32)

    rgb_or_bgr = image[:, :, :3]
    if rgb_or_bgr.dtype != np.uint8:
        rgb_or_bgr = np.clip(rgb_or_bgr, 0, 255).astype(np.uint8)

    # Fast bypass for monochrome/synthetic gray-in-RGB images
    c0, c1, c2 = rgb_or_bgr[:, :, 0], rgb_or_bgr[:, :, 1], rgb_or_bgr[:, :, 2]
    if int(np.max(cv2.absdiff(c0, c1))) <= 3 and int(np.max(cv2.absdiff(c1, c2))) <= 3:
        return np.ones((h, w), dtype=np.float32)

    code = cv2.COLOR_RGB2Lab if color_space == "RGB" else cv2.COLOR_BGR2Lab
    # Chroma/stain fields are spatially smooth; computing at 0.5x on large images is ~8x faster
    scale_down = max(h, w) > 700
    if scale_down:
        sw, sh = max(32, w // 2), max(32, h // 2)
        small = cv2.resize(rgb_or_bgr, (sw, sh), interpolation=cv2.INTER_AREA)
        lab = cv2.cvtColor(small, code).astype(np.float32)
        k = _ensure_odd(max(9, window_size // 2), minimum=9)
    else:
        lab = cv2.cvtColor(rgb_or_bgr, code).astype(np.float32)
        k = _ensure_odd(window_size, minimum=15)

    l_ch, a_ch, b_ch = lab[:, :, 0], lab[:, :, 1], lab[:, :, 2]
    l_bg = cv2.boxFilter(l_ch, ddepth=-1, ksize=(k, k), borderType=cv2.BORDER_REPLICATE)
    a_bg = cv2.boxFilter(a_ch, ddepth=-1, ksize=(k, k), borderType=cv2.BORDER_REPLICATE)
    b_bg = cv2.boxFilter(b_ch, ddepth=-1, ksize=(k, k), borderType=cv2.BORDER_REPLICATE)

    delta_l = np.maximum(0.0, l_bg - l_ch)
    delta_c = np.sqrt((a_ch - a_bg) ** 2 + (b_ch - b_bg) ** 2)

    # Only penalize regions with noticeable chroma shift (> 8 Lab units)
    chroma_active = np.clip((delta_c - 8.0) / 8.0, 0.0, 1.0)
    chroma_ratio = delta_c / np.maximum(delta_l + 4.0, 8.0)
    ratio_pen = np.clip((chroma_ratio - 0.42) / 0.45, 0.0, 0.92)
    abs_pen = np.clip((delta_c - 16.0) / 18.0, 0.0, 0.92)
    penalty = np.maximum(ratio_pen, abs_pen) * chroma_active
    gate = (1.0 - penalty).astype(np.float32)
    if scale_down:
        gate = cv2.resize(gate, (w, h), interpolation=cv2.INTER_LINEAR)
    return gate


def reduce_noise(
    gray: np.ndarray,
    method: DenoiseMethod = "bilateral",
    bilateral_d: int = 7,
    bilateral_sigma_color: float = 50.0,
    bilateral_sigma_space: float = 50.0,
    gaussian_kernel_size: int = 5,
    median_kernel_size: int = 5,
) -> np.ndarray:
    """Apply edge-preserving or smoothing noise reduction to a grayscale image."""
    if method == "none":
        return gray.copy()
    if method == "bilateral":
        return cv2.bilateralFilter(
            gray,
            d=max(3, int(bilateral_d)),
            sigmaColor=float(bilateral_sigma_color),
            sigmaSpace=float(bilateral_sigma_space),
        )
    if method == "gaussian":
        k = _ensure_odd(gaussian_kernel_size, minimum=3)
        return cv2.GaussianBlur(gray, (k, k), 0)
    if method == "median":
        k = _ensure_odd(median_kernel_size, minimum=3)
        return cv2.medianBlur(gray, k)
    raise ValueError(f"Unknown denoising method: {method}")


def enhance_contrast(
    gray: np.ndarray,
    clip_limit: float = 2.5,
    tile_grid_size: Tuple[int, int] = (8, 8),
) -> np.ndarray:
    """Enhance local contrast using CLAHE."""
    clahe = cv2.createCLAHE(
        clipLimit=max(0.1, float(clip_limit)),
        tileGridSize=(max(2, int(tile_grid_size[0])), max(2, int(tile_grid_size[1]))),
    )
    return clahe.apply(gray)


def preprocess_image(
    image: np.ndarray,
    config: Optional[PreprocessingConfig] = None,
    color_space: ColorSpace = "BGR",
) -> PreprocessedResult:
    """Run the full traditional preprocessing sequence on an input image."""
    cfg = config or PreprocessingConfig()
    resized, scale_factor = resize_image(image, max_dimension=cfg.max_dimension)
    gray = to_grayscale(resized, color_space=color_space)

    working_gray = (
        clamp_specular_glare(gray, kernel_size=cfg.illumination_kernel_size)
        if cfg.clamp_specular
        else gray
    )

    if cfg.normalize_illumination:
        if cfg.illumination_method == "retinex":
            illum = normalize_illumination_retinex(working_gray)
        else:
            illum = normalize_illumination(
                working_gray, kernel_size=cfg.illumination_kernel_size
            )
    else:
        illum = working_gray.copy()

    denoised = reduce_noise(
        illum,
        method=cfg.denoise_method,
        bilateral_d=cfg.bilateral_d,
        bilateral_sigma_color=cfg.bilateral_sigma_color,
        bilateral_sigma_space=cfg.bilateral_sigma_space,
        gaussian_kernel_size=cfg.gaussian_kernel_size,
        median_kernel_size=cfg.median_kernel_size,
    )

    if cfg.apply_clahe:
        enhanced = enhance_contrast(
            denoised,
            clip_limit=cfg.clahe_clip_limit,
            tile_grid_size=cfg.clahe_tile_grid_size,
        )
    else:
        enhanced = denoised.copy()

    return PreprocessedResult(
        original=image,
        resized=resized,
        gray=gray,
        illumination_corrected=illum,
        denoised=denoised,
        enhanced=enhanced,
        scale_factor=scale_factor,
    )
