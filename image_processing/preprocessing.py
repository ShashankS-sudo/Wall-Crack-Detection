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
ColorSpace = Literal["BGR", "RGB", "GRAY"]


@dataclass
class PreprocessingConfig:
    """Configuration for traditional image preprocessing."""

    max_dimension: Optional[int] = 1400
    normalize_illumination: bool = True
    illumination_kernel_size: int = 51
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

    if cfg.normalize_illumination:
        illum = normalize_illumination(gray, kernel_size=cfg.illumination_kernel_size)
    else:
        illum = gray.copy()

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
