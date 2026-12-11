"""High-level Steger + Bounded Minimal-Path crack detector interface.

Provides `predict(image) -> segmentation_mask` matching CRACK VISION's module
integration contract, using zero AI/ML.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import cv2
import numpy as np

from image_processing.postprocessing import suppress_periodic_grid_joints
from image_processing.preprocessing import (
    ColorSpace,
    compute_chromatic_stain_gate,
    resize_image,
    to_grayscale,
)
from steger_detection.minimal_path import fill_crack_width_to_edges, link_crack_paths
from steger_detection.steger_ridge import StegerValleyMap, compute_steger_valley_response


@dataclass
class StegerConfig:
    """Configuration for Steger + Bounded Minimal-Path crack detection."""

    surface_preset: str = "General"
    max_dimension: Optional[int] = 1400
    sigmas: Tuple[float, ...] = (1.2, 2.4, 4.0, 5.8)
    integral_window: int = 61
    zero_cross_tol: float = 0.65
    shadow_sharpness_floor: float = 13.0
    use_local_snr: bool = True
    use_chromatic_stain_veto: bool = True
    suppress_periodic_joints: bool = True
    min_saliency: float = 8.5
    mad_sigma: float = 3.5
    min_integral_contrast: float = 13.0
    max_link_gap: int = 45
    max_mean_path_cost: float = 7.5
    min_path_pixels: int = 20
    max_half_width: float = 24.0
    min_wall_rise: float = 7.0


@dataclass
class StegerDetectionResult:
    """Detailed outputs from Steger + Bounded Minimal-Path crack detection."""

    mask: np.ndarray  # Final binary mask (0 / 255) at original input resolution
    working_mask: np.ndarray  # Binary mask at working resolution
    centerline_mask: np.ndarray  # Linked Steger centerline mask (0 / 255)
    saliency_map: np.ndarray  # Normalized uint8 visualization of Steger saliency
    integral_contrast_map: np.ndarray  # Normalized uint8 integral-image contrast
    gray: np.ndarray  # Working grayscale image
    valley: StegerValleyMap


_STEGER_PRESETS: Dict[str, Dict[str, object]] = {
    "General": {
        "sigmas": (1.2, 2.4, 4.0, 5.8),
        "min_saliency": 8.5,
        "mad_sigma": 3.5,
        "min_integral_contrast": 13.0,
        "shadow_sharpness_floor": 13.0,
        "min_path_pixels": 20,
    },
    "Concrete": {
        "sigmas": (1.2, 2.5, 4.2, 6.0),
        "min_saliency": 8.5,
        "mad_sigma": 3.6,
        "min_integral_contrast": 13.0,
        "shadow_sharpness_floor": 12.5,
        "min_path_pixels": 22,
    },
    "Building Wall / Plaster": {
        "sigmas": (1.0, 2.0, 3.5),
        "min_saliency": 8.5,
        "mad_sigma": 3.5,
        "min_integral_contrast": 12.0,
        "shadow_sharpness_floor": 14.5,
        "min_path_pixels": 20,
    },
    "Road / Asphalt": {
        "sigmas": (1.4, 2.6, 4.2, 6.0),
        "min_saliency": 9.5,
        "mad_sigma": 3.8,
        "min_integral_contrast": 15.0,
        "shadow_sharpness_floor": 13.0,
        "min_path_pixels": 26,
    },
    "Structural (Beam/Column/Bridge)": {
        "sigmas": (1.2, 2.4, 4.0, 5.8),
        "min_saliency": 8.5,
        "mad_sigma": 3.5,
        "min_integral_contrast": 13.0,
        "shadow_sharpness_floor": 13.0,
        "min_path_pixels": 22,
    },
}


def get_steger_preset(name: str = "General") -> StegerConfig:
    """Return a StegerConfig tuned for the selected surface category."""
    preset = _STEGER_PRESETS.get(name, _STEGER_PRESETS["General"])
    return StegerConfig(
        surface_preset=name if name in _STEGER_PRESETS else "General",
        sigmas=tuple(preset["sigmas"]),  # type: ignore[arg-type]
        min_saliency=float(preset["min_saliency"]),
        mad_sigma=float(preset["mad_sigma"]),
        min_integral_contrast=float(preset["min_integral_contrast"]),
        shadow_sharpness_floor=float(preset["shadow_sharpness_floor"]),
        min_path_pixels=int(preset["min_path_pixels"]),
    )


def detect_cracks_steger(
    image: np.ndarray,
    config: Optional[StegerConfig] = None,
    color_space: ColorSpace = "BGR",
) -> StegerDetectionResult:
    """Run Steger Valley + Bounded Minimal-Path + Edge-to-Edge Fill detection."""
    cfg = config or StegerConfig()
    resized, _ = resize_image(image, max_dimension=cfg.max_dimension)
    gray = to_grayscale(resized, color_space=color_space)
    chroma_gate = (
        compute_chromatic_stain_gate(resized, color_space=color_space)
        if cfg.use_chromatic_stain_veto
        else None
    )

    valley = compute_steger_valley_response(
        gray,
        sigmas=cfg.sigmas,
        integral_window=cfg.integral_window,
        zero_cross_tol=cfg.zero_cross_tol,
        shadow_sharpness_floor=cfg.shadow_sharpness_floor,
        use_local_snr=cfg.use_local_snr,
        chromatic_gate=chroma_gate,
    )

    # Adaptive MAD threshold + centerline hysteresis for wide/weathered crack continuity
    sal = valley.saliency_map
    med = float(np.median(sal))
    mad = float(np.median(np.abs(sal - med))) * 1.4826
    sal_thresh = max(cfg.min_saliency, med + cfg.mad_sigma * max(mad, 1.0))

    strong_seeds = (
        valley.centerline_seeds
        & (sal >= sal_thresh)
        & (valley.integral_contrast >= cfg.min_integral_contrast)
    )
    weak_seeds = (
        valley.centerline_seeds
        & (sal >= sal_thresh * 0.40)
        & (valley.integral_contrast >= cfg.min_integral_contrast * 0.50)
    )
    if np.any(strong_seeds):
        weak_dil = cv2.dilate(
            weak_seeds.astype(np.uint8), np.ones((3, 3), dtype=np.uint8)
        )
        _, cc_lbls = cv2.connectedComponents(weak_dil, connectivity=8)
        strong_lbls = np.unique(cc_lbls[strong_seeds])
        strong_lbls = strong_lbls[strong_lbls > 0]
        seed_mask = np.isin(cc_lbls, strong_lbls) & weak_seeds
    else:
        seed_mask = strong_seeds

    centerline_mask = link_crack_paths(
        seed_mask=seed_mask,
        valley=valley,
        max_link_gap=cfg.max_link_gap,
        max_mean_path_cost=cfg.max_mean_path_cost,
        min_path_pixels=cfg.min_path_pixels,
    )

    working_mask = fill_crack_width_to_edges(
        gray=gray,
        centerline_mask=centerline_mask,
        valley=valley,
        max_half_width=cfg.max_half_width,
        min_wall_rise=cfg.min_wall_rise,
    )
    if cfg.suppress_periodic_joints and np.any(working_mask):
        working_mask = suppress_periodic_grid_joints(working_mask)

    orig_h, orig_w = image.shape[:2]
    work_h, work_w = working_mask.shape[:2]
    if (orig_h, orig_w) != (work_h, work_w):
        final_mask = cv2.resize(
            working_mask, (orig_w, orig_h), interpolation=cv2.INTER_NEAREST
        )
    else:
        final_mask = working_mask.copy()

    sal_max = max(1.0, float(np.percentile(sal, 99.5)))
    sal_u8 = np.clip((sal / sal_max) * 255.0, 0, 255).astype(np.uint8)
    con_u8 = np.clip(valley.integral_contrast * 3.0, 0, 255).astype(np.uint8)

    return StegerDetectionResult(
        mask=final_mask,
        working_mask=working_mask,
        centerline_mask=centerline_mask,
        saliency_map=sal_u8,
        integral_contrast_map=con_u8,
        gray=gray,
        valley=valley,
    )


def predict(
    image: np.ndarray,
    config: Optional[StegerConfig] = None,
    color_space: ColorSpace = "BGR",
) -> np.ndarray:
    """Module Integration Contract: predict(image) -> binary segmentation_mask (0/255)."""
    return detect_cracks_steger(image, config=config, color_space=color_space).mask
