"""Traditional Digital Image Processing package for CRACK VISION."""

from image_processing.preprocessing import (
    PreprocessingConfig,
    PreprocessedResult,
    resize_image,
    to_grayscale,
    normalize_illumination,
    reduce_noise,
    enhance_contrast,
    preprocess_image,
)
from image_processing.postprocessing import (
    SkeletonResult,
    bridge_crack_gaps,
    morphological_refine,
    morphological_skeleton_lantuejoul,
    extract_skeleton,
    extract_contours,
)
from image_processing.crack_detector import (
    DetectorConfig,
    DetectionResult,
    get_surface_preset,
    detect_cracks_detailed,
    predict,
)

__all__ = [
    "PreprocessingConfig",
    "PreprocessedResult",
    "resize_image",
    "to_grayscale",
    "normalize_illumination",
    "reduce_noise",
    "enhance_contrast",
    "preprocess_image",
    "SkeletonResult",
    "bridge_crack_gaps",
    "morphological_refine",
    "morphological_skeleton_lantuejoul",
    "extract_skeleton",
    "extract_contours",
    "DetectorConfig",
    "DetectionResult",
    "get_surface_preset",
    "detect_cracks_detailed",
    "predict",
]
