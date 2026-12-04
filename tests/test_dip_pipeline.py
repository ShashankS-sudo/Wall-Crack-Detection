"""Tests for traditional DIP preprocessing, multiscale detection, and skeletonization."""

from __future__ import annotations

import numpy as np
import pytest

from app.ui import generate_demo_image
from image_processing.crack_detector import DetectorConfig, get_surface_preset, predict
from image_processing.postprocessing import (
    extract_contours,
    extract_skeleton,
    morphological_refine,
    morphological_skeleton_lantuejoul,
)
from image_processing.preprocessing import PreprocessingConfig, preprocess_image


def test_preprocessing_outputs_expected_shapes():
    img = np.full((1600, 1200, 3), 180, dtype=np.uint8)
    cfg = PreprocessingConfig(max_dimension=800)
    res = preprocess_image(img, config=cfg, color_space="RGB")
    assert res.resized.shape == (800, 600, 3)
    assert res.gray.shape == (800, 600)
    assert res.enhanced.shape == (800, 600)
    assert res.enhanced.dtype == np.uint8
    assert pytest.approx(res.scale_factor, rel=1e-3) == 0.5


def test_lantuejoul_skeleton_equations_16_to_18():
    # Horizontal rectangle 9 px thick, 80 px long
    mask = np.zeros((40, 100), dtype=np.uint8)
    mask[15:24, 10:90] = 255
    skel, K = morphological_skeleton_lantuejoul(mask, kernel_shape="cross", kernel_size=3)
    assert K >= 3
    assert np.count_nonzero(skel) > 0
    assert set(np.unique(skel)).issubset({0, 255})


def test_extract_skeleton_preserves_one_pixel_hairline():
    mask = np.zeros((50, 100), dtype=np.uint8)
    mask[25, 10:90] = 255  # 1-pixel thin crack
    res = extract_skeleton(mask, method="lantuejoul")
    assert res.skeleton_pixel_count == 80


def test_morphological_refine_removes_small_noise_and_round_stain():
    mask = np.zeros((200, 200), dtype=np.uint8)
    # Tiny noise speck (area = 4)
    mask[10:12, 10:12] = 255
    # Large circular stain (radius = 20, area ~ 1256, high solidity, low elongation)
    yy, xx = np.ogrid[:200, :200]
    mask[(xx - 60) ** 2 + (yy - 60) ** 2 <= 20**2] = 255
    # Genuine elongated crack (length 120, width 4)
    mask[140:144, 40:160] = 255

    refined = morphological_refine(mask, min_area=20, filter_round_blobs=True)
    contours = extract_contours(refined)
    assert len(contours) == 1
    assert np.count_nonzero(refined[140:144, 40:160]) > 400
    assert np.count_nonzero(refined[40:80, 40:80]) == 0


def test_predict_detects_synthetic_linear_and_suppresses_shadow():
    crack_img = generate_demo_image("Concrete Linear Crack")
    shadow_img = generate_demo_image("Shadow & Stain Only (Negative Sample)")

    cfg = get_surface_preset("Concrete")
    crack_mask = predict(crack_img, config=cfg, color_space="RGB")
    shadow_mask = predict(shadow_img, config=cfg, color_space="RGB")

    assert crack_mask.shape == crack_img.shape[:2]
    assert set(np.unique(crack_mask)).issubset({0, 255})
    assert np.count_nonzero(crack_mask) > 500
    assert np.count_nonzero(shadow_mask) == 0


def test_predict_detects_thin_hairline_crack():
    thin_img = generate_demo_image("Thin Hairline Plaster Crack")
    cfg = get_surface_preset("Building Wall / Plaster")
    mask = predict(thin_img, config=cfg, color_space="RGB")
    assert np.count_nonzero(mask) > 200
