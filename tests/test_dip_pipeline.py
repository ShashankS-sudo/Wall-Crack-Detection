"""Tests for traditional DIP preprocessing, multiscale detection, and skeletonization."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from app.ui import generate_demo_image
from image_processing.crack_detector import DetectorConfig, get_surface_preset, predict
from image_processing.postprocessing import (
    bridge_crack_gaps,
    extract_contours,
    extract_skeleton,
    morphological_refine,
    morphological_skeleton_lantuejoul,
    prune_skeleton_spurs,
    suppress_periodic_grid_joints,
)
from image_processing.preprocessing import (
    PreprocessingConfig,
    compute_chromatic_stain_gate,
    preprocess_image,
)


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


def test_predict_rejects_curved_relief_shadow_crossing_crack():
    """Simulate a wall relief arch shadow crossed by a sharp horizontal crack."""
    rng = np.random.default_rng(7)
    h, w = 480, 640
    wall = rng.normal(175, 4, (h, w)).astype(np.float32)

    # Smooth curved arch shadow (penumbra ~16 px wide, ~55 gray levels deep)
    yy, xx = np.mgrid[0:h, 0:w]
    arch_dist = np.abs(np.hypot(xx - 320, yy - 260) - 160.0)
    shadow = 55.0 * np.exp(-(arch_dist**2) / (2 * 6.5**2))
    wall -= shadow
    wall_u8 = np.clip(wall, 0, 255).astype(np.uint8)
    rgb = cv2.cvtColor(wall_u8, cv2.COLOR_GRAY2RGB)

    # Sharp horizontal crack crossing the arch shadow
    cv2.line(rgb, (20, 240), (620, 240), (45, 45, 45), thickness=3, lineType=cv2.LINE_AA)

    cfg = get_surface_preset("Building Wall / Plaster")
    mask = predict(rgb, config=cfg, color_space="RGB")

    crack_band = np.count_nonzero(mask[225:255, :])
    arch_outside = np.count_nonzero(mask[:215, :]) + np.count_nonzero(mask[265:, :])
    assert crack_band > 1000
    assert arch_outside == 0


def test_predict_rejects_sharp_step_edge_via_bilateral_symmetry():
    """Step-edges (bright one side, dark the other) should be rejected as non-cracks."""
    img = np.full((300, 400, 3), 185, dtype=np.uint8)
    # Sharp lighting step edge down the middle (not a two-walled crack valley)
    img[:, 200:] = 105
    cfg = get_surface_preset("Building Wall / Plaster")
    mask = predict(img, config=cfg, color_space="RGB")
    assert np.count_nonzero(mask) == 0


def test_bridge_crack_gaps_connects_collinear_but_not_parallel():
    mask = np.zeros((160, 220), dtype=np.uint8)
    # Collinear horizontal crack split by a 10 px gap
    cv2.line(mask, (20, 50), (95, 50), 255, thickness=3)
    cv2.line(mask, (105, 50), (190, 50), 255, thickness=3)
    # Separate parallel horizontal crack 35 px below (should NOT merge with top)
    cv2.line(mask, (20, 85), (190, 85), 255, thickness=3)

    bridged = bridge_crack_gaps(mask, max_gap=20)
    num_labels, _ = cv2.connectedComponents(bridged, connectivity=8)
    # 2 foreground components (top merged into 1, bottom stays 1) + background = 3
    assert num_labels == 3
    assert np.count_nonzero(bridged[48:53, 96:105]) > 0


def test_bridge_crack_gaps_connects_t_junction():
    mask = np.zeros((200, 220), dtype=np.uint8)
    # Main horizontal trunk
    cv2.line(mask, (20, 100), (200, 100), 255, thickness=3)
    # Vertical branch stopping 10 px short of the horizontal trunk (T-junction)
    cv2.line(mask, (110, 20), (110, 90), 255, thickness=3)

    bridged = bridge_crack_gaps(mask, max_gap=18)
    num_labels, _ = cv2.connectedComponents(bridged, connectivity=8)
    assert num_labels == 2  # Merged into a single connected crack network


def test_chromatic_stain_veto_suppresses_rust_streak_vs_neutral_crack():
    rng = np.random.default_rng(13)
    h, w = 260, 360
    wall = rng.normal(185, 4, (h, w, 3)).clip(0, 255).astype(np.uint8)
    # Orange-rust stain streak (high chroma excursion, dark luma)
    cv2.line(wall, (30, 65), (320, 65), (185, 115, 55), thickness=5, lineType=cv2.LINE_AA)
    # Genuine neutral dark crack
    cv2.line(wall, (30, 190), (320, 190), (40, 40, 40), thickness=4, lineType=cv2.LINE_AA)

    gate = compute_chromatic_stain_gate(wall, color_space="RGB")
    assert float(np.mean(gate[63:68, 60:280])) < 0.65
    assert float(np.mean(gate[188:193, 60:280])) > 0.95

    mask = predict(wall, config=get_surface_preset("Concrete"), color_space="RGB")
    assert np.count_nonzero(mask[55:75, :]) == 0
    assert np.count_nonzero(mask[180:200, :]) > 700


def test_periodic_mortar_grid_suppression_keeps_diagonal_crack():
    mask = np.zeros((240, 320), dtype=np.uint8)
    # 4 evenly-spaced horizontal mortar joints
    for y in (40, 90, 140, 190):
        cv2.line(mask, (0, y), (319, y), 255, thickness=3)
    # Diagonal structural crack crossing the mortar joints
    cv2.line(mask, (30, 20), (280, 220), 255, thickness=4)

    cleaned = suppress_periodic_grid_joints(mask)
    # Periodic horizontal mortar rows removed outside the diagonal crack
    assert np.count_nonzero(cleaned[38:43, 220:300]) == 0
    assert np.count_nonzero(cleaned[138:143, 10:80]) == 0
    # Diagonal crack remains intact between mortar lines
    assert np.count_nonzero(cleaned[60:80, :]) > 40


def test_retinex_preprocessing_preserves_crack_under_harsh_shadow():
    rng = np.random.default_rng(5)
    h, w = 240, 320
    xx = np.linspace(0.35, 1.0, w, dtype=np.float32)[None, :]
    img = np.clip(rng.normal(200, 4, (h, w)) * xx, 0, 255).astype(np.uint8)
    rgb = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    cv2.line(rgb, (20, 120), (300, 120), (25, 25, 25), thickness=4, lineType=cv2.LINE_AA)

    cfg = PreprocessingConfig(normalize_illumination=True, illumination_method="retinex")
    res = preprocess_image(rgb, config=cfg, color_space="RGB")
    assert res.illumination_corrected.shape == (h, w)
    # Left dark side & right bright side background levels should be balanced
    assert abs(float(np.median(res.illumination_corrected[:, :60])) - float(np.median(res.illumination_corrected[:, 250:]))) < 25.0


def test_prune_skeleton_spurs_removes_short_twigs():
    skel = np.zeros((60, 120), dtype=np.uint8)
    skel[30, 10:110] = 255
    skel[28:30, 55] = 255  # 2-pixel spur attached to main line
    pruned = prune_skeleton_spurs(skel, max_spur_length=4)
    assert np.count_nonzero(pruned[28:30, 55]) == 0
    assert np.count_nonzero(pruned[30, 10:110]) == 100
