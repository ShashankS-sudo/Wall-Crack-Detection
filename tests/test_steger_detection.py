"""Unit and integration tests for the Steger + Bounded Minimal-Path detector."""

from __future__ import annotations

import cv2
import numpy as np

from app.ui import generate_demo_image
from measurement.crack_measurement import measure_cracks
from steger_detection import (
    compute_integral_local_contrast,
    detect_cracks_steger,
    get_steger_preset,
    predict,
)


def test_integral_local_contrast_highlights_dark_valley():
    img = np.full((120, 160), 180, dtype=np.uint8)
    img[60:64, 20:140] = 60
    darkness, _, _ = compute_integral_local_contrast(img, window_size=31)
    assert darkness[62, 80] > 95.0
    assert darkness[10, 10] < 1.0


def test_steger_detects_cracks_and_rejects_shadow_stain_demo():
    concrete = generate_demo_image("Concrete Linear Crack")
    branched = generate_demo_image("Branched Network Crack")
    thin = generate_demo_image("Thin Hairline Plaster Crack")
    shadow = generate_demo_image("Shadow & Stain Only (Negative Sample)")

    m_con = predict(concrete, get_steger_preset("Concrete"), color_space="RGB")
    m_bra = predict(branched, get_steger_preset("General"), color_space="RGB")
    m_thn = predict(thin, get_steger_preset("Building Wall / Plaster"), color_space="RGB")
    m_shd = predict(shadow, get_steger_preset("Concrete"), color_space="RGB")

    assert np.count_nonzero(m_con) > 1000
    assert np.count_nonzero(m_bra) > 1500
    assert np.count_nonzero(m_thn) > 400
    assert np.count_nonzero(m_shd) == 0


def test_steger_rejects_sharp_step_edge_and_curved_relief_shadow():
    # 1) Pure sharp step edge
    step_img = np.full((300, 400, 3), 185, dtype=np.uint8)
    step_img[:, 200:] = 95
    m_step = predict(step_img, get_steger_preset("Building Wall / Plaster"), "RGB")
    assert np.count_nonzero(m_step) == 0

    # 2) Curved arch relief shadow crossed by a sharp horizontal crack
    rng = np.random.default_rng(11)
    h, w = 480, 640
    wall = rng.normal(175, 4, (h, w)).astype(np.float32)
    yy, xx = np.mgrid[0:h, 0:w]
    arch_dist = np.abs(np.hypot(xx - 320, yy - 260) - 160.0)
    wall -= 55.0 * np.exp(-(arch_dist**2) / (2 * 6.5**2))
    rgb = cv2.cvtColor(np.clip(wall, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2RGB)
    cv2.line(rgb, (20, 240), (620, 240), (45, 45, 45), thickness=3, lineType=cv2.LINE_AA)

    m_arch = predict(rgb, get_steger_preset("Building Wall / Plaster"), "RGB")
    crack_band = np.count_nonzero(m_arch[225:255, :])
    arch_outside = np.count_nonzero(m_arch[:215, :]) + np.count_nonzero(m_arch[265:, :])
    assert crack_band > 1000
    assert arch_outside == 0


def test_steger_edge_fill_preserves_width_for_pdf_measurements():
    img = np.full((240, 320, 3), 190, dtype=np.uint8)
    cv2.line(img, (30, 120), (290, 120), (30, 30, 30), thickness=6, lineType=cv2.LINE_AA)

    res = detect_cracks_steger(img, get_steger_preset("General"), color_space="RGB")
    summary = measure_cracks(res.mask, calibration=None)

    assert summary.crack_count == 1
    assert 4.0 <= summary.avg_width_px <= 8.5
    assert summary.total_length_px > 200.0


def test_steger_detects_wide_spalled_crack_and_rejects_dark_slab_edge():
    """Simulate a wide concrete crack (18px) crossing near a dark asphalt slab edge."""
    rng = np.random.default_rng(21)
    h, w = 420, 640
    wall = rng.normal(172, 6, (h, w)).astype(np.float32)
    # Dark slab / asphalt edge on the far right (step edge)
    wall[:, 540:] = rng.normal(60, 5, (h, w - 540)).astype(np.float32)
    rgb = cv2.cvtColor(np.clip(wall, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2RGB)

    # Wide spalled crack across the concrete slab
    cv2.line(rgb, (20, 210), (535, 210), (65, 65, 65), thickness=18, lineType=cv2.LINE_AA)

    res = detect_cracks_steger(rgb, get_steger_preset("Concrete"), color_space="RGB")
    crack_band = np.count_nonzero(res.mask[185:235, :535])
    # Step edge away from the crack should not be flagged
    step_edge_outside = np.count_nonzero(res.mask[:170, 520:560]) + np.count_nonzero(
        res.mask[250:, 520:560]
    )
    assert crack_band > 4000
    assert step_edge_outside == 0


def test_steger_links_t_junction_branch():
    img = np.full((260, 320, 3), 185, dtype=np.uint8)
    # Main horizontal crack
    cv2.line(img, (25, 140), (295, 140), (35, 35, 35), thickness=4, lineType=cv2.LINE_AA)
    # Vertical branch stopping 12 px short of main trunk with faint precursor bridge
    cv2.line(img, (160, 30), (160, 128), (35, 35, 35), thickness=4, lineType=cv2.LINE_AA)
    cv2.line(img, (160, 128), (160, 140), (155, 155, 155), thickness=2, lineType=cv2.LINE_AA)

    res = detect_cracks_steger(img, get_steger_preset("Concrete"), color_space="RGB")
    num_labels, _ = cv2.connectedComponents(res.mask, connectivity=8)
    assert num_labels == 2  # Linked into 1 connected network crack
