"""Tests for Part B: potential crack development, propagation, risk scoring, and T1->T2 growth."""

from __future__ import annotations

import cv2
import numpy as np

from analysis import (
    analyze_crack_propagation,
    analyze_incipient_damage,
    compare_temporal_inspections,
    compute_structure_tensor_coherence,
)
from app.results import create_potential_development_overlay
from app.ui import generate_demo_image, generate_temporal_followup_demo
from image_processing.crack_detector import get_surface_preset, predict
from measurement.crack_measurement import (
    classify_width_severity,
    enrich_development_risk,
    measure_cracks,
)


def test_structure_tensor_and_incipient_proto_crack_detection():
    rng = np.random.default_rng(17)
    h, w = 260, 360
    wall = rng.normal(190, 3, (h, w)).clip(0, 255).astype(np.uint8)
    # Draw a faint sub-threshold micro-fissure (below full crack contrast, e.g. ~26 gray drop)
    cv2.line(wall, (40, 120), (280, 145), 162, thickness=2, lineType=cv2.LINE_AA)

    coh, _, _ = compute_structure_tensor_coherence(wall)
    assert float(np.mean(coh[122:135, 100:220])) > float(np.mean(coh[20:60, 20:100]))

    empty_mask = np.zeros((h, w), dtype=np.uint8)
    res = analyze_incipient_damage(wall, confirmed_mask=empty_mask)
    assert res.proto_crack_pixel_count > 60
    assert np.count_nonzero(res.proto_crack_mask[110:155, 40:280]) > 60
    # Flat clean corners should remain untouched
    assert np.count_nonzero(res.proto_crack_mask[:60, :120]) == 0


def test_incipient_spalling_halo_detected_around_damaged_crack():
    rng = np.random.default_rng(9)
    h, w = 240, 320
    wall = rng.normal(190, 3, (h, w)).clip(0, 255).astype(np.uint8)
    mask = np.zeros((h, w), dtype=np.uint8)
    # Confirmed crack
    cv2.line(wall, (40, 120), (280, 120), 40, thickness=5)
    cv2.line(mask, (40, 120), (280, 120), 255, thickness=5)
    # Rough micro-fissured spalling collar around the crack lip
    for x in range(60, 250, 10):
        cv2.line(wall, (x, 110), (x + 6, 116), 140, thickness=1)
        cv2.line(wall, (x, 125), (x + 5, 132), 140, thickness=1)

    res = analyze_incipient_damage(wall, confirmed_mask=mask)
    assert res.spalling_halo_ratio > 0.01
    assert np.count_nonzero(res.spalling_halo_mask[102:138, 50:260]) > 20


def test_propagation_trajectory_and_coalescence_alert():
    img = generate_demo_image("Incipient Pre-Crack & Coalescing Tips")
    cfg = get_surface_preset("Concrete")
    mask = predict(img, config=cfg, color_space="RGB")
    summary = measure_cracks(mask)

    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    inc = analyze_incipient_damage(gray, confirmed_mask=mask)
    prop = analyze_crack_propagation(
        crack_mask=mask,
        skeleton_mask=summary.skeleton_mask,
        precursor_heatmap=inc.proto_crack_heatmap,
        labels_map=summary.labels_map,
    )

    assert prop.tip_count >= 2
    assert len(prop.trajectories) >= 1
    assert len(prop.coalescence_alerts) >= 1

    overlay = create_potential_development_overlay(img, mask, inc, prop)
    assert overlay.shape == img.shape
    assert overlay.dtype == np.uint8


def test_severity_bands_and_development_risk_scoring():
    assert classify_width_severity(0.15, is_calibrated=True) == "Hairline"
    assert classify_width_severity(0.30, is_calibrated=True) == "Fine"
    assert classify_width_severity(0.75, is_calibrated=True) == "Moderate"
    assert classify_width_severity(1.40, is_calibrated=True) == "Severe"

    # High-severity network crack vs minor thin hairline
    net_mask = np.zeros((220, 260), dtype=np.uint8)
    cv2.line(net_mask, (20, 110), (240, 110), 255, thickness=14)
    cv2.line(net_mask, (130, 20), (130, 200), 255, thickness=12)
    net_sum = measure_cracks(net_mask, calibration=0.2)

    thin_mask = np.zeros((220, 260), dtype=np.uint8)
    thin_mask[110:112, 40:140] = 255  # 2 px wide * 0.08 = 0.16 mm (< 0.2 mm Hairline)
    thin_sum = measure_cracks(thin_mask, calibration=0.08)

    enrich_development_risk(net_sum)
    enrich_development_risk(thin_sum)
    assert net_sum.development_risk_score > thin_sum.development_risk_score
    assert net_sum.overall_severity_band == "Severe"
    assert thin_sum.overall_severity_band == "Hairline"


def test_temporal_growth_comparison_with_shifted_followup():
    t1_rgb = generate_demo_image("Concrete Linear Crack")
    # Add rich corner fiducial texture so AKAZE/ORB homography locks onto the shifted T2 frame
    rng = np.random.default_rng(77)
    for _ in range(35):
        cx = int(rng.integers(20, 620))
        cy = int(rng.integers(20, 460))
        if abs(cy - (120 + (cx - 60) * 0.42)) > 45:
            cv2.circle(t1_rgb, (cx, cy), int(rng.integers(3, 7)), (110, 110, 110), -1)

    t2_rgb = generate_temporal_followup_demo(t1_rgb)
    cfg = get_surface_preset("Concrete")
    m1 = predict(t1_rgb, config=cfg, color_space="RGB")
    m2 = predict(t2_rgb, config=cfg, color_space="RGB")

    growth = compare_temporal_inspections(
        baseline_rgb=t1_rgb,
        followup_rgb=t2_rgb,
        baseline_mask=m1,
        followup_mask=m2,
        calibration=0.5,
        color_space="RGB",
    )

    assert growth.new_crack_pixels > 200
    assert growth.delta_length_calibrated > 10.0
    assert growth.growth_percent_area > 5.0
    assert growth.growth_overlay_rgb.shape == t1_rgb.shape
