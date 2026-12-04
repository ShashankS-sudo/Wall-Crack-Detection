"""Unit tests verifying PDF mathematical formulas (Eqs. 16-22) in measurement module."""

from __future__ import annotations

import math

import cv2
import numpy as np
import pytest

from measurement.calibration import (
    PAPER_DEFAULT_MU_MM_PER_PX,
    calibrate_from_ruler,
    calibrate_from_scale,
)
from measurement.crack_measurement import measure_cracks


def test_empty_mask_returns_zero_measurements():
    empty = np.zeros((120, 160), dtype=np.uint8)
    summary = measure_cracks(empty)
    assert summary.crack_count == 0
    assert summary.total_pixel_count_E == 0
    assert summary.total_length_px == 0.0
    assert summary.avg_width_px == 0.0
    assert summary.overall_mesh_area_px2 == 0.0
    assert summary.crack_rate_percent == 0.0


def test_horizontal_rectangle_exact_pdf_equations():
    # Create a known rectangle: 100 px long (x=20..119), 7 px wide (y=40..46)
    mask = np.zeros((100, 150), dtype=np.uint8)
    mask[40:47, 20:120] = 255

    mu = PAPER_DEFAULT_MU_MM_PER_PX  # 0.92 mm/px from PDF page 6
    summary = measure_cracks(mask, calibration=calibrate_from_scale(mu))

    assert summary.crack_count == 1
    region = summary.regions[0]
    assert region.crack_type == "linear"

    # Eq. (21): E = 100 * 7 = 700 pixels
    assert summary.total_pixel_count_E == 700
    assert region.pixel_count_E == 700

    # Eq. (19)-(20): Perpendicular width across 7-pixel rectangle should be ~7.0 px
    assert 6.0 <= region.min_width_px <= 8.0
    assert 6.0 <= region.max_width_px <= 8.0
    assert pytest.approx(region.avg_width_calibrated, rel=0.05) == 7.0 * mu

    # L = mu * l
    assert pytest.approx(summary.total_length_calibrated, rel=1e-6) == (
        mu * summary.total_skeleton_pixels_l
    )

    # Eq. (22): S = mu^2 * (X2 - X1) * (Y2 - Y1)
    expected_mesh_px2 = (119 - 20) * (46 - 40)
    assert region.mesh_area_px2 == expected_mesh_px2
    assert pytest.approx(region.mesh_area_calibrated, rel=1e-6) == (
        mu * mu * expected_mesh_px2
    )


def test_diagonal_crack_normal_width_eq19():
    mask = np.zeros((200, 200), dtype=np.uint8)
    # Rotated 45-deg rectangle of exact perpendicular width 9 px and length 140 px
    box = cv2.boxPoints(((100.0, 100.0), (140.0, 9.0), 45.0))
    cv2.fillPoly(mask, [np.int32(np.round(box))], 255)

    summary = measure_cracks(mask, calibration=None)
    assert summary.crack_count == 1
    region = summary.regions[0]
    assert 8.0 <= region.mean_sampled_width_px <= 10.5


def test_branched_network_crack_classification_and_mesh_area():
    mask = np.zeros((200, 200), dtype=np.uint8)
    cv2.line(mask, (20, 100), (180, 100), 255, thickness=5)
    cv2.line(mask, (100, 20), (100, 180), 255, thickness=5)

    summary = measure_cracks(mask, calibration=0.5)
    assert summary.crack_count == 1
    region = summary.regions[0]
    assert region.crack_type == "network"
    assert region.junction_count >= 1
    # Bounding box spans x in [18..182], y in [18..182] -> ~164 x 164
    assert region.mesh_area_px2 > 25000
    assert pytest.approx(region.mesh_area_calibrated, rel=1e-6) == (
        0.25 * region.mesh_area_px2
    )


def test_ruler_calibration_computation():
    cal = calibrate_from_ruler((10, 20), (210, 20), real_distance_mm=50.0)
    assert cal.is_calibrated
    assert pytest.approx(cal.ruler_distance_px, rel=1e-6) == 200.0
    assert pytest.approx(cal.scale, rel=1e-6) == 0.25
    assert cal.length_unit == "mm"
    assert cal.area_unit == "mm^2"

    with pytest.raises(ValueError):
        calibrate_from_ruler((10, 10), (10, 10), real_distance_mm=50.0)
