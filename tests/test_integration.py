"""End-to-end integration tests for CRACK VISION (no AI/ML)."""

from __future__ import annotations

import numpy as np

from app.report_generator import (
    build_regions_dataframe,
    encode_image_png,
    generate_csv_report,
)
from app.results import create_highlighted_overlay
from app.ui import generate_demo_image
from image_processing.crack_detector import get_surface_preset, predict
from measurement.calibration import calibrate_from_ruler
from measurement.crack_measurement import measure_cracks


def test_end_to_end_road_crack_with_ruler_and_csv_export():
    img = generate_demo_image("Asphalt Road Crack + Reference Ruler")
    cfg = get_surface_preset("Road / Asphalt")
    mask = predict(img, config=cfg, color_space="RGB")

    # 200 px reference bar = 100 mm -> mu = 0.5 mm/px
    cal = calibrate_from_ruler((40, 432), (240, 432), real_distance_mm=100.0)
    summary = measure_cracks(mask, calibration=cal)

    assert summary.crack_count >= 1
    assert summary.total_length_calibrated > 100.0
    assert summary.calibration.length_unit == "mm"

    overlay = create_highlighted_overlay(img, mask, summary=summary)
    assert overlay.shape == img.shape
    assert overlay.dtype == np.uint8

    df = build_regions_dataframe(summary)
    assert len(df) == summary.crack_count
    assert "length_mm" in df.columns

    csv_str = generate_csv_report(summary, image_name="asphalt_demo.png")
    assert "CRACK VISION - Overall Summary" in csv_str
    assert "asphalt_demo.png" in csv_str

    png_bytes = encode_image_png(overlay)
    assert png_bytes[:8] == b"\x89PNG\r\n\x1a\n"
