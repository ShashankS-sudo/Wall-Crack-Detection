"""CSV and image report generation utilities for CRACK VISION."""

from __future__ import annotations

import io
from datetime import datetime
from typing import Dict, List

import numpy as np
import pandas as pd
from PIL import Image

from measurement.crack_measurement import CrackMeasurementSummary


def build_regions_dataframe(summary: CrackMeasurementSummary) -> pd.DataFrame:
    """Create a per-crack measurement DataFrame."""
    unit = summary.calibration.length_unit
    area_unit = summary.calibration.area_unit

    rows: List[Dict[str, object]] = []
    for r in summary.regions:
        rows.append(
            {
                "crack_id": r.crack_id,
                "crack_type": r.crack_type,
                "severity_band": r.severity_band,
                "development_risk_score": r.development_risk_score,
                "development_risk_level": r.development_risk_level,
                "pixel_count_E": r.pixel_count_E,
                "skeleton_pixels_l": r.skeleton_pixels_l,
                "skeleton_iterations_K": r.skeleton_iterations_K,
                f"length_{unit}": round(r.length_calibrated, 3),
                f"euclidean_length_{unit}": round(r.euclidean_length_calibrated, 3),
                f"min_width_{unit}": round(r.min_width_calibrated, 3),
                f"max_width_{unit}": round(r.max_width_calibrated, 3),
                f"avg_width_{unit}": round(r.avg_width_calibrated, 3),
                f"mean_normal_width_{unit}": round(r.mean_sampled_width_calibrated, 3),
                f"actual_area_{area_unit}": round(r.actual_area_calibrated, 3),
                f"mesh_area_{area_unit}": round(r.mesh_area_calibrated, 3),
                "bbox_X1": r.bbox_X1,
                "bbox_Y1": r.bbox_Y1,
                "bbox_X2": r.bbox_X2,
                "bbox_Y2": r.bbox_Y2,
                "junction_count": r.junction_count,
                "width_sample_count": len(r.width_samples),
            }
        )

    if not rows:
        return pd.DataFrame(
            columns=[
                "crack_id",
                "crack_type",
                "severity_band",
                "development_risk_score",
                "development_risk_level",
                "pixel_count_E",
                "skeleton_pixels_l",
                "skeleton_iterations_K",
                f"length_{unit}",
                f"euclidean_length_{unit}",
                f"min_width_{unit}",
                f"max_width_{unit}",
                f"avg_width_{unit}",
                f"mean_normal_width_{unit}",
                f"actual_area_{area_unit}",
                f"mesh_area_{area_unit}",
                "bbox_X1",
                "bbox_Y1",
                "bbox_X2",
                "bbox_Y2",
                "junction_count",
                "width_sample_count",
            ]
        )

    return pd.DataFrame(rows)


def build_summary_dataframe(
    summary: CrackMeasurementSummary, image_name: str = "image"
) -> pd.DataFrame:
    """Create a one-row global summary DataFrame."""
    unit = summary.calibration.length_unit
    area_unit = summary.calibration.area_unit
    x1, x2, y1, y2 = summary.overall_bbox
    return pd.DataFrame(
        [
            {
                "timestamp": datetime.now().isoformat(timespec="seconds"),
                "image_name": image_name,
                "image_width_px": summary.image_shape[1],
                "image_height_px": summary.image_shape[0],
                "calibration_mode": summary.calibration.mode,
                "mu_mm_per_px": round(summary.calibration.scale, 6),
                "unit": unit,
                "crack_count": summary.crack_count,
                "total_pixel_count_E": summary.total_pixel_count_E,
                "total_skeleton_pixels_l": summary.total_skeleton_pixels_l,
                "skeleton_iterations_K": summary.skeleton_iterations_K,
                f"total_length_{unit}": round(summary.total_length_calibrated, 3),
                f"total_euclidean_length_{unit}": round(
                    summary.total_euclidean_length_calibrated, 3
                ),
                f"min_width_{unit}": round(summary.min_width_calibrated, 3),
                f"max_width_{unit}": round(summary.max_width_calibrated, 3),
                f"avg_width_{unit}": round(summary.avg_width_calibrated, 3),
                f"total_actual_area_{area_unit}": round(
                    summary.total_actual_area_calibrated, 3
                ),
                f"overall_mesh_area_{area_unit}": round(
                    summary.overall_mesh_area_calibrated, 3
                ),
                "crack_rate_percent": round(summary.crack_rate_percent, 4),
                "overall_severity_band": summary.overall_severity_band,
                "development_risk_score": round(summary.development_risk_score, 1),
                "development_risk_level": summary.development_risk_level,
                "overall_bbox": f"({x1},{y1})-({x2},{y2})",
            }
        ]
    )


def generate_csv_report(
    summary: CrackMeasurementSummary, image_name: str = "image"
) -> str:
    """Generate a complete CSV report combining summary metrics and per-crack rows."""
    summary_df = build_summary_dataframe(summary, image_name=image_name)
    regions_df = build_regions_dataframe(summary)

    buf = io.StringIO()
    buf.write("# CRACK VISION - Overall Summary\n")
    summary_df.to_csv(buf, index=False)
    buf.write("\n# CRACK VISION - Individual Crack Regions\n")
    regions_df.to_csv(buf, index=False)
    return buf.getvalue()


def encode_image_png(image: np.ndarray) -> bytes:
    """Encode an RGB or grayscale uint8 numpy array to PNG bytes."""
    if image.ndim == 2:
        pil_img = Image.fromarray(image.astype(np.uint8), mode="L")
    else:
        pil_img = Image.fromarray(image.astype(np.uint8), mode="RGB")
    out = io.BytesIO()
    pil_img.save(out, format="PNG")
    return out.getvalue()
