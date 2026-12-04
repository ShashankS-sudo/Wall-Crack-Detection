"""Pixel-to-millimetre spatial calibration utilities for CRACK VISION.

Supports:
  - Uncalibrated pixel measurements (mu = None -> px / px^2).
  - Paper default calibration (mu = 0.92 mm/px from Liu 2022, page 6).
  - Manual scale factor (mu in mm/px).
  - Two-point manual ruler calibration: mu = D_mm / sqrt((x1-x2)^2 + (y1-y2)^2).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping, Optional, Tuple, Union

PAPER_DEFAULT_MU_MM_PER_PX: float = 0.92


@dataclass
class CalibrationInfo:
    """Calibration parameters converting pixel measurements to millimetres."""

    mu_mm_per_px: Optional[float] = None
    mode: str = "uncalibrated"
    ruler_p1: Optional[Tuple[float, float]] = None
    ruler_p2: Optional[Tuple[float, float]] = None
    ruler_distance_mm: Optional[float] = None
    ruler_distance_px: Optional[float] = None

    @property
    def is_calibrated(self) -> bool:
        return self.mu_mm_per_px is not None and self.mu_mm_per_px > 0

    @property
    def scale(self) -> float:
        """Return mu (mm/px) when calibrated, or 1.0 when uncalibrated."""
        return float(self.mu_mm_per_px) if self.is_calibrated else 1.0

    @property
    def length_unit(self) -> str:
        return "mm" if self.is_calibrated else "px"

    @property
    def area_unit(self) -> str:
        return "mm^2" if self.is_calibrated else "px^2"


def uncalibrated() -> CalibrationInfo:
    """Return an uncalibrated pixel-only CalibrationInfo instance."""
    return CalibrationInfo(mu_mm_per_px=None, mode="uncalibrated")


def paper_default_calibration() -> CalibrationInfo:
    """Return the PDF dataset calibration (mu = 0.92 mm/px)."""
    return CalibrationInfo(
        mu_mm_per_px=PAPER_DEFAULT_MU_MM_PER_PX,
        mode="paper_default",
    )


def calibrate_from_scale(
    mu_mm_per_px: float, mode: str = "manual_scale"
) -> CalibrationInfo:
    """Create CalibrationInfo from a known mm-per-pixel scale factor."""
    mu = float(mu_mm_per_px)
    if mu <= 0:
        raise ValueError("Scale factor mu (mm/px) must be greater than 0.")
    return CalibrationInfo(mu_mm_per_px=mu, mode=mode)


def calibrate_from_ruler(
    p1: Tuple[float, float],
    p2: Tuple[float, float],
    real_distance_mm: float,
) -> CalibrationInfo:
    """Compute mu (mm/px) from two reference ruler points and known real distance."""
    dist_mm = float(real_distance_mm)
    if dist_mm <= 0:
        raise ValueError("Known ruler distance (mm) must be greater than 0.")

    dx = float(p1[0]) - float(p2[0])
    dy = float(p1[1]) - float(p2[1])
    dist_px = math.hypot(dx, dy)
    if dist_px <= 1e-6:
        raise ValueError("Ruler endpoints must not coincide (pixel distance is 0).")

    mu = dist_mm / dist_px
    return CalibrationInfo(
        mu_mm_per_px=mu,
        mode="ruler_points",
        ruler_p1=(float(p1[0]), float(p1[1])),
        ruler_p2=(float(p2[0]), float(p2[1])),
        ruler_distance_mm=dist_mm,
        ruler_distance_px=dist_px,
    )


CalibrationInput = Optional[Union[CalibrationInfo, float, int, Mapping[str, Any]]]


def resolve_calibration(calibration: CalibrationInput = None) -> CalibrationInfo:
    """Normalize flexible calibration inputs into a CalibrationInfo instance."""
    if calibration is None:
        return uncalibrated()
    if isinstance(calibration, CalibrationInfo):
        return calibration
    if isinstance(calibration, (int, float)):
        return calibrate_from_scale(float(calibration))
    if isinstance(calibration, Mapping):
        if "p1" in calibration and "p2" in calibration and "distance_mm" in calibration:
            return calibrate_from_ruler(
                calibration["p1"],
                calibration["p2"],
                calibration["distance_mm"],
            )
        if "mu_mm_per_px" in calibration and calibration["mu_mm_per_px"] is not None:
            return calibrate_from_scale(float(calibration["mu_mm_per_px"]))
        return uncalibrated()
    raise TypeError(f"Unsupported calibration type: {type(calibration).__name__}")
