"""Brief major-crack status and potential crack development summary generator.

Selects ONLY the single largest / major confirmed crack for current status
reporting, while summarizing potential crack development signals (incipient
proto-cracks, crazing density, spalling collars, tip propagation trajectories,
and inter-crack coalescence hazards).

Pure deterministic logic — zero AI/ML dependencies.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional

from measurement.crack_measurement import CrackMeasurementSummary, CrackRegionMetrics


@dataclass
class MajorCrackBrief:
    """Concise structured briefing covering only the major crack + potential development."""

    has_confirmed_crack: bool
    major_crack_id: Optional[int]
    major_crack_type: Optional[str]
    major_severity_band: str
    major_risk_level: str
    major_risk_score: float
    major_length_calibrated: float
    major_avg_width_calibrated: float
    major_max_width_calibrated: float
    major_area_calibrated: float
    major_junction_count: int
    unit: str
    area_unit: str
    current_status_summary: str
    potential_development_summary: str
    recommended_action: str
    incipient_signals: Dict[str, Any]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def select_major_crack(summary: CrackMeasurementSummary) -> Optional[CrackRegionMetrics]:
    """Select the single biggest / major crack region by area, width, and length."""
    if not summary.regions:
        return None
    return max(
        summary.regions,
        key=lambda r: (
            r.pixel_count_E,
            r.max_width_px,
            r.euclidean_length_px,
            r.development_risk_score,
        ),
    )


def build_major_crack_summary(
    summary: CrackMeasurementSummary,
    incipient_res: Any = None,
    propagation_res: Any = None,
) -> MajorCrackBrief:
    """Generate a concise human-readable briefing focused on the major crack & potential growth."""
    unit = summary.calibration.length_unit
    area_unit = summary.calibration.area_unit
    major = select_major_crack(summary)

    proto_px = int(getattr(incipient_res, "proto_crack_pixel_count", 0)) if incipient_res is not None else 0
    crazing_pct = float(getattr(incipient_res, "crazing_zone_percent", 0.0)) if incipient_res is not None else 0.0
    spalling_ratio = float(getattr(incipient_res, "spalling_halo_ratio", 0.0)) if incipient_res is not None else 0.0

    all_trajs: List[Any] = list(getattr(propagation_res, "trajectories", [])) if propagation_res is not None else []
    all_alerts: List[Any] = list(getattr(propagation_res, "coalescence_alerts", [])) if propagation_res is not None else []

    if major is None:
        current_text = (
            "No confirmed structural wall crack was detected on the inspected surface. "
            "Surface shadows, lighting gradients, and non-linear stains were suppressed."
        )
        if proto_px > 0 or crazing_pct >= 1.5:
            dev_text = (
                f"Early surface stress indicators were detected: {proto_px:,} incipient proto-crack "
                f"pixels and {crazing_pct:.1f}% surface crazing coverage. Although no full fracture "
                "has opened yet, these faint micro-fissures indicate potential crack initiation zones."
            )
            action = "Log a baseline photo and re-inspect the flagged precursor zones within 30–60 days."
        else:
            dev_text = (
                "No incipient proto-crack hairlines, crazing clusters, or active fracture precursors "
                "were detected across the inspected wall area."
            )
            action = "No remedial intervention required; continue routine scheduled surface inspections."

        return MajorCrackBrief(
            has_confirmed_crack=False,
            major_crack_id=None,
            major_crack_type=None,
            major_severity_band="None",
            major_risk_level=summary.development_risk_level,
            major_risk_score=float(summary.development_risk_score),
            major_length_calibrated=0.0,
            major_avg_width_calibrated=0.0,
            major_max_width_calibrated=0.0,
            major_area_calibrated=0.0,
            major_junction_count=0,
            unit=unit,
            area_unit=area_unit,
            current_status_summary=current_text,
            potential_development_summary=dev_text,
            recommended_action=action,
            incipient_signals={
                "proto_crack_pixels": proto_px,
                "crazing_zone_percent": round(crazing_pct, 2),
                "spalling_halo_percent": round(spalling_ratio * 100.0, 2),
                "active_tip_trajectories": 0,
                "coalescence_alerts": 0,
            },
        )

    # Filter trajectories and coalescence alerts specifically involving the major crack
    major_trajs = [t for t in all_trajs if getattr(t, "crack_id", None) == major.crack_id]
    major_alerts = [
        a
        for a in all_alerts
        if getattr(a, "crack_id_a", None) == major.crack_id
        or getattr(a, "crack_id_b", None) == major.crack_id
    ]

    topology_desc = (
        f"branched network crack with {major.junction_count} junction"
        f"{'s' if major.junction_count != 1 else ''}"
        if major.crack_type == "network"
        else "continuous linear crack"
    )
    current_text = (
        f"Major Crack #{major.crack_id} is a {major.severity_band.lower()}-severity {topology_desc} "
        f"spanning {major.euclidean_length_calibrated:.1f} {unit} in arc length with a maximum "
        f"opening width of {major.max_width_calibrated:.2f} {unit} (average {major.avg_width_calibrated:.2f} {unit}) "
        f"and a pixel footprint of {major.actual_area_calibrated:.1f} {area_unit}. "
        f"Its current development risk is rated {major.development_risk_level} "
        f"({major.development_risk_score:.0f}/100)."
    )

    dev_clauses: List[str] = []
    if major_alerts:
        top_alert = max(major_alerts, key=lambda a: a.risk_score)
        other_id = (
            top_alert.crack_id_b
            if top_alert.crack_id_a == major.crack_id
            else top_alert.crack_id_a
        )
        gap_cal = top_alert.gap_px * summary.calibration.scale
        dev_clauses.append(
            f"Coalescence hazard detected: Crack #{major.crack_id} is aligned toward Crack #{other_id} "
            f"across a {gap_cal:.1f} {unit} bridge ({top_alert.risk_score * 100:.0f}% merge risk), "
            "creating high likelihood of a combined structural fracture."
        )
    if major_trajs:
        best_traj = max(major_trajs, key=lambda t: t.confidence)
        ext_cal = best_traj.predicted_length_px * summary.calibration.scale
        dev_clauses.append(
            f"Active tip extension forecast along {len(major_trajs)} crack tip"
            f"{'s' if len(major_trajs) != 1 else ''}, with a primary projected advance of "
            f"{ext_cal:.1f} {unit} ({best_traj.confidence * 100:.0f}% confidence)."
        )
    if proto_px > 0:
        dev_clauses.append(
            f"{proto_px:,} sub-threshold proto-crack pixels indicate emerging hairline fissures nearby."
        )
    if spalling_ratio >= 0.03:
        dev_clauses.append(
            f"Surface spalling or lip delamination covers {spalling_ratio * 100:.1f}% of the collar around the crack."
        )
    if crazing_pct >= 1.5:
        dev_clauses.append(
            f"Micro-fissure surface crazing affects {crazing_pct:.1f}% of the surrounding wall face."
        )

    if not dev_clauses:
        dev_text = (
            "No active crack-tip propagation paths, coalescence hazards, or significant incipient "
            "proto-cracks were detected around the major crack; the fracture currently appears stable."
        )
    else:
        dev_text = " ".join(dev_clauses)

    if major.severity_band == "Severe" or major.development_risk_level == "Critical":
        action = "Schedule prompt structural engineering evaluation and install crack-width monitoring gauges."
    elif major.severity_band == "Moderate" or major.development_risk_level == "High" or major_alerts:
        action = "Monitor crack tips monthly with calibrated T1/T2 photography and seal against moisture ingress."
    elif major.severity_band == "Fine" or major.development_risk_level == "Watch":
        action = "Track opening width quarterly and verify no new hairline extensions develop from the crack tips."
    else:
        action = "Document baseline geometry and verify stability during routine building maintenance."

    return MajorCrackBrief(
        has_confirmed_crack=True,
        major_crack_id=major.crack_id,
        major_crack_type=major.crack_type,
        major_severity_band=major.severity_band,
        major_risk_level=major.development_risk_level,
        major_risk_score=float(major.development_risk_score),
        major_length_calibrated=round(major.euclidean_length_calibrated, 3),
        major_avg_width_calibrated=round(major.avg_width_calibrated, 3),
        major_max_width_calibrated=round(major.max_width_calibrated, 3),
        major_area_calibrated=round(major.actual_area_calibrated, 3),
        major_junction_count=major.junction_count,
        unit=unit,
        area_unit=area_unit,
        current_status_summary=current_text,
        potential_development_summary=dev_text,
        recommended_action=action,
        incipient_signals={
            "proto_crack_pixels": proto_px,
            "crazing_zone_percent": round(crazing_pct, 2),
            "spalling_halo_percent": round(spalling_ratio * 100.0, 2),
            "active_tip_trajectories": len(major_trajs),
            "coalescence_alerts": len(major_alerts),
        },
    )
