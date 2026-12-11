"""Pure DIP incipient micro-crack, crazing, and spalling-halo detection.

Identifies potential crack development BEFORE full fracture opening by combining:
  1. Structure-tensor directional coherence (separating linear stress lines from
     isotropic rough concrete/plaster texture).
  2. Sub-threshold fine dark-valley response outside confirmed crack masks
     (proto-cracks / incipient hairlines).
  3. Sliding-window micro-fissure density (map crazing) and per-crack collar
     spalling/delamination halos.

Zero AI/ML is used anywhere in this module.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import cv2
import numpy as np


@dataclass
class IncipientDamageResult:
    """Outputs from classical incipient / pre-crack surface damage analysis."""

    coherence_map: np.ndarray  # Float32 (0..1) structure-tensor directional coherence
    proto_crack_heatmap: np.ndarray  # Float32 (0..1) sub-threshold incipient valley score
    proto_crack_mask: np.ndarray  # Binary uint8 (0/255) proto-crack hairline candidates
    crazing_density_map: np.ndarray  # Float32 (0..1) local micro-fissure / crazing density
    spalling_halo_mask: np.ndarray  # Binary uint8 (0/255) active spalling collars around cracks
    proto_crack_pixel_count: int
    crazing_zone_percent: float
    spalling_halo_ratio: float


def compute_structure_tensor_coherence(
    gray: np.ndarray,
    sigma: float = 2.2,
    grad_energy_floor: float = 25.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute local 2D structure tensor coherence C in [0, 1] and dominant orientation.

    C = ((lam1 - lam2) / (lam1 + lam2 + eps))^2, gated by local gradient energy so
    flat uniform regions do not produce spurious coherence from sensor noise.

    Returns:
        Tuple of (coherence, orientation_angle_rad, gradient_energy).
    """
    if gray.ndim != 2:
        raise ValueError(f"Expected 2D grayscale image, got shape {gray.shape}")

    gray_f = gray.astype(np.float32)
    gx = cv2.Scharr(gray_f, cv2.CV_32F, 1, 0) * (1.0 / 16.0)
    gy = cv2.Scharr(gray_f, cv2.CV_32F, 0, 1) * (1.0 / 16.0)

    s = max(0.8, float(sigma))
    jxx = cv2.GaussianBlur(gx * gx, (0, 0), s, borderType=cv2.BORDER_REPLICATE)
    jxy = cv2.GaussianBlur(gx * gy, (0, 0), s, borderType=cv2.BORDER_REPLICATE)
    jyy = cv2.GaussianBlur(gy * gy, (0, 0), s, borderType=cv2.BORDER_REPLICATE)

    trace = jxx + jyy
    diff = jxx - jyy
    disc = np.sqrt(diff * diff + 4.0 * jxy * jxy)
    lam1 = 0.5 * (trace + disc)
    lam2 = 0.5 * (trace - disc)

    coherence_raw = (lam1 - lam2) / (lam1 + lam2 + 1e-4)
    coherence = coherence_raw * coherence_raw

    # Suppress flat uniform background noise via smooth gradient-energy floor
    energy_gate = np.clip((trace - float(grad_energy_floor)) / (3.0 * float(grad_energy_floor)), 0.0, 1.0)
    coherence = (coherence * energy_gate).astype(np.float32)

    # Dominant gradient orientation; ridge/crack tangent is perpendicular to gradient
    grad_angle = 0.5 * np.arctan2(2.0 * jxy, diff)
    return coherence, grad_angle.astype(np.float32), trace.astype(np.float32)


def _fine_valley_response(gray: np.ndarray) -> np.ndarray:
    """Compute fine-scale Black-Hat dark valley map for proto-crack probing."""
    resp = np.zeros(gray.shape, dtype=np.float32)
    for k in (3, 5, 9):
        kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        bh = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kern).astype(np.float32)
        resp = np.maximum(resp, bh)
    return resp


def analyze_incipient_damage(
    gray: np.ndarray,
    confirmed_mask: np.ndarray,
    subthreshold_response: Optional[np.ndarray] = None,
    chromatic_gate: Optional[np.ndarray] = None,
    proto_min_score: float = 0.30,
    min_proto_area: int = 16,
    crazing_window: int = 35,
    spalling_collar_px: int = 18,
) -> IncipientDamageResult:
    """Analyze sub-threshold proto-cracks, surface crazing, and spalling halos.

    Args:
        gray: 2D uint8 grayscale image (at working resolution matching confirmed_mask).
        confirmed_mask: 2D binary mask (0/255) of already confirmed cracks.
        subthreshold_response: Optional precomputed valley response / saliency map.
        chromatic_gate: Optional CIELAB stain suppression gate [0..1].
        proto_min_score: Minimum normalized [0..1] proto-crack score to include in mask.
        min_proto_area: Minimum connected-component area for proto-crack hairlines.
        crazing_window: Sliding window size (px) for micro-fissure crazing density.
        spalling_collar_px: Collar radius (px) around confirmed cracks to check spalling.
    """
    if gray.ndim != 2 or confirmed_mask.shape != gray.shape:
        raise ValueError("gray and confirmed_mask must be 2D arrays of matching shape.")

    h, w = gray.shape
    confirmed_bool = confirmed_mask > 0
    # Exclude immediate 2px boundary of confirmed cracks so edge anti-aliasing isn't flagged
    confirmed_excl = cv2.dilate(
        confirmed_bool.astype(np.uint8), np.ones((5, 5), dtype=np.uint8)
    ) > 0

    coherence, _, grad_energy = compute_structure_tensor_coherence(gray)
    fine_bh = _fine_valley_response(gray)

    fine_norm = np.clip((fine_bh - 4.0) / 22.0, 0.0, 1.0)
    if subthreshold_response is not None:
        sub_f = subthreshold_response.astype(np.float32)
        unconfirmed_vals = sub_f[~confirmed_excl]
        ref_pct = float(np.percentile(unconfirmed_vals, 99.5)) if unconfirmed_vals.size > 0 else 18.0
        sub_scale = min(45.0, max(18.0, ref_pct))
        valley_norm = np.maximum(fine_norm, np.clip(sub_f / sub_scale, 0.0, 1.0))
    else:
        valley_norm = fine_norm

    # Combine fine valley depth with directional structure-tensor coherence
    # (filters out isotropic surface grain while preserving faint linear precursors)
    raw_proto = np.clip(0.55 * valley_norm + 0.45 * np.sqrt(np.maximum(0.0, coherence)) * valley_norm * 1.6, 0.0, 1.0)
    if chromatic_gate is not None:
        raw_proto = raw_proto * chromatic_gate.astype(np.float32)

    # Suppress smooth cast-shadow penumbras using fine-scale sharpness
    sharp_gate = np.clip((fine_bh - 4.0) / 10.0, 0.0, 1.0)
    proto_heatmap = (raw_proto * sharp_gate * (~confirmed_excl)).astype(np.float32)

    # Threshold & retain coherent, elongated sub-threshold proto-crack candidates
    cand = (proto_heatmap >= float(proto_min_score)).astype(np.uint8)
    proto_mask = np.zeros((h, w), dtype=np.uint8)
    if np.any(cand):
        num_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(cand, connectivity=8)
        keep_lut = np.zeros(num_lbl, dtype=np.uint8)
        for cid in range(1, num_lbl):
            area = int(stats[cid, cv2.CC_STAT_AREA])
            if area < int(min_proto_area):
                continue
            bw = max(1, int(stats[cid, cv2.CC_STAT_WIDTH]))
            bh_box = max(1, int(stats[cid, cv2.CC_STAT_HEIGHT]))
            aspect = max(bw, bh_box) / float(min(bw, bh_box))
            fill = float(area) / float(bw * bh_box)
            # Keep linear/branching hairlines, reject compact round texture patches
            if aspect >= 1.6 or fill <= 0.45:
                keep_lut[cid] = 255
        proto_mask = keep_lut[labels]

    # Surface crazing / micro-fissure density via O(1) box filter over unconfirmed surface
    k_craz = max(15, int(crazing_window))
    if k_craz % 2 == 0:
        k_craz += 1
    micro_signal = np.clip((fine_bh - 5.0) / 18.0, 0.0, 1.0) * (0.35 + 0.65 * coherence)
    micro_signal[confirmed_excl] = 0.0
    crazing_density = cv2.boxFilter(
        micro_signal.astype(np.float32),
        ddepth=-1,
        ksize=(k_craz, k_craz),
        borderType=cv2.BORDER_REPLICATE,
    )
    crazing_density = np.clip(crazing_density * 2.8, 0.0, 1.0).astype(np.float32)
    crazing_zone_pct = float(np.mean(crazing_density >= 0.35)) * 100.0

    # Spalling / delamination halo around confirmed cracks
    spalling_mask = np.zeros((h, w), dtype=np.uint8)
    spalling_ratio = 0.0
    if np.any(confirmed_bool):
        k_col = max(5, int(spalling_collar_px) * 2 + 1)
        if k_col % 2 == 0:
            k_col += 1
        collar_kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_col, k_col))
        collar = (cv2.dilate(confirmed_bool.astype(np.uint8), collar_kern) > 0) & (~confirmed_excl)
        collar_area = int(np.count_nonzero(collar))
        if collar_area > 0:
            # Active spalling halos exhibit high micro-fissure/gradient energy right next to lips
            spall_score = (fine_bh >= 8.0) & (grad_energy >= 60.0) & collar
            spall_u8 = cv2.morphologyEx(
                spall_score.astype(np.uint8) * 255,
                cv2.MORPH_CLOSE,
                cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)),
            )
            n_sp, sp_lbl, sp_st, _ = cv2.connectedComponentsWithStats(spall_u8, connectivity=8)
            sp_lut = np.zeros(n_sp, dtype=np.uint8)
            for sid in range(1, n_sp):
                if int(sp_st[sid, cv2.CC_STAT_AREA]) >= 20:
                    sp_lut[sid] = 255
            spalling_mask = sp_lut[sp_lbl]
            spalling_ratio = float(np.count_nonzero(spalling_mask)) / float(collar_area)

    return IncipientDamageResult(
        coherence_map=coherence,
        proto_crack_heatmap=proto_heatmap,
        proto_crack_mask=proto_mask,
        crazing_density_map=crazing_density,
        spalling_halo_mask=spalling_mask,
        proto_crack_pixel_count=int(np.count_nonzero(proto_mask)),
        crazing_zone_percent=crazing_zone_pct,
        spalling_halo_ratio=spalling_ratio,
    )
