"""Pure DIP crack-tip propagation trajectory and coalescence forecasting.

At each pruned skeleton crack tip:
  1. Estimates the outward propagation tangent and tip-width taper gradient.
  2. Traces a forward-cone (+/-35 deg) precursor-guided propagation path across
     the sub-threshold proto-crack heatmap.
  3. Flags approaching crack tips or tip-to-trunk alignments at risk of
     coalescing into a larger structural fracture.

Zero AI/ML is used anywhere in this module.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from image_processing.postprocessing import prune_skeleton_spurs


@dataclass
class PropagationTrajectory:
    """Predicted forward propagation path starting from a crack tip."""

    crack_id: int
    tip_xy: Tuple[int, int]
    tangent_xy: Tuple[float, float]
    predicted_path: List[Tuple[int, int]]
    predicted_length_px: float
    mean_precursor_score: float
    tip_taper_px: float  # Positive when crack narrows toward the tip (wedge opening)
    confidence: float  # [0..1] propagation likelihood
    coalesces_with_crack_id: Optional[int] = None


@dataclass
class CoalescenceAlert:
    """Pair of approaching crack tips/regions at risk of merging."""

    crack_id_a: int
    crack_id_b: int
    point_a_xy: Tuple[int, int]
    point_b_xy: Tuple[int, int]
    gap_px: float
    mean_precursor_score: float
    risk_score: float  # [0..1]


@dataclass
class PropagationForecastResult:
    """Complete crack-tip propagation & coalescence analysis."""

    trajectories: List[PropagationTrajectory] = field(default_factory=list)
    coalescence_alerts: List[CoalescenceAlert] = field(default_factory=list)
    max_propagation_confidence: float = 0.0
    tip_count: int = 0


def _compute_tip_tangent(
    comp_skel_pts_xy: np.ndarray,
    tip_xy: Tuple[int, int],
    radius: int = 12,
) -> Tuple[float, float]:
    """Estimate unit outward tangent pointing ahead of a skeleton crack tip."""
    tx, ty = tip_xy
    dx = comp_skel_pts_xy[:, 0] - tx
    dy = comp_skel_pts_xy[:, 1] - ty
    dist2 = dx * dx + dy * dy
    local = comp_skel_pts_xy[(dist2 > 0) & (dist2 <= radius * radius)]
    if len(local) == 0:
        return (0.0, 0.0)
    vx = float(tx) - float(np.mean(local[:, 0]))
    vy = float(ty) - float(np.mean(local[:, 1]))
    norm = math.hypot(vx, vy)
    if norm < 1e-6:
        return (0.0, 0.0)
    return (vx / norm, vy / norm)


def _compute_tip_taper(
    dist_map: np.ndarray,
    comp_skel_pts_xy: np.ndarray,
    tip_xy: Tuple[int, int],
) -> float:
    """Measure width narrowing toward the tip (w_inner - w_tip in pixels)."""
    tx, ty = tip_xy
    dx = comp_skel_pts_xy[:, 0] - tx
    dy = comp_skel_pts_xy[:, 1] - ty
    d = np.hypot(dx, dy)
    tip_pts = comp_skel_pts_xy[d <= 4.0]
    inner_pts = comp_skel_pts_xy[(d >= 8.0) & (d <= 24.0)]
    if len(tip_pts) == 0 or len(inner_pts) == 0:
        return 0.0
    w_tip = 2.0 * float(np.mean(dist_map[tip_pts[:, 1], tip_pts[:, 0]]))
    w_inner = 2.0 * float(np.mean(dist_map[inner_pts[:, 1], inner_pts[:, 0]]))
    return max(0.0, w_inner - w_tip)


def analyze_crack_propagation(
    crack_mask: np.ndarray,
    skeleton_mask: np.ndarray,
    precursor_heatmap: np.ndarray,
    labels_map: Optional[np.ndarray] = None,
    max_horizon_px: int = 60,
    cone_cos_min: float = 0.80,
    min_step_precursor: float = 0.14,
    coalescence_horizon_px: float = 85.0,
    spur_prune_px: int = 4,
) -> PropagationForecastResult:
    """Forecast likely crack-tip growth paths and inter-crack coalescence risk."""
    if not np.any(crack_mask) or not np.any(skeleton_mask):
        return PropagationForecastResult()

    h, w = crack_mask.shape
    mask_u8 = np.where(crack_mask > 0, np.uint8(255), np.uint8(0))
    if labels_map is None:
        _, comp_labels = cv2.connectedComponents(mask_u8, connectivity=8)
    else:
        comp_labels = labels_map

    pruned_skel = prune_skeleton_spurs(skeleton_mask, max_spur_length=spur_prune_px)
    skel_01 = (pruned_skel > 0).astype(np.uint8)
    if not np.any(skel_01):
        return PropagationForecastResult()

    n_kern = np.array([[1, 1, 1], [1, 0, 1], [1, 1, 1]], dtype=np.uint8)
    n_counts = (
        cv2.filter2D(skel_01, ddepth=-1, kernel=n_kern, borderType=cv2.BORDER_CONSTANT)
        * skel_01
    )
    ey, ex = np.where((skel_01 > 0) & (n_counts == 1))
    if ex.size == 0:
        return PropagationForecastResult()

    # Group skeleton points by crack component ID
    sy, sx = np.where(skel_01 > 0)
    s_labels = comp_labels[sy, sx]
    order = np.argsort(s_labels, kind="mergesort")
    sorted_lbls = s_labels[order]
    sorted_pts = np.column_stack((sx[order], sy[order]))
    unique_cids, start_idx = np.unique(sorted_lbls, return_index=True)
    end_idx = np.append(start_idx[1:], len(sorted_lbls))
    comp_pts: Dict[int, np.ndarray] = {
        int(cid): sorted_pts[s:e]
        for cid, s, e in zip(unique_cids, start_idx, end_idx)
        if cid > 0
    }

    dist_map = cv2.distanceTransform(mask_u8, cv2.DIST_L2, 5)
    precursor_f = np.clip(precursor_heatmap.astype(np.float32), 0.0, 1.0)
    # Smooth precursor field slightly so steering finds valley centerlines smoothly
    guide_map = cv2.GaussianBlur(precursor_f, (0, 0), 1.0, borderType=cv2.BORDER_REPLICATE)

    tips: List[Tuple[int, int, int, float, float, float]] = []
    for px, py in zip(ex.tolist(), ey.tolist()):
        cid = int(comp_labels[py, px])
        if cid <= 0 or cid not in comp_pts:
            continue
        ux, uy = _compute_tip_tangent(comp_pts[cid], (px, py))
        if ux == 0.0 and uy == 0.0:
            continue
        taper = _compute_tip_taper(dist_map, comp_pts[cid], (px, py))
        tips.append((cid, px, py, ux, uy, taper))

    if not tips:
        return PropagationForecastResult()

    offsets = ((-1, -1), (0, -1), (1, -1), (-1, 0), (1, 0), (-1, 1), (0, 1), (1, 1))
    trajectories: List[PropagationTrajectory] = []
    coalescence_alerts: List[CoalescenceAlert] = []
    seen_pairs: set[Tuple[int, int]] = set()

    for cid, tx, ty, ux, uy, taper in tips:
        path: List[Tuple[int, int]] = [(tx, ty)]
        scores: List[float] = []
        cx, cy = tx, ty
        hx, hy = ux, uy
        visited = {(tx, ty)}
        hit_cid: Optional[int] = None
        trail_window: List[float] = []
        outside_steps = 0

        for step_idx in range(int(max_horizon_px)):
            best_score = -1e9
            best_next: Optional[Tuple[int, int, float, float, float]] = None

            for dx, dy in offsets:
                nx, ny = cx + dx, cy + dy
                if not (0 <= nx < w and 0 <= ny < h) or (nx, ny) in visited:
                    continue
                step_len = math.hypot(float(dx), float(dy))
                sx_u, sy_u = dx / step_len, dy / step_len

                # Allow +/-68 deg per quantized 8-neighbor step so tilted tangents can
                # still step onto adjacent ridge rows, while keeping the cumulative
                # displacement from tip_xy inside the +/-35 deg forward cone.
                if (sx_u * ux + sy_u * uy) < 0.35:
                    continue
                head_dot = sx_u * hx + sy_u * hy
                if head_dot < 0.35:
                    continue
                rx, ry = float(nx - tx), float(ny - ty)
                r_dist = math.hypot(rx, ry)
                if r_dist >= 3.0 and ((rx * ux + ry * uy) / r_dist) < cone_cos_min:
                    continue

                # Check if trajectory reaches another crack region -> coalescence
                other_cid = int(comp_labels[ny, nx])
                if other_cid > 0 and other_cid != cid:
                    hit_cid = other_cid
                    best_next = (nx, ny, float(guide_map[ny, nx]), sx_u, sy_u)
                    break

                val = float(guide_map[ny, nx])
                step_obj = val + 0.14 * head_dot
                if step_obj > best_score:
                    best_score = step_obj
                    best_next = (nx, ny, val, sx_u, sy_u)

            if best_next is None:
                break

            nx, ny, val, sx_u, sy_u = best_next
            cx, cy = nx, ny
            path.append((nx, ny))
            visited.add((nx, ny))

            # Only score precursor evidence once the path exits the tip's own crack body/collar
            in_own_body = int(comp_labels[ny, nx]) == cid or step_idx < 3
            if not in_own_body:
                outside_steps += 1
                scores.append(val)
                trail_window.append(val)
                if len(trail_window) > 8:
                    trail_window.pop(0)

            if hit_cid is not None:
                break

            # Momentum-smoothed heading
            nhx = 0.72 * hx + 0.28 * sx_u
            nhy = 0.72 * hy + 0.28 * sy_u
            hnorm = math.hypot(nhx, nhy)
            if hnorm > 1e-6:
                hx, hy = nhx / hnorm, nhy / hnorm

            # Stop early once trailing precursor evidence drops below meaningful floor
            if outside_steps >= 8 and float(np.mean(trail_window)) < float(min_step_precursor):
                # Trim weak tail pixels back to the last supported segment
                while len(path) > 2 and len(scores) > 0 and scores[-1] < min_step_precursor:
                    path.pop()
                    scores.pop()
                break

        if len(path) < 3 or not scores:
            continue

        mean_prec = float(np.mean(scores))
        # Require meaningful precursor evidence or direct coalescence into another crack
        if mean_prec < float(min_step_precursor) and hit_cid is None:
            continue

        # Compute Euclidean length of predicted path
        pred_len = 0.0
        for p0, p1 in zip(path[:-1], path[1:]):
            pred_len += math.hypot(float(p1[0] - p0[0]), float(p1[1] - p0[1]))

        taper_boost = min(0.25, taper * 0.06)
        coal_boost = 0.25 if hit_cid is not None else 0.0
        conf = float(np.clip(mean_prec * 1.15 + taper_boost + coal_boost, 0.0, 1.0))

        trajectories.append(
            PropagationTrajectory(
                crack_id=cid,
                tip_xy=(tx, ty),
                tangent_xy=(ux, uy),
                predicted_path=path,
                predicted_length_px=pred_len,
                mean_precursor_score=mean_prec,
                tip_taper_px=taper,
                confidence=conf,
                coalesces_with_crack_id=hit_cid,
            )
        )

        if hit_cid is not None:
            pair_key = (min(cid, hit_cid), max(cid, hit_cid))
            if pair_key not in seen_pairs:
                seen_pairs.add(pair_key)
                coalescence_alerts.append(
                    CoalescenceAlert(
                        crack_id_a=cid,
                        crack_id_b=hit_cid,
                        point_a_xy=(tx, ty),
                        point_b_xy=path[-1],
                        gap_px=pred_len,
                        mean_precursor_score=mean_prec,
                        risk_score=float(np.clip(0.55 + 0.45 * mean_prec, 0.0, 1.0)),
                    )
                )

    # Second coalescence check: opposing crack tips pointing toward each other
    for i in range(len(tips)):
        c1, x1, y1, u1x, u1y, _ = tips[i]
        for j in range(i + 1, len(tips)):
            c2, x2, y2, u2x, u2y, _ = tips[j]
            if c1 == c2:
                continue
            pair_key = (min(c1, c2), max(c1, c2))
            if pair_key in seen_pairs:
                continue
            dx, dy = float(x2 - x1), float(y2 - y1)
            gap = math.hypot(dx, dy)
            if gap < 3.0 or gap > float(coalescence_horizon_px):
                continue
            vx, vy = dx / gap, dy / gap
            a1 = u1x * vx + u1y * vy
            a2 = -(u2x * vx + u2y * vy)
            if a1 >= 0.65 and a2 >= 0.50:
                n_s = max(3, int(round(gap)))
                xs = np.clip(np.round(np.linspace(x1, x2, n_s)).astype(int), 0, w - 1)
                ys = np.clip(np.round(np.linspace(y1, y2, n_s)).astype(int), 0, h - 1)
                line_prec = float(np.mean(guide_map[ys, xs]))
                prox_score = 1.0 - (gap / float(coalescence_horizon_px))
                risk = float(np.clip(0.40 * prox_score + 0.35 * (0.5 * (a1 + a2)) + 0.25 * line_prec, 0.0, 1.0))
                if risk >= 0.42:
                    seen_pairs.add(pair_key)
                    coalescence_alerts.append(
                        CoalescenceAlert(
                            crack_id_a=c1,
                            crack_id_b=c2,
                            point_a_xy=(x1, y1),
                            point_b_xy=(x2, y2),
                            gap_px=gap,
                            mean_precursor_score=line_prec,
                            risk_score=risk,
                        )
                    )

    max_conf = max((t.confidence for t in trajectories), default=0.0)
    return PropagationForecastResult(
        trajectories=trajectories,
        coalescence_alerts=coalescence_alerts,
        max_propagation_confidence=max_conf,
        tip_count=len(tips),
    )
