"""Bounded minimal-path crack linking and edge-to-edge width fill.

Uses Steger centerlines + normals from `steger_ridge.py` to:
  1. Link nearby collinear/curved crack fragments via bounded local Dijkstra paths
     scored by valley saliency and integral local contrast.
  2. Filter short isolated texture specks by minimum skeleton path length.
  3. Reconstruct the full physical crack width by locating opposing crack walls
     along each centerline pixel's Steger normal vector (preserving exact edges
     for PDF Eqs. 16-22 width and area measurements).
"""

from __future__ import annotations

import heapq
import math
from typing import Dict, List, Tuple

import cv2
import numpy as np
from skimage.morphology import skeletonize as skimage_skeletonize

from steger_detection.steger_ridge import StegerValleyMap, _sample_bilinear


def _count_8_neighbors(skel_01: np.ndarray) -> np.ndarray:
    kernel = np.array([[1, 1, 1], [1, 0, 1], [1, 1, 1]], dtype=np.uint8)
    return cv2.filter2D(
        skel_01.astype(np.uint8), ddepth=-1, kernel=kernel, borderType=cv2.BORDER_CONSTANT
    )


def _endpoint_tangent(
    comp_pts_xy: np.ndarray,
    ep_xy: Tuple[int, int],
    radius: int = 8,
) -> Tuple[float, float]:
    ex, ey = ep_xy
    dx = comp_pts_xy[:, 0] - ex
    dy = comp_pts_xy[:, 1] - ey
    dist2 = dx * dx + dy * dy
    local = comp_pts_xy[(dist2 > 0) & (dist2 <= radius * radius)]
    if len(local) == 0:
        return (0.0, 0.0)
    vx = float(ex) - float(np.mean(local[:, 0]))
    vy = float(ey) - float(np.mean(local[:, 1]))
    norm = math.hypot(vx, vy)
    if norm < 1e-6:
        return (0.0, 0.0)
    return (vx / norm, vy / norm)


def _bounded_dijkstra_link(
    cost_grid: np.ndarray,
    start_xy: Tuple[int, int],
    goal_xy: Tuple[int, int],
    max_mean_cost: float,
    pad: int = 8,
) -> Tuple[List[Tuple[int, int]], float]:
    """Find minimum-cost 8-connected path between two endpoints with cost pruning."""
    h, w = cost_grid.shape
    x0 = max(0, min(start_xy[0], goal_xy[0]) - pad)
    x1 = min(w - 1, max(start_xy[0], goal_xy[0]) + pad)
    y0 = max(0, min(start_xy[1], goal_xy[1]) - pad)
    y1 = min(h - 1, max(start_xy[1], goal_xy[1]) + pad)

    roi = cost_grid[y0 : y1 + 1, x0 : x1 + 1]
    rh, rw = roi.shape

    euclid = max(
        1.0,
        math.hypot(float(goal_xy[0] - start_xy[0]), float(goal_xy[1] - start_xy[1])),
    )
    max_total_cost = max_mean_cost * euclid
    # Fast lower-bound rejection: even the minimum pixel cost cannot meet budget
    if float(np.min(roi)) * euclid > max_total_cost:
        return [], float("inf")

    sx, sy = start_xy[0] - x0, start_xy[1] - y0
    gx, gy = goal_xy[0] - x0, goal_xy[1] - y0

    dist = np.full((rh, rw), np.inf, dtype=np.float32)
    dist[sy, sx] = 0.0
    parent: Dict[Tuple[int, int], Tuple[int, int]] = {}
    pq: List[Tuple[float, int, int]] = [(0.0, sx, sy)]

    neighbors = (
        (-1, 0, 1.0),
        (1, 0, 1.0),
        (0, -1, 1.0),
        (0, 1, 1.0),
        (-1, -1, 1.4142),
        (1, -1, 1.4142),
        (-1, 1, 1.4142),
        (1, 1, 1.4142),
    )

    found = False
    while pq:
        cur_d, cx, cy = heapq.heappop(pq)
        if cur_d > max_total_cost:
            break
        if cur_d > float(dist[cy, cx]):
            continue
        if cx == gx and cy == gy:
            found = True
            break

        for dx, dy, step_len in neighbors:
            nx, ny = cx + dx, cy + dy
            if 0 <= nx < rw and 0 <= ny < rh:
                nd = cur_d + step_len * float(roi[ny, nx])
                if nd <= max_total_cost and nd < float(dist[ny, nx]):
                    dist[ny, nx] = nd
                    parent[(nx, ny)] = (cx, cy)
                    heapq.heappush(pq, (nd, nx, ny))

    if not found:
        return [], float("inf")

    path_local: List[Tuple[int, int]] = []
    cur = (gx, gy)
    while cur != (sx, sy):
        path_local.append((cur[0] + x0, cur[1] + y0))
        cur = parent[cur]
    path_local.append((sx + x0, sy + y0))
    path_local.reverse()

    mean_cost = float(dist[gy, gx]) / euclid
    return path_local, mean_cost


def link_crack_paths(
    seed_mask: np.ndarray,
    valley: StegerValleyMap,
    max_link_gap: int = 28,
    min_cosine_alignment: float = 0.55,
    max_mean_path_cost: float = 6.5,
    min_path_pixels: int = 20,
) -> np.ndarray:
    """Thin Steger seeds, bridge gaps via bounded Dijkstra, and prune short specks."""
    if not np.any(seed_mask):
        return np.zeros(seed_mask.shape, dtype=np.uint8)

    # Remove tiny seed dots before linking using O(1) LUT
    num_raw, raw_labels, raw_stats, _ = cv2.connectedComponentsWithStats(
        seed_mask.astype(np.uint8), connectivity=8
    )
    keep_seed = raw_stats[:, cv2.CC_STAT_AREA] >= 4
    keep_seed[0] = False
    filtered_seeds = keep_seed[raw_labels]

    if not np.any(filtered_seeds):
        return np.zeros(seed_mask.shape, dtype=np.uint8)

    # Skeletonize only inside active foreground bounding box
    fys, fxs = np.where(filtered_seeds)
    fy0, fy1 = int(fys.min()), int(fys.max()) + 1
    fx0, fx1 = int(fxs.min()), int(fxs.max()) + 1
    skel_01 = np.zeros(seed_mask.shape, dtype=np.uint8)
    skel_01[fy0:fy1, fx0:fx1] = skimage_skeletonize(
        filtered_seeds[fy0:fy1, fx0:fx1]
    ).astype(np.uint8)

    num_comp, labels = cv2.connectedComponents(skel_01, connectivity=8)

    if num_comp > 2 and max_link_gap >= 2:
        # Build normalized traversal cost grid (low along crack valleys, high on walls)
        sal_scale = max(25.0, float(np.percentile(valley.saliency_map, 99.5)))
        norm_sal = np.clip(valley.saliency_map / sal_scale, 0.0, 1.5)
        norm_con = np.clip(valley.integral_contrast / 45.0, 0.0, 1.5)
        cost_grid = (1.0 / (0.04 + norm_sal + 0.40 * norm_con)).astype(np.float32)

        n_counts = _count_8_neighbors(skel_01)
        ep_mask = (skel_01 > 0) & (n_counts == 1)
        ey, ex = np.where(ep_mask)

        # Group all skeleton points by component ID in one vectorized pass
        sy, sx = np.where(skel_01 > 0)
        s_labels = labels[sy, sx]
        order = np.argsort(s_labels, kind="mergesort")
        sorted_labels = s_labels[order]
        sorted_pts = np.column_stack((sx[order], sy[order]))
        unique_cids, start_idx = np.unique(sorted_labels, return_index=True)
        end_idx = np.append(start_idx[1:], len(sorted_labels))
        comp_pts: Dict[int, np.ndarray] = {
            int(cid): sorted_pts[s:e]
            for cid, s, e in zip(unique_cids, start_idx, end_idx)
            if cid > 0
        }

        endpoints: List[Tuple[int, int, int, float, float]] = []
        for px, py in zip(ex.tolist(), ey.tolist()):
            cid = int(labels[py, px])
            if cid <= 0 or cid not in comp_pts:
                continue
            ux, uy = _endpoint_tangent(comp_pts[cid], (px, py))
            if ux == 0.0 and uy == 0.0:
                continue
            endpoints.append((cid, px, py, ux, uy))

        candidate_pairs: List[Tuple[float, int, int]] = []
        for i in range(len(endpoints)):
            c1, x1, y1, u1x, u1y = endpoints[i]
            for j in range(i + 1, len(endpoints)):
                c2, x2, y2, u2x, u2y = endpoints[j]
                if c1 == c2:
                    continue
                dx, dy = float(x2 - x1), float(y2 - y1)
                dist = math.hypot(dx, dy)
                if dist < 2.0 or dist > float(max_link_gap):
                    continue
                vx, vy = dx / dist, dy / dist
                a1 = u1x * vx + u1y * vy
                a2 = -(u2x * vx + u2y * vy)
                if a1 >= min_cosine_alignment and a2 >= min_cosine_alignment:
                    candidate_pairs.append((dist, i, j))

        candidate_pairs.sort(key=lambda item: item[0])
        used_ep: set[int] = set()

        for dist, i, j in candidate_pairs:
            if i in used_ep or j in used_ep:
                continue
            _, x1, y1, _, _ = endpoints[i]
            _, x2, y2, _, _ = endpoints[j]
            path, mean_cost = _bounded_dijkstra_link(
                cost_grid, (x1, y1), (x2, y2), max_mean_cost=max_mean_path_cost
            )
            if (
                path
                and mean_cost <= max_mean_path_cost
                and len(path) <= max(6, int(round(1.65 * dist)))
            ):
                for px, py in path:
                    skel_01[py, px] = 1
                used_ep.add(i)
                used_ep.add(j)

    # Re-skeletonize inside bounding box and prune short isolated clutter via LUT
    cys, cxs = np.where(skel_01 > 0)
    if cys.size == 0:
        return np.zeros(seed_mask.shape, dtype=np.uint8)
    cy0, cy1 = int(cys.min()), int(cys.max()) + 1
    cx0, cx1 = int(cxs.min()), int(cxs.max()) + 1
    clean_skel = np.zeros(seed_mask.shape, dtype=np.uint8)
    clean_skel[cy0:cy1, cx0:cx1] = skimage_skeletonize(
        skel_01[cy0:cy1, cx0:cx1] > 0
    ).astype(np.uint8)

    n_final, f_labels, f_stats, _ = cv2.connectedComponentsWithStats(
        clean_skel, connectivity=8
    )
    keep_out = np.where(
        f_stats[:, cv2.CC_STAT_AREA] >= min_path_pixels, np.uint8(255), np.uint8(0)
    )
    keep_out[0] = 0
    return keep_out[f_labels]


def fill_crack_width_to_edges(
    gray: np.ndarray,
    centerline_mask: np.ndarray,
    valley: StegerValleyMap,
    max_half_width: float = 12.0,
    min_wall_rise: float = 8.0,
) -> np.ndarray:
    """Reconstruct full crack width by locating opposing walls along Steger normals."""
    if not np.any(centerline_mask):
        return np.zeros(centerline_mask.shape, dtype=np.uint8)

    h, w = gray.shape
    smooth = cv2.GaussianBlur(gray.astype(np.float32), (0, 0), 0.5, borderType=cv2.BORDER_REPLICATE)
    ys, xs = np.where(centerline_mask > 0)

    n_pts = xs.size
    cx = xs.astype(np.float32)
    cy = ys.astype(np.float32)
    nx = valley.normal_x[ys, xs]
    ny = valley.normal_y[ys, xs]
    sig = valley.best_sigma[ys, xs]

    center_vals = smooth[ys, xs]
    step = 0.5
    max_steps = int(math.ceil(max_half_width / step))
    dists = np.arange(1, max_steps + 1, dtype=np.float32) * step  # (S,)

    # Vectorized ray sampling in both +n and -n directions: shape (N, S)
    pos_x = cx[:, None] + nx[:, None] * dists[None, :]
    pos_y = cy[:, None] + ny[:, None] * dists[None, :]
    neg_x = cx[:, None] - nx[:, None] * dists[None, :]
    neg_y = cy[:, None] - ny[:, None] * dists[None, :]

    pos_vals = _sample_bilinear(smooth, pos_x, pos_y)
    neg_vals = _sample_bilinear(smooth, neg_x, neg_y)

    # Limit per-point search range to ~3.2 * local winning scale (bounded by max_half_width)
    allowed_dist = np.clip(sig * 3.2, 3.0, max_half_width)[:, None]
    valid_steps = dists[None, :] <= allowed_dist

    pos_masked = np.where(valid_steps, pos_vals, -1e6)
    neg_masked = np.where(valid_steps, neg_vals, -1e6)

    pos_peak_idx = np.argmax(pos_masked, axis=1)
    neg_peak_idx = np.argmax(neg_masked, axis=1)

    pos_peak_val = pos_vals[np.arange(n_pts), pos_peak_idx]
    neg_peak_val = neg_vals[np.arange(n_pts), neg_peak_idx]

    # Locate rising wall transition between crack center and local outer wall peak
    pos_thresh = center_vals + 0.38 * np.maximum(0.0, pos_peak_val - center_vals)
    neg_thresh = center_vals + 0.38 * np.maximum(0.0, neg_peak_val - center_vals)

    filled = np.zeros((h, w), dtype=np.uint8)
    for i in range(n_pts):
        p_rise = float(pos_peak_val[i] - center_vals[i])
        n_rise = float(neg_peak_val[i] - center_vals[i])

        if p_rise >= min_wall_rise:
            p_hits = np.where(
                (pos_vals[i, : pos_peak_idx[i] + 1] >= pos_thresh[i])
            )[0]
            s_pos = float(dists[p_hits[0]]) if p_hits.size > 0 else 1.0
        else:
            s_pos = 1.0

        if n_rise >= min_wall_rise:
            n_hits = np.where(
                (neg_vals[i, : neg_peak_idx[i] + 1] >= neg_thresh[i])
            )[0]
            s_neg = float(dists[n_hits[0]]) if n_hits.size > 0 else 1.0
        else:
            s_neg = 1.0

        # Clamp extent slightly inside detected wall boundary and rasterize segment
        s_pos = max(0.5, s_pos - 0.25)
        s_neg = max(0.5, s_neg - 0.25)
        p1 = (
            int(np.clip(round(float(cx[i] - nx[i] * s_neg)), 0, w - 1)),
            int(np.clip(round(float(cy[i] - ny[i] * s_neg)), 0, h - 1)),
        )
        p2 = (
            int(np.clip(round(float(cx[i] + nx[i] * s_pos)), 0, w - 1)),
            int(np.clip(round(float(cy[i] + ny[i] * s_pos)), 0, h - 1)),
        )
        cv2.line(filled, p1, p2, 255, thickness=1)

    # Light 3x3 morphological closing seals sub-pixel rasterization pinholes
    k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    filled = cv2.morphologyEx(filled, cv2.MORPH_CLOSE, k3)
    return filled
