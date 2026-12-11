"""Traditional morphological postprocessing and skeletonization module.

Implements mask refinement, connected component filtering, contour extraction,
and the morphological skeletonization equations (Eqs. 16-18) from:
  Liu (2022), "Building Crack Detection Based on Digital Image Processing
  Technology and Multiscale Feature Analysis Automatic Detection Algorithm".
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Literal, Tuple

import cv2
import numpy as np
from skimage.morphology import skeletonize as skimage_skeletonize

KernelShape = Literal["cross", "rect", "ellipse"]
SkeletonMethod = Literal["refined", "lantuejoul"]


@dataclass
class SkeletonResult:
    """Result of crack skeleton extraction."""

    skeleton_mask: np.ndarray  # Binary uint8 mask (0 or 255)
    lantuejoul_mask: np.ndarray  # Raw Eq. (16)-(18) morphological skeleton (0 or 255)
    iterations_K: int  # Eq. (18): K = max{k | A (-) kB != empty}
    skeleton_pixel_count: int  # l: total skeleton pixels


def _ensure_binary_uint8(mask: np.ndarray) -> np.ndarray:
    """Convert any 2D mask into binary uint8 with values 0 and 255."""
    if mask.ndim != 2:
        raise ValueError(f"Expected 2D binary mask, got shape {mask.shape}")
    return np.where(mask > 0, np.uint8(255), np.uint8(0))


def _build_structuring_element(
    shape: KernelShape = "cross", size: int = 3
) -> np.ndarray:
    k = max(3, int(size))
    if k % 2 == 0:
        k += 1
    shape_map = {
        "cross": cv2.MORPH_CROSS,
        "rect": cv2.MORPH_RECT,
        "ellipse": cv2.MORPH_ELLIPSE,
    }
    if shape not in shape_map:
        raise ValueError(f"Unsupported kernel shape: {shape}")
    return cv2.getStructuringElement(shape_map[shape], (k, k))


def morphological_refine(
    binary_mask: np.ndarray,
    open_kernel_size: int = 3,
    close_kernel_size: int = 3,
    min_area: int = 35,
    filter_round_blobs: bool = True,
    max_round_solidity: float = 0.78,
    min_elongation: float = 2.0,
    round_blob_area_threshold: int = 80,
) -> np.ndarray:
    """Clean a binary crack mask using morphological opening/closing and CC filtering.

    Args:
        binary_mask: Input binary mask (0 / 255 or bool).
        open_kernel_size: Kernel size for morphological opening (0 disables).
        close_kernel_size: Kernel size for morphological closing (0 disables).
        min_area: Minimum connected component pixel area to keep.
        filter_round_blobs: When True, rejects compact stain-like blobs that have
            high solidity and low aspect ratio while keeping elongated cracks.
        max_round_solidity: Solidity threshold above which compact blobs are rejected.
        min_elongation: Minimum major/minor bounding elongation to retain large blobs.
        round_blob_area_threshold: Apply roundness rejection only to components at or
            above this pixel area so tiny crack fragments are governed by min_area.

    Returns:
        Refined binary uint8 mask (0 and 255).
    """
    mask = _ensure_binary_uint8(binary_mask)
    if not np.any(mask):
        return mask

    if close_kernel_size and close_kernel_size >= 3:
        k_close = _build_structuring_element("ellipse", close_kernel_size)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k_close)

    if open_kernel_size and open_kernel_size >= 3:
        k_open = _build_structuring_element("ellipse", open_kernel_size)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k_open)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        mask, connectivity=8
    )
    keep_lut = np.zeros(num_labels, dtype=np.uint8)

    for label_id in range(1, num_labels):
        area = int(stats[label_id, cv2.CC_STAT_AREA])
        if area < min_area:
            continue

        if filter_round_blobs and area >= round_blob_area_threshold:
            bx = int(stats[label_id, cv2.CC_STAT_LEFT])
            by = int(stats[label_id, cv2.CC_STAT_TOP])
            bw = int(stats[label_id, cv2.CC_STAT_WIDTH])
            bh = int(stats[label_id, cv2.CC_STAT_HEIGHT])
            comp_mask = (labels[by : by + bh, bx : bx + bw] == label_id).astype(np.uint8)
            contours, _ = cv2.findContours(
                comp_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )
            if contours:
                cnt = max(contours, key=cv2.contourArea)
                hull = cv2.convexHull(cnt)
                hull_area = cv2.contourArea(hull)
                solidity = float(area) / hull_area if hull_area > 0 else 1.0

                rect = cv2.minAreaRect(cnt)
                w, h = rect[1]
                short_side = max(min(w, h), 1e-3)
                long_side = max(w, h)
                elongation = long_side / short_side

                # Reject compact, filled stain-like blobs that lack crack elongation
                if solidity > max_round_solidity and elongation < min_elongation:
                    continue

        keep_lut[label_id] = 255

    return keep_lut[labels]


def morphological_skeleton_lantuejoul(
    binary_mask: np.ndarray,
    kernel_shape: KernelShape = "cross",
    kernel_size: int = 3,
    max_iterations: int = 500,
) -> Tuple[np.ndarray, int]:
    """Compute the morphological skeleton using PDF Equations (16)-(18).

    Equations from Section 3 (page 6):
        S(A)   = U_{k=1..K} S_k(A)                 (Eq. 16)
        S_k(A) = (A (-) kB) - ((A (-) kB) o B)     (Eq. 17)
        K      = max{k | A (-) kB != empty}        (Eq. 18)

    Note on discrete k=0 hairline preservation:
        For 1-pixel-wide crack segments, a single erosion (k=1) removes them before
        S_1 is computed. Therefore we also include S_0(A) = A - (A o B) so single-pixel
        hairline cracks are preserved alongside S_1..S_K, while reporting K per Eq. (18).

    Returns:
        Tuple of (skeleton_uint8_mask, K).
    """
    A = _ensure_binary_uint8(binary_mask)
    if not np.any(A):
        return np.zeros_like(A), 0

    B = _build_structuring_element(kernel_shape, kernel_size)
    skeleton = np.zeros_like(A)

    # S_0(A) = A - (A o B) preserves 1-pixel-wide hairlines
    opened_0 = cv2.morphologyEx(A, cv2.MORPH_OPEN, B)
    skeleton = cv2.bitwise_or(skeleton, cv2.subtract(A, opened_0))

    eroded = A.copy()
    k = 0
    K = 0

    while k < max_iterations:
        eroded = cv2.erode(eroded, B)
        if not np.any(eroded):
            break
        k += 1
        K = k
        opened = cv2.morphologyEx(eroded, cv2.MORPH_OPEN, B)
        s_k = cv2.subtract(eroded, opened)
        skeleton = cv2.bitwise_or(skeleton, s_k)

    return skeleton, K


def extract_skeleton(
    binary_mask: np.ndarray,
    method: SkeletonMethod = "refined",
    kernel_shape: KernelShape = "cross",
    kernel_size: int = 3,
) -> SkeletonResult:
    """Extract crack skeleton and refine to a single-pixel-wide representation.

    Computes the PDF Eqs. (16)-(18) morphological skeleton first to obtain K and
    the Lantuéjoul skeleton, then optionally refines the binary crack profile to
    a strict 1-pixel-wide topological skeleton for accurate length l and width
    measurement (Eqs. 19-21).
    """
    mask = _ensure_binary_uint8(binary_mask)
    if not np.any(mask):
        empty = np.zeros_like(mask)
        return SkeletonResult(
            skeleton_mask=empty,
            lantuejoul_mask=empty,
            iterations_K=0,
            skeleton_pixel_count=0,
        )

    lantuejoul_mask, K = morphological_skeleton_lantuejoul(
        mask, kernel_shape=kernel_shape, kernel_size=kernel_size
    )

    if method == "lantuejoul":
        skel_mask = lantuejoul_mask
    elif method == "refined":
        skel_bool = skimage_skeletonize(mask > 0)
        skel_mask = np.where(skel_bool, np.uint8(255), np.uint8(0))
    else:
        raise ValueError(f"Unknown skeletonization method: {method}")

    pixel_count = int(np.count_nonzero(skel_mask))
    return SkeletonResult(
        skeleton_mask=skel_mask,
        lantuejoul_mask=lantuejoul_mask,
        iterations_K=K,
        skeleton_pixel_count=pixel_count,
    )


def extract_contours(binary_mask: np.ndarray) -> List[np.ndarray]:
    """Extract external contours from a binary crack segmentation mask."""
    mask = _ensure_binary_uint8(binary_mask)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return list(contours)


def _is_8_simple_on_removal(work: np.ndarray, x: int, y: int) -> bool:
    """Return True if removing (x, y) preserves 8-connectivity of its 3x3 neighborhood."""
    h, w = work.shape
    patch = np.zeros((3, 3), dtype=np.uint8)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dx == 0 and dy == 0:
                continue
            nx, ny = x + dx, y + dy
            if 0 <= nx < w and 0 <= ny < h and work[ny, nx] > 0:
                patch[dy + 1, dx + 1] = 1
    if not np.any(patch):
        return False
    num_cc, _ = cv2.connectedComponents(patch, connectivity=8)
    return num_cc == 2  # Exactly 1 foreground component in the 3x3 ring


def prune_skeleton_spurs(
    skel_mask: np.ndarray,
    max_spur_length: int = 4,
) -> np.ndarray:
    """Prune short terminal twigs attached to junctions without removing main branches.

    Iteratively peels endpoint pixels along degree-2 paths (and redundant 8-simple
    junction-collar pixels) up to `max_spur_length` steps when attached to a junction.
    """
    skel_01 = (skel_mask > 0).astype(np.uint8)
    if max_spur_length <= 0 or not np.any(skel_01):
        return np.where(skel_01 > 0, np.uint8(255), np.uint8(0))

    h, w = skel_01.shape
    neighbor_kernel = np.array([[1, 1, 1], [1, 0, 1], [1, 1, 1]], dtype=np.uint8)
    work = skel_01.copy()

    n_counts = (
        cv2.filter2D(work, ddepth=-1, kernel=neighbor_kernel, borderType=cv2.BORDER_CONSTANT)
        * work
    )
    ey, ex = np.where((work > 0) & (n_counts == 1))
    if ex.size == 0:
        return np.where(work > 0, np.uint8(255), np.uint8(0))

    offsets = ((-1, -1), (0, -1), (1, -1), (-1, 0), (1, 0), (-1, 1), (0, 1), (1, 1))

    for sx, sy in zip(ex.tolist(), ey.tolist()):
        if work[sy, sx] == 0:
            continue
        path: List[Tuple[int, int]] = [(sx, sy)]
        prev = (-1, -1)
        cx, cy = sx, sy
        hit_junction = False

        for _ in range(int(max_spur_length)):
            nbrs = []
            for dx, dy in offsets:
                nx, ny = cx + dx, cy + dy
                if 0 <= nx < w and 0 <= ny < h and work[ny, nx] > 0 and (nx, ny) != prev:
                    nbrs.append((nx, ny))
            if len(nbrs) != 1:
                break
            nx, ny = nbrs[0]
            deg = int(
                np.sum(
                    work[max(0, ny - 1) : min(h, ny + 2), max(0, nx - 1) : min(w, nx + 2)]
                )
            ) - 1
            if deg > 2:
                hit_junction = True
                break
            path.append((nx, ny))
            prev = (cx, cy)
            cx, cy = nx, ny

        if hit_junction:
            for rx, ry in path:
                work[ry, rx] = 0
            # Also peel any remaining 8-simple redundant collar pixel exposed at junction
            for _ in range(int(max_spur_length)):
                if not (0 <= nx < w and 0 <= ny < h) or work[ny, nx] == 0:
                    break
                if not _is_8_simple_on_removal(work, nx, ny):
                    break
                work[ny, nx] = 0
                # Advance to next neighbor if it is now a simple collar pixel
                next_nbrs = [
                    (nx + dx, ny + dy)
                    for dx, dy in offsets
                    if 0 <= nx + dx < w
                    and 0 <= ny + dy < h
                    and work[ny + dy, nx + dx] > 0
                ]
                if len(next_nbrs) != 1:
                    break
                nx, ny = next_nbrs[0]

    return np.where(work > 0, np.uint8(255), np.uint8(0))


def _find_periodic_peaks(
    projection: np.ndarray,
    min_coverage: float = 0.22,
    min_spacing: int = 14,
    min_lines: int = 3,
    spacing_cv_tol: float = 0.30,
) -> List[int]:
    """Detect evenly-spaced line peaks in a 1D binary projection."""
    n = len(projection)
    if n < min_spacing * min_lines:
        return []

    peaks: List[int] = []
    i = 0
    while i < n:
        if projection[i] >= min_coverage:
            j = i
            best_idx = i
            best_val = projection[i]
            while j < n and projection[j] >= min_coverage * 0.6:
                if projection[j] > best_val:
                    best_val = projection[j]
                    best_idx = j
                j += 1
            if not peaks or (best_idx - peaks[-1]) >= min_spacing:
                peaks.append(best_idx)
            i = j + 1
        else:
            i += 1

    if len(peaks) < min_lines:
        return []

    spacings = np.diff(np.asarray(peaks, dtype=np.float32))
    mean_sp = float(np.mean(spacings))
    if mean_sp < float(min_spacing):
        return []
    cv = float(np.std(spacings)) / mean_sp
    return peaks if cv <= spacing_cv_tol else []


def suppress_periodic_grid_joints(
    binary_mask: np.ndarray,
    min_parallel_lines: int = 3,
    min_coverage: float = 0.22,
    band_half_width: int = 4,
) -> np.ndarray:
    """Suppress periodic horizontal/vertical masonry or tile mortar joints.

    Single straight cracks are untouched because at least `min_parallel_lines`
    evenly-spaced axis-aligned lines are required before any suppression triggers.
    """
    mask = _ensure_binary_uint8(binary_mask)
    if not np.any(mask):
        return mask

    h, w = mask.shape
    cleaned = mask.copy()

    # Horizontal periodic lines
    h_len = max(25, w // 12)
    h_open = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((1, h_len), dtype=np.uint8))
    if np.any(h_open):
        h_proj = np.mean(h_open > 0, axis=1)
        h_peaks = _find_periodic_peaks(
            h_proj, min_coverage=min_coverage, min_lines=min_parallel_lines
        )
        if h_peaks:
            band = np.zeros_like(mask)
            for py in h_peaks:
                y0 = max(0, py - band_half_width)
                y1 = min(h, py + band_half_width + 1)
                band[y0:y1, :] = 255
            # Remove only straight horizontal joint segments inside periodic bands
            cleaned[cv2.bitwise_and(h_open, band) > 0] = 0

    # Vertical periodic lines
    v_len = max(25, h // 12)
    v_open = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((v_len, 1), dtype=np.uint8))
    if np.any(v_open):
        v_proj = np.mean(v_open > 0, axis=0)
        v_peaks = _find_periodic_peaks(
            v_proj, min_coverage=min_coverage, min_lines=min_parallel_lines
        )
        if v_peaks:
            band = np.zeros_like(mask)
            for px in v_peaks:
                x0 = max(0, px - band_half_width)
                x1 = min(w, px + band_half_width + 1)
                band[:, x0:x1] = 255
            cleaned[cv2.bitwise_and(v_open, band) > 0] = 0

    return cleaned


def _endpoint_outward_tangent(
    comp_skel_pts_xy: np.ndarray,
    endpoint_xy: Tuple[int, int],
    radius: int = 8,
) -> Tuple[float, float]:
    """Compute unit vector pointing outward from the crack body at an endpoint."""
    ex, ey = endpoint_xy
    dx = comp_skel_pts_xy[:, 0] - ex
    dy = comp_skel_pts_xy[:, 1] - ey
    dist2 = dx * dx + dy * dy
    local = comp_skel_pts_xy[(dist2 > 0) & (dist2 <= radius * radius)]
    if len(local) == 0:
        return (0.0, 0.0)
    mean_x = float(np.mean(local[:, 0]))
    mean_y = float(np.mean(local[:, 1]))
    vx = float(ex) - mean_x
    vy = float(ey) - mean_y
    norm = float(np.hypot(vx, vy))
    if norm < 1e-6:
        return (0.0, 0.0)
    return (vx / norm, vy / norm)


def bridge_crack_gaps(
    binary_mask: np.ndarray,
    max_gap: int = 20,
    min_cosine_alignment: float = 0.78,
    response_map: np.ndarray | None = None,
    min_gap_response: float = 0.0,
    bridge_thickness: int = 2,
) -> np.ndarray:
    """Reconnect collinear broken crack segments across small gaps using skeleton tangents.

    Args:
        binary_mask: Refined binary crack mask (0 / 255).
        max_gap: Maximum Euclidean gap distance (px) between two component endpoints.
        min_cosine_alignment: Minimum cos(angle) alignment of both outward tangents
            with the bridging vector (~0.78 corresponds to ~38 deg tolerance).
        response_map: Optional grayscale crack response map (0..255) to verify weak
            crack continuity across longer gaps.
        min_gap_response: Minimum mean response along a gap (> max_gap * 0.5) when
            response_map is supplied.
        bridge_thickness: Line thickness in pixels for drawn bridges.

    Returns:
        Binary uint8 mask (0 / 255) with collinear crack gaps bridged.
    """
    mask = _ensure_binary_uint8(binary_mask)
    if not np.any(mask) or max_gap < 2:
        return mask

    num_labels, labels = cv2.connectedComponents(mask, connectivity=8)
    if num_labels <= 2:
        # 0 or 1 foreground component: nothing between separate components to bridge
        return mask

    skel_ys, skel_xs = np.where(mask > 0)
    by0, by1 = int(skel_ys.min()), int(skel_ys.max()) + 1
    bx0, bx1 = int(skel_xs.min()), int(skel_xs.max()) + 1
    skel_bool = np.zeros(mask.shape, dtype=bool)
    skel_bool[by0:by1, bx0:bx1] = skimage_skeletonize(mask[by0:by1, bx0:bx1] > 0)

    skel_01 = skel_bool.astype(np.uint8)
    neighbor_kernel = np.array([[1, 1, 1], [1, 0, 1], [1, 1, 1]], dtype=np.uint8)
    n_counts = cv2.filter2D(
        skel_01, ddepth=-1, kernel=neighbor_kernel, borderType=cv2.BORDER_CONSTANT
    )
    endpoints_mask = (skel_01 > 0) & (n_counts == 1)

    ey, ex = np.where(endpoints_mask)
    if ex.size < 2:
        return mask

    # Group all skeleton points by component ID in one vectorized pass
    sy, sx = np.where(skel_bool)
    s_labels = labels[sy, sx]
    order = np.argsort(s_labels, kind="mergesort")
    sorted_labels = s_labels[order]
    sorted_pts = np.column_stack((sx[order], sy[order]))
    unique_cids, start_idx = np.unique(sorted_labels, return_index=True)
    end_idx = np.append(start_idx[1:], len(sorted_labels))
    comp_pts: dict[int, np.ndarray] = {
        int(cid): sorted_pts[s:e]
        for cid, s, e in zip(unique_cids, start_idx, end_idx)
        if cid > 0
    }

    endpoints: List[Tuple[int, int, int, float, float]] = []
    for px, py in zip(ex.tolist(), ey.tolist()):
        comp_id = int(labels[py, px])
        if comp_id <= 0 or comp_id not in comp_pts:
            continue
        ux, uy = _endpoint_outward_tangent(comp_pts[comp_id], (px, py))
        if ux == 0.0 and uy == 0.0:
            continue
        endpoints.append((comp_id, px, py, ux, uy))

    if len(endpoints) < 2:
        return mask

    bridged = mask.copy()
    used_endpoints: set[int] = set()
    candidate_pairs: List[Tuple[float, int, int]] = []

    # Sort endpoints by x so only pairs within |dx| <= max_gap are checked (O(E log E))
    ep_order = sorted(range(len(endpoints)), key=lambda idx: endpoints[idx][1])
    ep_xs = [endpoints[idx][1] for idx in ep_order]
    n_ep = len(ep_order)

    for pos_i in range(n_ep):
        i = ep_order[pos_i]
        c1, x1, y1, u1x, u1y = endpoints[i]
        for pos_j in range(pos_i + 1, n_ep):
            if ep_xs[pos_j] - x1 > max_gap:
                break
            j = ep_order[pos_j]
            c2, x2, y2, u2x, u2y = endpoints[j]
            if c1 == c2:
                continue
            dy = float(y2 - y1)
            if abs(dy) > float(max_gap):
                continue
            dx = float(x2 - x1)
            dist = float(np.hypot(dx, dy))
            if dist < 2.0 or dist > float(max_gap):
                continue

            vx, vy = dx / dist, dy / dist
            align1 = u1x * vx + u1y * vy
            align2 = -(u2x * vx + u2y * vy)
            if align1 >= min_cosine_alignment and align2 >= min_cosine_alignment:
                if response_map is not None and min_gap_response > 0 and dist > max_gap * 0.5:
                    n_steps = max(3, int(round(dist)))
                    xs = np.clip(
                        np.round(np.linspace(x1, x2, n_steps)).astype(int),
                        0,
                        mask.shape[1] - 1,
                    )
                    ys = np.clip(
                        np.round(np.linspace(y1, y2, n_steps)).astype(int),
                        0,
                        mask.shape[0] - 1,
                    )
                    if float(np.mean(response_map[ys, xs])) < min_gap_response:
                        continue
                # Prefer closer and better-aligned bridges
                score = dist / max(0.1, 0.5 * (align1 + align2))
                candidate_pairs.append((score, i, j))

    candidate_pairs.sort(key=lambda item: item[0])
    for _, i, j in candidate_pairs:
        if i in used_endpoints or j in used_endpoints:
            continue
        _, x1, y1, _, _ = endpoints[i]
        _, x2, y2, _, _ = endpoints[j]
        cv2.line(bridged, (x1, y1), (x2, y2), 255, thickness=max(1, int(bridge_thickness)))
        used_endpoints.add(i)
        used_endpoints.add(j)

    # Second pass: T-junction bridging via O(1) local ROI lookup on skeleton labels
    skel_labels = np.where(skel_bool, labels, 0)
    mh, mw = mask.shape
    t_align_min = max(0.70, min_cosine_alignment)
    for idx_ep, (c1, x1, y1, u1x, u1y) in enumerate(endpoints):
        if idx_ep in used_endpoints:
            continue
        rx0 = max(0, x1 - max_gap)
        rx1 = min(mw, x1 + max_gap + 1)
        ry0 = max(0, y1 - max_gap)
        ry1 = min(mh, y1 + max_gap + 1)
        roi_lbl = skel_labels[ry0:ry1, rx0:rx1]
        cy_rel, cx_rel = np.where((roi_lbl > 0) & (roi_lbl != c1))
        if cx_rel.size == 0:
            continue

        cand_x = cx_rel.astype(np.float32) + float(rx0)
        cand_y = cy_rel.astype(np.float32) + float(ry0)
        dx = cand_x - float(x1)
        dy = cand_y - float(y1)
        dists = np.hypot(dx, dy)
        in_range = (dists >= 2.0) & (dists <= float(max_gap))
        if not np.any(in_range):
            continue
        valid_dists = dists[in_range]
        vx = dx[in_range] / valid_dists
        vy = dy[in_range] / valid_dists
        aligned = (u1x * vx + u1y * vy) >= t_align_min
        if not np.any(aligned):
            continue

        cand_dists = valid_dists[aligned]
        cand_xs = cand_x[in_range][aligned].astype(int)
        cand_ys = cand_y[in_range][aligned].astype(int)
        order = np.argsort(cand_dists)
        for k_idx in order[:5]:
            dist = float(cand_dists[k_idx])
            tx, ty = int(cand_xs[k_idx]), int(cand_ys[k_idx])
            if response_map is not None and min_gap_response > 0 and dist > max_gap * 0.5:
                n_steps = max(3, int(round(dist)))
                xs = np.clip(np.round(np.linspace(x1, tx, n_steps)).astype(int), 0, mw - 1)
                ys = np.clip(np.round(np.linspace(y1, ty, n_steps)).astype(int), 0, mh - 1)
                if float(np.mean(response_map[ys, xs])) < min_gap_response:
                    continue
            cv2.line(bridged, (x1, y1), (tx, ty), 255, thickness=max(1, int(bridge_thickness)))
            used_endpoints.add(idx_ep)
            break

    return bridged
