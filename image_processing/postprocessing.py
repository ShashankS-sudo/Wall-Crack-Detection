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

    for i in range(len(endpoints)):
        c1, x1, y1, u1x, u1y = endpoints[i]
        for j in range(i + 1, len(endpoints)):
            c2, x2, y2, u2x, u2y = endpoints[j]
            if c1 == c2:
                continue
            dx = float(x2 - x1)
            dy = float(y2 - y1)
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

    return bridged
