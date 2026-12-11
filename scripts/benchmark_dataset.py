"""Reproducible classical DIP benchmark, ablation, and synthetic GT audit script.

Evaluates CRACK VISION (zero AI/ML) across:
  1. Real surface images (e.g. Wall Crack Image Dataset) for throughput,
     crack geometry, fragmentation reduction, and potential-development metrics.
  2. Controlled ablation configs (Baseline vs. Part A enhancements vs. Steger).
  3. Synthetic ground-truth pixel benchmarks (exact Precision, Recall, F1, IoU,
     and negative-sample false-positive checks without inventing real-world GT).

Usage (from CRACK_VISION/):
    python -m scripts.benchmark_dataset --limit 8 --ablation --synthetic-eval
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
import time
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import pandas as pd

from analysis.incipient_risk import analyze_incipient_damage
from analysis.propagation import analyze_crack_propagation
from app.ui import generate_demo_image
from image_processing.crack_detector import (
    DetectorConfig,
    detect_cracks_detailed,
    get_surface_preset,
)
from image_processing.preprocessing import compute_chromatic_stain_gate, to_grayscale
from measurement.crack_measurement import enrich_development_risk, measure_cracks
from steger_detection.detector import detect_cracks_steger, get_steger_preset

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


@dataclass
class SyntheticCase:
    """Synthetic ground-truth evaluation case with known binary crack mask."""

    name: str
    image_rgb: np.ndarray
    gt_mask: np.ndarray  # 0/255 binary ground truth (empty for negative samples)
    preset: str = "Concrete"


def discover_dataset_images(
    dataset_dir: Path,
    limit: Optional[int] = None,
) -> List[Path]:
    """Return sorted image paths inside dataset_dir (capped by limit if set)."""
    if not dataset_dir.exists():
        return []
    paths = sorted(
        p for p in dataset_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    )
    if limit is not None and limit > 0:
        return paths[: int(limit)]
    return paths


def _load_metadata_map(dataset_dir: Path) -> Dict[str, Dict[str, str]]:
    meta_path = dataset_dir / "metadata.csv"
    if not meta_path.exists():
        return {}
    try:
        df = pd.read_csv(meta_path)
    except Exception:
        return {}
    if "filename" not in df.columns:
        return {}
    out: Dict[str, Dict[str, str]] = {}
    for _, row in df.iterrows():
        fname = str(row["filename"])
        out[fname] = {
            "material_type": str(row.get("material_type", "unlabeled")),
            "crack_type": str(row.get("crack_type", "unlabeled")),
            "building_type": str(row.get("building_type", "unlabeled")),
        }
    return out


def _preset_for_material(material: str) -> str:
    m = material.lower().strip()
    if "plaster" in m:
        return "Building Wall / Plaster"
    if "concrete" in m:
        return "Concrete"
    if "asphalt" in m or "road" in m:
        return "Road / Asphalt"
    return "Concrete"


def evaluate_single_image(
    image_rgb: np.ndarray,
    image_name: str,
    method: str,
    preset: str = "Concrete",
    cfg_override: Optional[DetectorConfig] = None,
    include_potential_dev: bool = True,
    metadata: Optional[Dict[str, str]] = None,
) -> Dict[str, object]:
    """Run one detector + measurement + optional Part B analysis on an RGB image."""
    t0 = time.perf_counter()
    if method == "steger":
        scfg = get_steger_preset(preset)
        res = detect_cracks_steger(image_rgb, config=scfg, color_space="RGB")
        mask = res.mask
        sub_resp = res.valley.integral_contrast
    else:
        dcfg = cfg_override or get_surface_preset(preset)
        res = detect_cracks_detailed(image_rgb, config=dcfg, color_space="RGB")
        mask = res.mask
        sub_resp = res.blackhat_map
    detect_ms = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    summary = measure_cracks(mask, calibration=None)
    measure_ms = (time.perf_counter() - t1) * 1000.0

    proto_px = 0
    crazing_pct = 0.0
    traj_count = 0
    coal_count = 0
    dev_ms = 0.0

    if include_potential_dev:
        t2 = time.perf_counter()
        wh, ww = sub_resp.shape[:2]
        oh, ow = image_rgb.shape[:2]
        if (wh, ww) != (oh, ow):
            ana_rgb = cv2.resize(image_rgb, (ww, wh), interpolation=cv2.INTER_AREA)
            ana_mask = cv2.resize(mask, (ww, wh), interpolation=cv2.INTER_NEAREST)
            from image_processing.postprocessing import extract_skeleton

            ana_skel = extract_skeleton(ana_mask, method="refined").skeleton_mask
            ana_lbl = None
        else:
            ana_rgb = image_rgb
            ana_mask = mask
            ana_skel = summary.skeleton_mask
            ana_lbl = summary.labels_map

        ana_gray = to_grayscale(ana_rgb, color_space="RGB")
        chroma = compute_chromatic_stain_gate(ana_rgb, color_space="RGB")
        inc = analyze_incipient_damage(
            ana_gray,
            confirmed_mask=ana_mask,
            subthreshold_response=sub_resp,
            chromatic_gate=chroma,
        )
        prop = analyze_crack_propagation(
            crack_mask=ana_mask,
            skeleton_mask=ana_skel,
            precursor_heatmap=np.maximum(inc.proto_crack_heatmap, inc.crazing_density_map * 0.45),
            labels_map=ana_lbl,
        )
        enrich_development_risk(summary, incipient_res=inc, propagation_res=prop)
        dev_ms = (time.perf_counter() - t2) * 1000.0
        proto_px = inc.proto_crack_pixel_count
        crazing_pct = inc.crazing_zone_percent
        traj_count = len(prop.trajectories)
        coal_count = len(prop.coalescence_alerts)

    meta = metadata or {}
    return {
        "image_name": image_name,
        "material_type": meta.get("material_type", "unlabeled"),
        "crack_type": meta.get("crack_type", "unlabeled"),
        "method": method,
        "preset": preset,
        "width_px": int(image_rgb.shape[1]),
        "height_px": int(image_rgb.shape[0]),
        "detect_ms": round(detect_ms, 1),
        "measure_ms": round(measure_ms, 1),
        "potential_dev_ms": round(dev_ms, 1),
        "crack_count": summary.crack_count,
        "crack_rate_percent": round(summary.crack_rate_percent, 4),
        "total_length_px": round(summary.total_length_px, 1),
        "euclidean_length_px": round(summary.total_euclidean_length_px, 1),
        "avg_width_px": round(summary.avg_width_px, 2),
        "max_width_px": round(summary.max_width_px, 2),
        "severity_band": summary.overall_severity_band,
        "risk_score": summary.development_risk_score,
        "risk_level": summary.development_risk_level,
        "proto_crack_px": proto_px,
        "crazing_zone_pct": round(crazing_pct, 2),
        "tip_trajectories": traj_count,
        "coalescence_alerts": coal_count,
    }


def _baseline_blackhat_config(preset: str) -> DetectorConfig:
    """Construct legacy Black-Hat config with Part A upgrades disabled for ablation."""
    cfg = get_surface_preset(preset)
    cfg.use_phase_congruency = False
    cfg.use_local_snr = False
    cfg.use_chromatic_stain_veto = False
    cfg.suppress_periodic_joints = False
    cfg.enable_gap_bridging = False
    return cfg


def run_dataset_benchmark(
    image_paths: Sequence[Path],
    dataset_dir: Optional[Path] = None,
    ablation: bool = True,
    include_potential_dev: bool = True,
    max_dimension: Optional[int] = 1200,
    verbose: bool = False,
) -> pd.DataFrame:
    """Benchmark Black-Hat (Full vs Baseline ablation) & Steger on real image paths."""
    meta_map = _load_metadata_map(dataset_dir) if dataset_dir else {}
    rows: List[Dict[str, object]] = []

    for idx, img_path in enumerate(image_paths, start=1):
        bgr = cv2.imread(str(img_path))
        if bgr is None:
            continue
        if max_dimension and max(bgr.shape[:2]) > max_dimension:
            scale = float(max_dimension) / float(max(bgr.shape[:2]))
            bgr = cv2.resize(
                bgr,
                (max(1, int(round(bgr.shape[1] * scale))), max(1, int(round(bgr.shape[0] * scale)))),
                interpolation=cv2.INTER_AREA,
            )
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        meta = meta_map.get(img_path.name, {})
        preset = _preset_for_material(meta.get("material_type", "concrete"))
        if verbose:
            print(f"[{idx}/{len(image_paths)}] Evaluating {img_path.name} ({rgb.shape[1]}x{rgb.shape[0]})...", flush=True)

        rows.append(
            evaluate_single_image(
                rgb,
                img_path.name,
                method="blackhat_full",
                preset=preset,
                include_potential_dev=include_potential_dev,
                metadata=meta,
            )
        )
        if ablation:
            rows.append(
                evaluate_single_image(
                    rgb,
                    img_path.name,
                    method="blackhat_baseline",
                    preset=preset,
                    cfg_override=_baseline_blackhat_config(preset),
                    include_potential_dev=False,
                    metadata=meta,
                )
            )
        rows.append(
            evaluate_single_image(
                rgb,
                img_path.name,
                method="steger",
                preset=preset,
                include_potential_dev=include_potential_dev,
                metadata=meta,
            )
        )

    return pd.DataFrame(rows)


def build_synthetic_gt_suite() -> List[SyntheticCase]:
    """Build deterministic synthetic images paired with exact pixel ground-truth masks."""
    cases: List[SyntheticCase] = []
    rng = np.random.default_rng(101)

    # 1. Diagonal concrete crack (tests diagonal length & clean concrete)
    h, w = 360, 480
    wall1 = rng.normal(185, 6, (h, w)).clip(0, 255).astype(np.uint8)
    rgb1 = cv2.cvtColor(wall1, cv2.COLOR_GRAY2RGB)
    gt1 = np.zeros((h, w), dtype=np.uint8)
    cv2.line(rgb1, (50, 60), (410, 300), (35, 35, 35), thickness=5, lineType=cv2.LINE_AA)
    cv2.line(gt1, (50, 60), (410, 300), 255, thickness=5)
    cases.append(SyntheticCase("syn_diagonal_concrete", rgb1, gt1, preset="Concrete"))

    # 2. Cracked concrete with rust streak distractor
    wall2 = rng.normal(185, 4, (h, w, 3)).clip(0, 255).astype(np.uint8)
    gt2 = np.zeros((h, w), dtype=np.uint8)
    cv2.line(wall2, (40, 90), (440, 90), (185, 115, 55), thickness=5, lineType=cv2.LINE_AA)
    cv2.line(wall2, (40, 240), (440, 240), (38, 38, 38), thickness=5, lineType=cv2.LINE_AA)
    cv2.line(gt2, (40, 240), (440, 240), 255, thickness=5)
    cases.append(SyntheticCase("syn_crack_plus_rust_distractor", wall2, gt2, preset="Concrete"))

    # 3. Periodic brick mortar grid + diagonal crack
    wall3 = rng.normal(175, 4, (h, w)).clip(0, 255).astype(np.uint8)
    rgb3 = cv2.cvtColor(wall3, cv2.COLOR_GRAY2RGB)
    gt3 = np.zeros((h, w), dtype=np.uint8)
    for y in (60, 140, 220, 300):
        cv2.line(rgb3, (0, y), (w - 1, y), (60, 60, 60), thickness=4)
    cv2.line(rgb3, (60, 30), (390, 330), (30, 30, 30), thickness=5, lineType=cv2.LINE_AA)
    cv2.line(gt3, (60, 30), (390, 330), 255, thickness=5)
    cases.append(SyntheticCase("syn_brick_grid_with_crack", rgb3, gt3, preset="Concrete"))

    # 4. Negative shadow + stain sample (GT completely black)
    neg = generate_demo_image("Shadow & Stain Only (Negative Sample)")
    cases.append(
        SyntheticCase(
            "syn_shadow_stain_negative",
            neg,
            np.zeros(neg.shape[:2], dtype=np.uint8),
            preset="Concrete",
        )
    )
    return cases


def _compute_segmentation_metrics(pred_mask: np.ndarray, gt_mask: np.ndarray) -> Dict[str, float]:
    """Compute exact binary Precision, Recall, F1, and IoU with 1-px edge tolerance."""
    pred = pred_mask > 0
    gt = gt_mask > 0
    if not np.any(gt):
        fp = int(np.count_nonzero(pred))
        return {
            "precision": 1.0 if fp == 0 else 0.0,
            "recall": 1.0,
            "f1": 1.0 if fp == 0 else 0.0,
            "iou": 1.0 if fp == 0 else 0.0,
            "fp_pixels": float(fp),
        }

    # 1-px morphological tolerance accounts for anti-aliased wall slope ambiguity
    gt_tol = cv2.dilate(gt.astype(np.uint8), np.ones((3, 3), dtype=np.uint8)) > 0
    pred_tol = cv2.dilate(pred.astype(np.uint8), np.ones((3, 3), dtype=np.uint8)) > 0
    tp_p = int(np.count_nonzero(pred & gt_tol))
    tp_r = int(np.count_nonzero(gt & pred_tol))
    fp = int(np.count_nonzero(pred & (~gt_tol)))
    fn = int(np.count_nonzero(gt & (~pred_tol)))

    prec = tp_p / float(max(1, tp_p + fp))
    rec = tp_r / float(max(1, tp_r + fn))
    f1 = (2.0 * prec * rec) / max(1e-8, prec + rec) if (prec + rec) > 0 else 0.0
    union = int(np.count_nonzero(pred | gt))
    inter = int(np.count_nonzero(pred & gt))
    iou = inter / float(max(1, union))
    return {
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "iou": round(iou, 4),
        "fp_pixels": float(fp),
    }


def run_synthetic_accuracy_audit(
    cases: Optional[Sequence[SyntheticCase]] = None,
) -> pd.DataFrame:
    """Evaluate Baseline Black-Hat, Full Part-A Black-Hat, and Steger on GT suite."""
    suite = list(cases) if cases is not None else build_synthetic_gt_suite()
    rows: List[Dict[str, object]] = []
    for case in suite:
        configs: List[Tuple[str, object]] = [
            ("blackhat_baseline", _baseline_blackhat_config(case.preset)),
            ("blackhat_full", get_surface_preset(case.preset)),
            ("steger", get_steger_preset(case.preset)),
        ]
        for label, cfg in configs:
            t0 = time.perf_counter()
            if label == "steger":
                pred = detect_cracks_steger(case.image_rgb, config=cfg, color_space="RGB").mask  # type: ignore[arg-type]
            else:
                pred = detect_cracks_detailed(case.image_rgb, config=cfg, color_space="RGB").mask  # type: ignore[arg-type]
            ms = (time.perf_counter() - t0) * 1000.0
            metrics = _compute_segmentation_metrics(pred, case.gt_mask)
            rows.append(
                {
                    "case": case.name,
                    "method": label,
                    "runtime_ms": round(ms, 1),
                    **metrics,
                }
            )
    return pd.DataFrame(rows)


def main(argv: Optional[Iterable[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="CRACK VISION Classical DIP Benchmark")
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=Path(__file__).resolve().parents[2]
        / "Wall Crack Image Dataset for Earthquake and Struct"
        / "Wall Crack Image Dataset",
    )
    parser.add_argument("--limit", type=int, default=8, help="Max real images to evaluate")
    parser.add_argument("--max-dim", type=int, default=1200, help="Resize longest side for benchmark")
    parser.add_argument("--ablation", action="store_true", help="Include baseline ablation")
    parser.add_argument(
        "--synthetic-eval", action="store_true", help="Run synthetic GT accuracy audit"
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "outputs" / "reports",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    imgs = discover_dataset_images(args.dataset_dir, limit=args.limit)

    if imgs:
        bench_df = run_dataset_benchmark(
            imgs,
            dataset_dir=args.dataset_dir,
            ablation=args.ablation,
            max_dimension=args.max_dim,
            verbose=True,
        )
        bench_csv = args.out_dir / "real_dataset_benchmark.csv"
        bench_df.to_csv(bench_csv, index=False)
        print(f"Saved real-dataset benchmark ({len(bench_df)} rows) -> {bench_csv}")
        summary = (
            bench_df.groupby("method")[
                ["detect_ms", "crack_count", "crack_rate_percent", "avg_width_px", "risk_score"]
            ]
            .mean(numeric_only=True)
            .round(2)
        )
        print("\nReal-Dataset Summary by Method:")
        print(summary.to_string())
    else:
        print(f"No images found at {args.dataset_dir}; skipping real-dataset run.")

    if args.synthetic_eval:
        syn_df = run_synthetic_accuracy_audit()
        syn_csv = args.out_dir / "synthetic_gt_audit.csv"
        syn_df.to_csv(syn_csv, index=False)
        print(f"\nSaved synthetic GT audit ({len(syn_df)} rows) -> {syn_csv}")
        syn_summary = (
            syn_df.groupby("method")[["precision", "recall", "f1", "iou", "fp_pixels", "runtime_ms"]]
            .mean(numeric_only=True)
            .round(4)
        )
        print("\nSynthetic Ground-Truth Audit Summary:")
        print(syn_summary.to_string())

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
