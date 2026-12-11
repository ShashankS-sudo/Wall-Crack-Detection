"""Tests for the reproducible classical DIP benchmark & synthetic GT audit."""

from __future__ import annotations

from pathlib import Path

from app.ui import generate_demo_image
from scripts.benchmark_dataset import (
    discover_dataset_images,
    evaluate_single_image,
    run_synthetic_accuracy_audit,
)


def test_synthetic_gt_audit_shows_part_a_gains_over_baseline():
    df = run_synthetic_accuracy_audit()
    assert not df.empty
    assert set(df["method"]) == {"blackhat_baseline", "blackhat_full", "steger"}

    # Negative shadow/stain sample must yield zero false positives on all three
    neg = df[df["case"] == "syn_shadow_stain_negative"]
    assert (neg["fp_pixels"] == 0.0).all()

    # Part A chromatic veto & periodic grid suppression must cut FPs vs baseline
    for distractor_case in ("syn_crack_plus_rust_distractor", "syn_brick_grid_with_crack"):
        sub = df[df["case"] == distractor_case].set_index("method")
        assert sub.loc["blackhat_full", "precision"] > sub.loc["blackhat_baseline", "precision"]
        assert sub.loc["steger", "precision"] > sub.loc["blackhat_baseline", "precision"]
        assert sub.loc["blackhat_full", "f1"] > 0.85
        assert sub.loc["steger", "f1"] > 0.85


def test_evaluate_single_image_includes_part_b_metrics():
    img = generate_demo_image("Incipient Pre-Crack & Coalescing Tips")
    row = evaluate_single_image(
        img,
        image_name="demo_incipient.png",
        method="blackhat_full",
        preset="Concrete",
        include_potential_dev=True,
    )
    assert row["crack_count"] >= 1
    assert row["euclidean_length_px"] >= row["total_length_px"] * 0.95
    assert row["proto_crack_px"] > 0
    assert row["risk_score"] > 0.0


def test_discover_dataset_images_handles_missing_dir(tmp_path: Path):
    assert discover_dataset_images(tmp_path / "nonexistent") == []
