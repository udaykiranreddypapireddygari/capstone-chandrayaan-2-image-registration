"""
Phase 5 — Comparative Performance Evaluation
==================================================
5.1 Run four experiments:
    1. SIFT + CLAHE OFF
    2. SIFT + CLAHE ON
    3. AKAZE + CLAHE OFF
    4. AKAZE + CLAHE ON
5.2 Calculate 7 core metrics:
    1. Keypoint Count
    2. Total Matches
    3. Good Matches
    4. Inlier Count
    5. Inlier Ratio
    6. RMSE (Reprojection error on inliers / checkpoints)
    7. Total Execution Time
5.3 Store the results using Pandas (CSV and DataFrame)
5.4 Compare the results using Matplotlib charts
"""

import sys
import time
import logging
from pathlib import Path
import numpy as np
import pandas as pd
import cv2
import matplotlib.pyplot as plt

# Ensure capstone project root is in path
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.common.config import DATA_DIR, OUTPUT_DIR
from src.phase1_setup.phase1_data_loading import get_image_pairs
from src.phase2_preprocessing.phase2_preprocessing import preprocess_pair
from src.phase3_feature_matching.phase3_feature_matching import run_feature_matching
from src.phase4_registration.phase4_registration import run_image_registration

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("Phase5_Evaluation")


# ----------------------------------------------------------------------
# 5.2 RMSE CALCULATION
# ----------------------------------------------------------------------
def calculate_reprojection_rmse(H, src_pts, dst_pts, mask=None):
    """
    Computes Root Mean Square Error (RMSE) between homography-transformed
    source points and reference points.

    If mask is provided, calculates RMSE specifically over inlier points.
    Returns: RMSE (float) or np.nan if points are insufficient.
    """
    if H is None or src_pts is None or dst_pts is None:
        return np.nan

    src = np.asarray(src_pts).reshape(-1, 2)
    dst = np.asarray(dst_pts).reshape(-1, 2)

    if mask is not None:
        mask_arr = np.asarray(mask).ravel().astype(bool)
        src = src[mask_arr]
        dst = dst[mask_arr]

    if len(src) == 0:
        return np.nan

    # Convert to homogeneous coordinates [N, 3]
    ones = np.ones((len(src), 1), dtype=np.float32)
    src_homo = np.hstack([src, ones])  # [N, 3]

    # Transform: H * [x, y, 1]^T -> [N, 3]
    projected = (H @ src_homo.T).T

    # Normalize by z coordinate
    z = projected[:, 2:3]
    # Guard against division by zero
    z[np.abs(z) < 1e-10] = 1e-10
    projected_2d = projected[:, :2] / z

    # Euclidean distance errors
    errors = np.linalg.norm(projected_2d - dst, axis=1)

    rmse = float(np.sqrt(np.mean(errors**2)))
    return rmse


# ----------------------------------------------------------------------
# 5.1 RUN 4 EXPERIMENTS ON A SINGLE PAIR
# ----------------------------------------------------------------------
def evaluate_pair_all_experiments(
    preprocessed_data,
    pair_id,
    modality,
    output_dir=None,
    save_viz=False,
):
    """
    Runs all 4 combinations on the specified pair:
    1. SIFT + CLAHE OFF
    2. SIFT + CLAHE ON
    3. AKAZE + CLAHE OFF
    4. AKAZE + CLAHE ON

    Returns list of metric dictionaries for Pandas table.
    """
    experiments = [
        {"method": "SIFT", "clahe": False, "label": "SIFT (CLAHE OFF)"},
        {"method": "SIFT", "clahe": True, "label": "SIFT (CLAHE ON)"},
        {"method": "AKAZE", "clahe": False, "label": "AKAZE (CLAHE OFF)"},
        {"method": "AKAZE", "clahe": True, "label": "AKAZE (CLAHE ON)"},
    ]

    records = []

    for exp in experiments:
        method = exp["method"]
        use_clahe = exp["clahe"]
        clahe_str = "ON" if use_clahe else "OFF"
        clahe_key = "with_clahe" if use_clahe else "without_clahe"

        source_img = preprocessed_data["source"][clahe_key]
        ref_img = preprocessed_data["reference"][clahe_key]

        start_time = time.perf_counter()

        # Step 1: Feature Matching (Phase 3)
        match_res = run_feature_matching(
            source_img,
            ref_img,
            method=method,
            use_clahe=use_clahe,
            pair_id=pair_id,
            output_dir=output_dir,
            save_viz=save_viz,
        )

        # Step 2: MAGSAC Registration (Phase 4)
        reg_res = run_image_registration(
            source_img,
            ref_img,
            match_res["good_matches"],
            match_res["keypoints_source"],
            match_res["keypoints_reference"],
            method=method,
            use_clahe=use_clahe,
            pair_id=pair_id,
            output_dir=output_dir,
            save_viz=save_viz,
        )

        total_time = time.perf_counter() - start_time

        # Step 3: Compute RMSE
        rmse = np.nan
        if reg_res["success"] and reg_res["status"].get("src_pts") is not None:
            rmse = calculate_reprojection_rmse(
                reg_res["homography"],
                reg_res["status"]["src_pts"],
                reg_res["status"]["dst_pts"],
                mask=reg_res["mask"],
            )

        m_match = match_res["metrics"]
        m_reg = reg_res["metrics"]

        record = {
            "Pair ID": pair_id,
            "Modality": modality.upper(),
            "Method": method,
            "CLAHE": clahe_str,
            "Keypoints (Source)": m_match["keypoint_count_source"],
            "Keypoints (Ref)": m_match["keypoint_count_reference"],
            "Keypoints": m_match["keypoint_count_total"],
            "Matches": m_match["total_matches"],
            "Good matches": m_match["good_matches"],
            "Inliers": m_reg["inlier_count"],
            "Inlier ratio": round(m_reg["inlier_ratio"] * 100, 2),  # in %
            "RMSE": round(rmse, 4) if not np.isnan(rmse) else "N/A",
            "RMSE_numeric": rmse,
            "Time": round(total_time, 3),
            "Registration Status": "SUCCESS" if reg_res["success"] else "FAILED",
        }
        records.append(record)

    return records


# ----------------------------------------------------------------------
# 5.4 COMPARE RESULTS (MATPLOTLIB CHARTS)
# ----------------------------------------------------------------------
def generate_comparison_charts(df, save_dir, title_prefix="Evaluation"):
    """
    Generates comparison charts for all 7 metrics:
    - Keypoint count
    - Good matches
    - Inlier count
    - Inlier ratio
    - RMSE
    - Execution time
    - Summary multi-panel comparison
    """
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    df_copy = df.copy()
    df_copy["Config"] = df_copy["Method"] + " (CLAHE " + df_copy["CLAHE"] + ")"

    # Palette
    colors = ["#1f77b4", "#aec7e8", "#ff7f0e", "#ffbb78"]

    # 1. Six-panel comprehensive figure
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))

    metrics_to_plot = [
        ("Keypoints", "Total Keypoint Count", axes[0, 0]),
        ("Good matches", "Good Matches Count", axes[0, 1]),
        ("Inliers", "MAGSAC Inlier Count", axes[0, 2]),
        ("Inlier ratio", "Inlier Ratio (%)", axes[1, 0]),
        ("RMSE_numeric", "Reprojection RMSE (pixels)", axes[1, 1]),
        ("Time", "Execution Time (seconds)", axes[1, 2]),
    ]

    for col, title, ax in metrics_to_plot:
        # Group by Config and average across pairs if multiple
        grouped = df_copy.groupby("Config", sort=False)[col].mean()
        bars = ax.bar(grouped.index, grouped.values, color=colors[: len(grouped)], edgecolor="black", alpha=0.85)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.tick_params(axis="x", rotation=25)
        ax.grid(axis="y", linestyle="--", alpha=0.6)

        # Label values on bars
        for bar in bars:
            h = bar.get_height()
            if not np.isnan(h) and h > 0:
                ax.annotate(
                    f"{h:.2f}" if col in ["Inlier ratio", "RMSE_numeric", "Time"] else f"{int(h)}",
                    xy=(bar.get_x() + bar.get_width() / 2, h),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    fontsize=8,
                )

    fig.suptitle(f"{title_prefix} — Performance Comparison Across 4 Configurations", fontsize=15, fontweight="bold")
    plt.tight_layout()

    comp_path = save_dir / "comparison_metrics_all.png"
    fig.savefig(comp_path, dpi=160, bbox_inches="tight")
    logger.info(f"Saved comprehensive metric comparison chart: {comp_path}")
    plt.close(fig)

    # 2. Inlier Count & Ratio standalone chart
    fig2, ax1 = plt.subplots(figsize=(9, 5))
    grouped_inliers = df_copy.groupby("Config", sort=False)["Inliers"].mean()
    grouped_ratio = df_copy.groupby("Config", sort=False)["Inlier ratio"].mean()

    x = np.arange(len(grouped_inliers))
    w = 0.35

    ax1.bar(x - w / 2, grouped_inliers.values, w, label="Inlier Count", color="#2ca02c", edgecolor="black")
    ax1.set_ylabel("Inlier Count", color="#2ca02c", fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(grouped_inliers.index, rotation=20)

    ax2 = ax1.twinx()
    ax2.bar(x + w / 2, grouped_ratio.values, w, label="Inlier Ratio (%)", color="#1f77b4", edgecolor="black")
    ax2.set_ylabel("Inlier Ratio (%)", color="#1f77b4", fontweight="bold")

    plt.title(f"{title_prefix} — Inlier Count and Inlier Ratio Comparison", fontsize=12, fontweight="bold")
    plt.tight_layout()

    inlier_path = save_dir / "inlier_comparison_chart.png"
    fig2.savefig(inlier_path, dpi=160, bbox_inches="tight")
    plt.close(fig2)

    return comp_path


# ----------------------------------------------------------------------
# 5.3 RUN COMPLETE EVALUATION PIPELINE
# ----------------------------------------------------------------------
def run_phase5_evaluation(dataset_type="all", save_dir=None):
    """
    Evaluates all 4 configurations across dataset pairs and saves results table and charts.
    """
    print("=" * 65)
    print("PHASE 5 — COMPARATIVE PERFORMANCE EVALUATION")
    print("=" * 65)

    if save_dir is None:
        save_dir = OUTPUT_DIR / "phase5_evaluation"
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    modalities = ["IIRS", "ohrc"] if dataset_type == "all" else [dataset_type]
    all_records = []

    for mod in modalities:
        folder = DATA_DIR / mod
        if not folder.exists():
            continue

        pairs = get_image_pairs(folder)
        print(f"\nEvaluating {len(pairs)} pairs in {mod.upper()}...")

        for p in pairs:
            print(f"  > Evaluating pair: {p['key']}...")
            prep = preprocess_pair(p, mod, save_images=False)
            records = evaluate_pair_all_experiments(
                prep, p["key"], mod, output_dir=save_dir, save_viz=False
            )
            all_records.extend(records)

    # Convert to Pandas DataFrame
    df = pd.DataFrame(all_records)

    # Display clean table in terminal
    display_cols = [
        "Pair ID",
        "Modality",
        "Method",
        "CLAHE",
        "Keypoints",
        "Matches",
        "Good matches",
        "Inliers",
        "Inlier ratio",
        "RMSE",
        "Time",
        "Registration Status",
    ]
    print("\n" + "=" * 65)
    print("EXPERIMENTAL RESULTS TABLE")
    print("=" * 65)
    print(df[display_cols].to_string(index=False))

    # Save CSV
    csv_path = save_dir / "phase5_comparison_results.csv"
    df.to_csv(csv_path, index=False)
    print(f"\nResults saved to CSV: {csv_path}")

    # Generate charts
    generate_comparison_charts(df, save_dir, title_prefix="Lunar Registration Benchmark")

    return df


# ----------------------------------------------------------------------
# CLI TEST RUNNER
# ----------------------------------------------------------------------
def main():
    df = run_phase5_evaluation(dataset_type="all")
    print("\n" + "=" * 65)
    print("PHASE 5 COMPLETED SUCCESSFULLY")
    print("=" * 65)


if __name__ == "__main__":
    main()
