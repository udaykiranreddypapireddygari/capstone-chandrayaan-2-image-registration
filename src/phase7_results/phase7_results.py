"""
Phase 7 — Results and Visualization
==================================================
7.1 Save experiment results (sift_results.csv, akaze_results.csv,
    comparison_results.csv, adaptive_results.csv)
7.2 Save image outputs (Original, CLAHE, Matches, Inliers, Registered, Overlap/Blend)
7.3 Create final publication-grade graphs
"""

import sys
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
from src.phase5_evaluation.phase5_evaluation import calculate_reprojection_rmse
from src.phase6_adaptive_selection.phase6_adaptive_selection import (
    extract_pair_metadata,
    select_matching_configuration,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("Phase7_Results")

RESULTS_DIR = PROJECT_ROOT / "results"
RESULTS_IMAGES_DIR = RESULTS_DIR / "images"
RESULTS_GRAPHS_DIR = RESULTS_DIR / "graphs"


# ----------------------------------------------------------------------
# 7.1 & 7.2 EXECUTE PIPELINE & SAVE CSVs AND IMAGES
# ----------------------------------------------------------------------
def generate_and_save_all_results():
    """
    Executes full pipeline across all pairs, saving:
    1. sift_results.csv
    2. akaze_results.csv
    3. comparison_results.csv
    4. adaptive_results.csv
    5. Clean image directory with all intermediate and registered outputs.
    """
    print("=" * 65)
    print("PHASE 7 — COMPREHENSIVE RESULTS COMPILATION & VISUALIZATION")
    print("=" * 65)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_GRAPHS_DIR.mkdir(parents=True, exist_ok=True)

    modalities = ["IIRS", "ohrc"]
    all_experiments = []
    adaptive_records = []

    for mod in modalities:
        folder = DATA_DIR / mod
        if not folder.exists():
            continue

        pairs = get_image_pairs(folder)
        print(f"\nProcessing modality {mod.upper()} ({len(pairs)} pairs)...")

        for p in pairs:
            pair_id = p["key"]
            print(f"\n--- Processing Pair: {pair_id} ---")

            # Extract metadata and get adaptive choice
            meta = extract_pair_metadata(p, mod)
            decision = select_matching_configuration(meta)

            # Preprocessing (Phase 2)
            pair_img_dir = RESULTS_IMAGES_DIR / pair_id
            pair_img_dir.mkdir(parents=True, exist_ok=True)

            prep = preprocess_pair(p, mod, output_base_dir=pair_img_dir, save_images=True)

            # Run 4 Configurations
            configs = [
                ("SIFT", False),
                ("SIFT", True),
                ("AKAZE", False),
                ("AKAZE", True),
            ]

            for method, use_clahe in configs:
                clahe_str = "ON" if use_clahe else "OFF"
                clahe_key = "with_clahe" if use_clahe else "without_clahe"

                src_img = prep["source"][clahe_key]
                ref_img = prep["reference"][clahe_key]

                # Match
                match_res = run_feature_matching(
                    src_img,
                    ref_img,
                    method=method,
                    use_clahe=use_clahe,
                    pair_id=pair_id,
                    output_dir=pair_img_dir,
                    save_viz=True,
                )

                # Register
                reg_res = run_image_registration(
                    src_img,
                    ref_img,
                    match_res["good_matches"],
                    match_res["keypoints_source"],
                    match_res["keypoints_reference"],
                    method=method,
                    use_clahe=use_clahe,
                    pair_id=pair_id,
                    output_dir=pair_img_dir,
                    save_viz=True,
                )

                # Save registered images & blends
                if reg_res["success"] and reg_res["registered_image"] is not None:
                    reg_out_path = pair_img_dir / f"{pair_id}_{method.lower()}_clahe_{clahe_str.lower()}_registered.png"
                    cv2.imwrite(str(reg_out_path), reg_res["registered_image"])

                    blend_out_path = pair_img_dir / f"{pair_id}_{method.lower()}_clahe_{clahe_str.lower()}_blend.png"
                    cv2.imwrite(str(blend_out_path), reg_res["blends"]["alpha_blend"])

                rmse = np.nan
                if reg_res["success"] and reg_res["status"].get("src_pts") is not None:
                    rmse = calculate_reprojection_rmse(
                        reg_res["homography"],
                        reg_res["status"]["src_pts"],
                        reg_res["status"]["dst_pts"],
                        mask=reg_res["mask"],
                    )

                m_m = match_res["metrics"]
                m_r = reg_res["metrics"]

                total_time = m_m["matching_time_seconds"] + m_r["registration_time_seconds"]

                rec = {
                    "Pair ID": pair_id,
                    "Modality": mod.upper(),
                    "Method": method,
                    "CLAHE": clahe_str,
                    "Keypoints (Source)": m_m["keypoint_count_source"],
                    "Keypoints (Ref)": m_m["keypoint_count_reference"],
                    "Keypoints (Total)": m_m["keypoint_count_total"],
                    "Total Matches": m_m["total_matches"],
                    "Good Matches": m_m["good_matches"],
                    "Inlier Count": m_r["inlier_count"],
                    "Inlier Ratio (%)": round(m_r["inlier_ratio"] * 100, 2),
                    "RMSE (px)": round(rmse, 4) if not np.isnan(rmse) else "N/A",
                    "RMSE_numeric": rmse,
                    "Total Time (s)": round(total_time, 3),
                    "Registration Status": "SUCCESS" if reg_res["success"] else "FAILED",
                }
                all_experiments.append(rec)

                # Check if this matches adaptive selection
                if method == decision["method"] and use_clahe == decision["use_clahe"]:
                    adapt_rec = rec.copy()
                    adapt_rec["Adaptive Strategy"] = "Adaptive (Metadata-Driven)"
                    adapt_rec["Incidence Angle (°)"] = meta["incidence_angle"] if meta["incidence_angle"] else "N/A"
                    adapt_rec["Selection Reason"] = decision["explanation"]
                    adaptive_records.append(adapt_rec)

    # 7.1 Save CSV files
    df_all = pd.DataFrame(all_experiments)

    # 1. Comparison results
    comp_csv = RESULTS_DIR / "comparison_results.csv"
    df_all.to_csv(comp_csv, index=False)
    print(f"\n✓ Saved comparison results: {comp_csv}")

    # 2. SIFT results
    df_sift = df_all[df_all["Method"] == "SIFT"]
    sift_csv = RESULTS_DIR / "sift_results.csv"
    df_sift.to_csv(sift_csv, index=False)
    print(f"✓ Saved SIFT results: {sift_csv}")

    # 3. AKAZE results
    df_akaze = df_all[df_all["Method"] == "AKAZE"]
    akaze_csv = RESULTS_DIR / "akaze_results.csv"
    df_akaze.to_csv(akaze_csv, index=False)
    print(f"✓ Saved AKAZE results: {akaze_csv}")

    # 4. Adaptive results
    df_adaptive = pd.DataFrame(adaptive_records)
    adapt_csv = RESULTS_DIR / "adaptive_results.csv"
    df_adaptive.to_csv(adapt_csv, index=False)
    print(f"✓ Saved Adaptive results: {adapt_csv}")

    # 7.3 Create final graphs
    create_publication_graphs(df_all, df_adaptive, RESULTS_GRAPHS_DIR)

    print("\n" + "=" * 65)
    print("PHASE 7 RESULTS & VISUALIZATIONS GENERATED SUCCESSFULLY")
    print(f"CSVs: {RESULTS_DIR}")
    print(f"Images: {RESULTS_IMAGES_DIR}")
    print(f"Graphs: {RESULTS_GRAPHS_DIR}")
    print("=" * 65)

    return df_all


# ----------------------------------------------------------------------
# 7.3 CREATE FINAL GRAPHS
# ----------------------------------------------------------------------
def create_publication_graphs(df_all, df_adaptive, graphs_dir):
    """
    Creates high-resolution comparison graphs.
    """
    graphs_dir = Path(graphs_dir)
    graphs_dir.mkdir(parents=True, exist_ok=True)

    df = df_all.copy()
    df["Config"] = df["Method"] + " (CLAHE " + df["CLAHE"] + ")"

    # 1. Metric Overview Bar Charts
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # A: Keypoints
    g_kp = df.groupby("Config", sort=False)["Keypoints (Total)"].mean()
    axes[0, 0].bar(g_kp.index, g_kp.values, color="#3498db", edgecolor="black")
    axes[0, 0].set_title("Average Total Keypoints Detected", fontweight="bold")
    axes[0, 0].set_ylabel("Keypoint Count")
    axes[0, 0].tick_params(axis="x", rotation=20)
    axes[0, 0].grid(axis="y", linestyle="--", alpha=0.5)

    # B: Good Matches
    g_gm = df.groupby("Config", sort=False)["Good Matches"].mean()
    axes[0, 1].bar(g_gm.index, g_gm.values, color="#9b59b6", edgecolor="black")
    axes[0, 1].set_title("Average Good Matches (Lowe's Ratio Test)", fontweight="bold")
    axes[0, 1].set_ylabel("Good Matches")
    axes[0, 1].tick_params(axis="x", rotation=20)
    axes[0, 1].grid(axis="y", linestyle="--", alpha=0.5)

    # C: Inlier Count
    g_in = df.groupby("Config", sort=False)["Inlier Count"].mean()
    axes[1, 0].bar(g_in.index, g_in.values, color="#2ecc71", edgecolor="black")
    axes[1, 0].set_title("Average MAGSAC Geometrically Consistent Inliers", fontweight="bold")
    axes[1, 0].set_ylabel("Inlier Count")
    axes[1, 0].tick_params(axis="x", rotation=20)
    axes[1, 0].grid(axis="y", linestyle="--", alpha=0.5)

    # D: Inlier Ratio
    g_ir = df.groupby("Config", sort=False)["Inlier Ratio (%)"].mean()
    axes[1, 1].bar(g_ir.index, g_ir.values, color="#e67e22", edgecolor="black")
    axes[1, 1].set_title("Average Inlier Ratio (%)", fontweight="bold")
    axes[1, 1].set_ylabel("Inlier Ratio (%)")
    axes[1, 1].tick_params(axis="x", rotation=20)
    axes[1, 1].grid(axis="y", linestyle="--", alpha=0.5)

    fig.suptitle("Core Performance Metrics Across 4 Configurations", fontsize=15, fontweight="bold")
    plt.tight_layout()

    out1 = graphs_dir / "final_4way_metric_comparison.png"
    fig.savefig(out1, dpi=180, bbox_inches="tight")
    plt.close(fig)

    # 2. Execution Time vs Inliers Tradeoff Chart
    fig2, ax = plt.subplots(figsize=(8, 5))
    g_time = df.groupby("Config", sort=False)["Total Time (s)"].mean()
    scatter_colors = ["#1f77b4", "#386cb0", "#e41a1c", "#f0027f"]

    for i, cfg in enumerate(g_in.index):
        ax.scatter(g_time[cfg], g_in[cfg], s=250, color=scatter_colors[i % len(scatter_colors)], label=cfg, edgecolors="black", zorder=3)
        ax.annotate(cfg, xy=(g_time[cfg], g_in[cfg]), xytext=(7, 4), textcoords="offset points", fontsize=9, fontweight="bold")

    ax.set_xlabel("Execution Time (seconds)", fontweight="bold")
    ax.set_ylabel("MAGSAC Inliers Count", fontweight="bold")
    ax.set_title("Accuracy vs Computational Efficiency Trade-off", fontsize=12, fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.6)
    plt.tight_layout()

    out2 = graphs_dir / "execution_vs_accuracy_tradeoff.png"
    fig2.savefig(out2, dpi=180, bbox_inches="tight")
    plt.close(fig2)

    logger.info(f"Generated publication graphs in {graphs_dir}")


# ----------------------------------------------------------------------
# CLI RUNNER
# ----------------------------------------------------------------------
def main():
    generate_and_save_all_results()


if __name__ == "__main__":
    main()
