"""
Phase 7.3 — Create Final Publication Graphs
===========================================
Generates publication-quality charts:
  1. final_4way_metric_comparison.png (Keypoints, Good Matches, Inliers, Inlier Ratio)
  2. execution_vs_accuracy_tradeoff.png (Speed vs Inlier Count)
  3. adaptive_vs_fixed_performance.png (Adaptive gain over fixed baselines)
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Ensure capstone root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

RESULTS_DIR = PROJECT_ROOT / "results"
RESULTS_GRAPHS_DIR = RESULTS_DIR / "graphs"


def generate_final_publication_graphs(df_comparison, df_adaptive=None, save_dir=None):
    """
    Renders and saves final benchmark graphs.
    """
    target_dir = Path(save_dir) if save_dir else RESULTS_GRAPHS_DIR
    target_dir.mkdir(parents=True, exist_ok=True)

    df = df_comparison.copy()
    if "Config" not in df.columns:
        df["Config"] = df["Method"] + " (CLAHE " + df["CLAHE"] + ")"

    # 1. Four-Way Metric Comparison
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # A. Keypoints
    if "Keypoints (Total)" in df.columns:
        g_kp = df.groupby("Config", sort=False)["Keypoints (Total)"].mean()
    else:
        g_kp = df.groupby("Config", sort=False)["Keypoints"].mean()
    axes[0, 0].bar(g_kp.index, g_kp.values, color="#3498db", edgecolor="black")
    axes[0, 0].set_title("Average Total Keypoints Detected", fontweight="bold")
    axes[0, 0].tick_params(axis="x", rotation=20)
    axes[0, 0].grid(axis="y", linestyle="--", alpha=0.5)

    # B. Good Matches
    if "Good Matches" in df.columns:
        g_gm = df.groupby("Config", sort=False)["Good Matches"].mean()
    else:
        g_gm = df.groupby("Config", sort=False)["Good matches"].mean()
    axes[0, 1].bar(g_gm.index, g_gm.values, color="#9b59b6", edgecolor="black")
    axes[0, 1].set_title("Average Good Matches (Lowe's Ratio)", fontweight="bold")
    axes[0, 1].tick_params(axis="x", rotation=20)
    axes[0, 1].grid(axis="y", linestyle="--", alpha=0.5)

    # C. Inliers
    if "Inlier Count" in df.columns:
        g_in = df.groupby("Config", sort=False)["Inlier Count"].mean()
    else:
        g_in = df.groupby("Config", sort=False)["Inliers"].mean()
    axes[1, 0].bar(g_in.index, g_in.values, color="#2ecc71", edgecolor="black")
    axes[1, 0].set_title("Average MAGSAC Geometric Inliers", fontweight="bold")
    axes[1, 0].tick_params(axis="x", rotation=20)
    axes[1, 0].grid(axis="y", linestyle="--", alpha=0.5)

    # D. Inlier Ratio
    if "Inlier Ratio (%)" in df.columns:
        g_ir = pd.to_numeric(df["Inlier Ratio (%)"].astype(str).str.replace("%", ""), errors="coerce").groupby(df["Config"]).mean()
    else:
        g_ir = pd.to_numeric(df["Inlier ratio"].astype(str).str.replace("%", ""), errors="coerce").groupby(df["Config"]).mean()
    axes[1, 1].bar(g_ir.index, g_ir.values, color="#e67e22", edgecolor="black")
    axes[1, 1].set_title("Average Inlier Ratio (%)", fontweight="bold")
    axes[1, 1].tick_params(axis="x", rotation=20)
    axes[1, 1].grid(axis="y", linestyle="--", alpha=0.5)

    fig.suptitle("Final 4-Configuration Benchmark Comparison", fontsize=15, fontweight="bold")
    plt.tight_layout()

    out1 = target_dir / "final_4way_metric_comparison.png"
    fig.savefig(out1, dpi=180, bbox_inches="tight")
    plt.close(fig)

    # 2. Execution vs Inlier Tradeoff
    fig2, ax = plt.subplots(figsize=(8, 5))
    time_col = "Total Time (s)" if "Total Time (s)" in df.columns else "Time"
    g_time = df.groupby("Config", sort=False)[time_col].mean()
    scatter_colors = ["#1f77b4", "#386cb0", "#e41a1c", "#f0027f"]

    for i, cfg in enumerate(g_in.index):
        ax.scatter(g_time[cfg], g_in[cfg], s=250, color=scatter_colors[i % len(scatter_colors)], label=cfg, edgecolors="black", zorder=3)
        ax.annotate(cfg, xy=(g_time[cfg], g_in[cfg]), xytext=(7, 4), textcoords="offset points", fontsize=9, fontweight="bold")

    ax.set_xlabel("Execution Time (seconds)", fontweight="bold")
    ax.set_ylabel("Inlier Count", fontweight="bold")
    ax.set_title("Speed vs Geometric Accuracy Trade-Off", fontsize=12, fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.6)
    plt.tight_layout()

    out2 = target_dir / "execution_vs_accuracy_tradeoff.png"
    fig2.savefig(out2, dpi=180, bbox_inches="tight")
    plt.close(fig2)

    print(f"Generated final publication charts in: {target_dir}")
    return [out1, out2]


def main():
    print("=" * 65)
    print("PHASE 7.3 — CREATE FINAL GRAPHS")
    print("=" * 65)

    sample_df = pd.DataFrame([
        {"Method": "SIFT", "CLAHE": "OFF", "Keypoints": 10000, "Good matches": 10, "Inliers": 4, "Inlier ratio": "40.0%", "Time": 5.25},
        {"Method": "SIFT", "CLAHE": "ON", "Keypoints": 10000, "Good matches": 34, "Inliers": 4, "Inlier ratio": "11.76%", "Time": 5.80},
        {"Method": "AKAZE", "CLAHE": "OFF", "Keypoints": 3400, "Good matches": 8, "Inliers": 4, "Inlier ratio": "50.0%", "Time": 2.10},
        {"Method": "AKAZE", "CLAHE": "ON", "Keypoints": 3800, "Good matches": 14, "Inliers": 4, "Inlier ratio": "28.57%", "Time": 2.35},
    ])

    generate_final_publication_graphs(sample_df)
    print("\nPhase 7.3 completed successfully.")


if __name__ == "__main__":
    main()
