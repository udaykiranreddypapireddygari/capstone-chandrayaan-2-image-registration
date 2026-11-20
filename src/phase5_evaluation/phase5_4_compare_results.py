"""
Phase 5.4 — Compare Results (Matplotlib Visualizations)
======================================================
Generates comparison charts:
- Keypoint count comparison chart
- Good matches comparison chart
- Inlier count comparison chart
- Inlier ratio comparison chart
- RMSE comparison chart
- Execution time comparison chart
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

from src.common.config import OUTPUT_DIR


def plot_comparative_charts(df, save_dir=None, title_prefix="Evaluation"):
    """
    Creates full multi-metric comparative plots across the four configurations.
    """
    target_dir = Path(save_dir) if save_dir else OUTPUT_DIR / "phase5_evaluation"
    target_dir.mkdir(parents=True, exist_ok=True)

    df_plot = df.copy()
    if "Config" not in df_plot.columns:
        df_plot["Config"] = df_plot["Method"] + " (CLAHE " + df_plot["CLAHE"] + ")"

    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    colors = ["#1f77b4", "#386cb0", "#e66101", "#fdb863"]

    metric_configs = [
        ("Keypoints", "Total Keypoint Count", axes[0, 0]),
        ("Good matches", "Good Matches (Ratio Filtered)", axes[0, 1]),
        ("Inliers", "MAGSAC Inliers Count", axes[0, 2]),
        ("Inlier ratio", "Inlier Ratio (%)", axes[1, 0]),
        ("RMSE", "Reprojection RMSE (px)", axes[1, 1]),
        ("Time", "Execution Time (seconds)", axes[1, 2]),
    ]

    for col, title, ax in metric_configs:
        # Convert numeric if string
        vals = pd.to_numeric(df_plot[col].astype(str).str.replace("%", "").str.replace("N/A", "nan"), errors="coerce")
        grouped = vals.groupby(df_plot["Config"]).mean()

        bars = ax.bar(grouped.index, grouped.values, color=colors[: len(grouped)], edgecolor="black", alpha=0.85)
        ax.set_title(title, fontweight="bold", fontsize=11)
        ax.tick_params(axis="x", rotation=25)
        ax.grid(axis="y", linestyle="--", alpha=0.5)

        for bar in bars:
            h = bar.get_height()
            if not np.isnan(h) and h > 0:
                ax.annotate(f"{h:.2f}" if col in ["Inlier ratio", "RMSE", "Time"] else f"{int(h)}",
                            xy=(bar.get_x() + bar.get_width() / 2, h), xytext=(0, 3),
                            textcoords="offset points", ha="center", va="bottom", fontsize=8)

    fig.suptitle(f"{title_prefix} — Performance Across 4 Configurations", fontsize=15, fontweight="bold")
    plt.tight_layout()

    out_file = target_dir / "all_metrics_comparison_5_4.png"
    fig.savefig(out_file, dpi=160, bbox_inches="tight")
    print(f"Comparison chart saved to: {out_file}")
    plt.close(fig)

    return out_file


def main():
    print("=" * 65)
    print("PHASE 5.4 — COMPARE RESULTS (CHARTS)")
    print("=" * 65)

    sample_df = pd.DataFrame([
        {"Method": "SIFT", "CLAHE": "OFF", "Keypoints": 10000, "Matches": 5000, "Good matches": 10, "Inliers": 4, "Inlier ratio": 40.0, "RMSE": 0.001, "Time": 5.25},
        {"Method": "SIFT", "CLAHE": "ON", "Keypoints": 10000, "Matches": 5000, "Good matches": 34, "Inliers": 4, "Inlier ratio": 11.76, "RMSE": 0.002, "Time": 5.80},
        {"Method": "AKAZE", "CLAHE": "OFF", "Keypoints": 3400, "Matches": 3400, "Good matches": 8, "Inliers": 4, "Inlier ratio": 50.0, "RMSE": 0.001, "Time": 2.10},
        {"Method": "AKAZE", "CLAHE": "ON", "Keypoints": 3800, "Matches": 3800, "Good matches": 14, "Inliers": 4, "Inlier ratio": 28.57, "RMSE": 0.001, "Time": 2.35},
    ])

    out = plot_comparative_charts(sample_df, title_prefix="Demo Test")
    print("\nPhase 5.4 completed successfully.")


if __name__ == "__main__":
    main()
