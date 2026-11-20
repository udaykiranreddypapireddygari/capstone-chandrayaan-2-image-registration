"""
Phase 7.1 — Save Experiment Results to CSV
==========================================
Saves structured experiment results into results/:
  - sift_results.csv
  - akaze_results.csv
  - comparison_results.csv
  - adaptive_results.csv
"""

import sys
from pathlib import Path
import pandas as pd

# Ensure capstone root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

RESULTS_DIR = PROJECT_ROOT / "results"


def save_csv_results(all_records, adaptive_records, save_dir=None):
    """
    Splits records into SIFT, AKAZE, comparison, and adaptive CSVs.
    """
    target_dir = Path(save_dir) if save_dir else RESULTS_DIR
    target_dir.mkdir(parents=True, exist_ok=True)

    df_all = pd.DataFrame(all_records)
    df_adapt = pd.DataFrame(adaptive_records)

    # 1. Comparison results
    p_comp = target_dir / "comparison_results.csv"
    df_all.to_csv(p_comp, index=False)

    # 2. SIFT results
    df_sift = df_all[df_all["Method"] == "SIFT"] if "Method" in df_all.columns else df_all
    p_sift = target_dir / "sift_results.csv"
    df_sift.to_csv(p_sift, index=False)

    # 3. AKAZE results
    df_akaze = df_all[df_all["Method"] == "AKAZE"] if "Method" in df_all.columns else df_all
    p_akaze = target_dir / "akaze_results.csv"
    df_akaze.to_csv(p_akaze, index=False)

    # 4. Adaptive results
    p_adapt = target_dir / "adaptive_results.csv"
    df_adapt.to_csv(p_adapt, index=False)

    print("Saved CSV Reports:")
    print(f"  Comparison: {p_comp}")
    print(f"  SIFT:       {p_sift}")
    print(f"  AKAZE:      {p_akaze}")
    print(f"  Adaptive:   {p_adapt}")

    return {"comparison": p_comp, "sift": p_sift, "akaze": p_akaze, "adaptive": p_adapt}


def main():
    print("=" * 65)
    print("PHASE 7.1 — SAVE EXPERIMENT RESULTS TO CSV")
    print("=" * 65)

    sample_all = [
        {"Pair ID": "pair_1", "Method": "SIFT", "CLAHE": "OFF", "Inliers": 4, "Time": 5.2},
        {"Pair ID": "pair_1", "Method": "SIFT", "CLAHE": "ON", "Inliers": 4, "Time": 5.8},
        {"Pair ID": "pair_1", "Method": "AKAZE", "CLAHE": "OFF", "Inliers": 4, "Time": 2.1},
        {"Pair ID": "pair_1", "Method": "AKAZE", "CLAHE": "ON", "Inliers": 4, "Time": 2.4},
    ]

    sample_adapt = [
        {"Pair ID": "pair_1", "Method": "SIFT", "CLAHE": "OFF", "Inliers": 4, "Time": 5.2, "Strategy": "Adaptive"},
    ]

    save_csv_results(sample_all, sample_adapt)
    print("\nPhase 7.1 completed successfully.")


if __name__ == "__main__":
    main()
