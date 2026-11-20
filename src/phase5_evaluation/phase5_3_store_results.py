"""
Phase 5.3 — Store Results (Pandas DataFrame & CSV)
=================================================
- Use Pandas to structure results into a clean evaluation table.
- Table columns:
    Method | CLAHE | Keypoints | Matches | Good matches | Inliers | Inlier ratio | RMSE | Time
- Saves CSV to results/ and outputs/
"""

import sys
from pathlib import Path
import pandas as pd

# Ensure capstone root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.common.config import OUTPUT_DIR

RESULTS_DIR = PROJECT_ROOT / "results"


def store_evaluation_table(records, csv_filename="phase5_results_table.csv", save_dir=None):
    """
    Takes records list and converts to Pandas DataFrame, sorting and saving to CSV.
    """
    df = pd.DataFrame(records)

    target_dir = Path(save_dir) if save_dir else RESULTS_DIR
    target_dir.mkdir(parents=True, exist_ok=True)

    csv_path = target_dir / csv_filename
    df.to_csv(csv_path, index=False)
    print(f"Results table successfully saved to: {csv_path}")

    return df, csv_path


def main():
    print("=" * 65)
    print("PHASE 5.3 — STORE RESULTS IN PANDAS TABLE")
    print("=" * 65)

    sample_records = [
        {"Method": "SIFT", "CLAHE": "OFF", "Keypoints": 10000, "Matches": 5000, "Good matches": 10, "Inliers": 4, "Inlier ratio": "40.0%", "RMSE": 0.001, "Time": 5.25},
        {"Method": "SIFT", "CLAHE": "ON", "Keypoints": 10000, "Matches": 5000, "Good matches": 34, "Inliers": 4, "Inlier ratio": "11.76%", "RMSE": 0.002, "Time": 5.80},
        {"Method": "AKAZE", "CLAHE": "OFF", "Keypoints": 3400, "Matches": 3400, "Good matches": 8, "Inliers": 4, "Inlier ratio": "50.0%", "RMSE": 0.001, "Time": 2.10},
        {"Method": "AKAZE", "CLAHE": "ON", "Keypoints": 3800, "Matches": 3800, "Good matches": 14, "Inliers": 4, "Inlier ratio": "28.57%", "RMSE": 0.001, "Time": 2.35},
    ]

    df, path = store_evaluation_table(sample_records, csv_filename="demo_5_3_table.csv")
    print("\nFormatted Pandas Table:")
    print(df.to_string(index=False))
    print("\nPhase 5.3 completed successfully.")


if __name__ == "__main__":
    main()
