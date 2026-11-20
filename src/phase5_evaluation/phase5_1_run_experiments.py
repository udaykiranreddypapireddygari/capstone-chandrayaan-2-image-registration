"""
Phase 5.1 — Run Four Registration Experiments
=============================================
Runs all 4 combinations on the same image pair:
  Experiment 1: SIFT + CLAHE OFF
  Experiment 2: SIFT + CLAHE ON
  Experiment 3: AKAZE + CLAHE OFF
  Experiment 4: AKAZE + CLAHE ON
"""

import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd

# Ensure capstone root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.common.config import DATA_DIR, OUTPUT_DIR
from src.phase1_setup.phase1_data_loading import get_image_pairs
from src.phase2_preprocessing.phase2_preprocessing import preprocess_pair
from src.phase3_feature_matching.phase3_feature_matching import run_feature_matching
from src.phase4_registration.phase4_registration import run_image_registration


def run_four_experiments_on_pair(preprocessed_data, pair_id, modality="OHRC"):
    """
    Executes all 4 experiments:
      1. SIFT (CLAHE OFF)
      2. SIFT (CLAHE ON)
      3. AKAZE (CLAHE OFF)
      4. AKAZE (CLAHE ON)
    """
    experiments = [
        {"method": "SIFT", "clahe": False, "name": "SIFT (CLAHE OFF)"},
        {"method": "SIFT", "clahe": True, "name": "SIFT (CLAHE ON)"},
        {"method": "AKAZE", "clahe": False, "name": "AKAZE (CLAHE OFF)"},
        {"method": "AKAZE", "clahe": True, "name": "AKAZE (CLAHE ON)"},
    ]

    results = []

    for exp in experiments:
        method = exp["method"]
        use_clahe = exp["clahe"]
        clahe_key = "with_clahe" if use_clahe else "without_clahe"

        s_img = preprocessed_data["source"][clahe_key]
        r_img = preprocessed_data["reference"][clahe_key]

        start_time = time.perf_counter()

        match_res = run_feature_matching(s_img, r_img, method=method, use_clahe=use_clahe, save_viz=False)
        reg_res = run_image_registration(
            s_img,
            r_img,
            match_res["good_matches"],
            match_res["keypoints_source"],
            match_res["keypoints_reference"],
            method=method,
            use_clahe=use_clahe,
            save_viz=False,
        )

        total_time = time.perf_counter() - start_time

        results.append({
            "Pair ID": pair_id,
            "Modality": modality.upper(),
            "Experiment": exp["name"],
            "Method": method,
            "CLAHE": "ON" if use_clahe else "OFF",
            "match_result": match_res,
            "registration_result": reg_res,
            "total_execution_time": total_time,
        })

    return results


def main():
    print("=" * 65)
    print("PHASE 5.1 — RUN FOUR EXPERIMENTS")
    print("=" * 65)

    pairs = get_image_pairs(DATA_DIR / "ohrc")
    if not pairs:
        print("No OHRC pairs found.")
        return

    sample = pairs[0]
    prep = preprocess_pair(sample, "ohrc", save_images=False)

    print(f"Executing 4 experiments on pair: {sample['key']}...")
    res = run_four_experiments_on_pair(prep, sample["key"], "ohrc")

    for r in res:
        m = r["match_result"]["metrics"]
        reg = r["registration_result"]["metrics"]
        print(f"\n[{r['Experiment']}]")
        print(f"  Keypoints Total: {m['keypoint_count_total']}, Good Matches: {m['good_matches']}")
        print(f"  Inliers: {reg['inlier_count']} ({reg['inlier_ratio']*100:.2f}%)")
        print(f"  Execution Time: {r['total_execution_time']:.2f}s")

    print("\nPhase 5.1 completed successfully.")


if __name__ == "__main__":
    main()
