"""
Phase 6.4 — Compare Adaptive and Fixed Methods
==============================================
Runs comparative evaluation on the same pair:
  1. Fixed SIFT (CLAHE OFF)
  2. Fixed AKAZE (CLAHE OFF)
  3. Adaptive Selection (Metadata-Driven)
"""

import sys
from pathlib import Path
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
from src.phase6_adaptive_selection.phase6_2_selection_rules import evaluate_selection_rules
from src.phase6_adaptive_selection.phase6_3_read_metadata import read_lighting_metadata


def compare_strategies_on_pair(pair_dict, modality):
    """
    Evaluates Fixed SIFT, Fixed AKAZE, and Adaptive Selection on one pair.
    """
    pair_id = pair_dict["key"]
    meta = read_lighting_metadata(pair_dict, modality)
    decision = evaluate_selection_rules(modality, meta["incidence_angle"], meta["sun_elevation"])

    prep = preprocess_pair(pair_dict, modality, save_images=False)

    strategies = [
        {"strategy": "Fixed SIFT", "method": "SIFT", "clahe": False},
        {"strategy": "Fixed AKAZE", "method": "AKAZE", "clahe": False},
        {"strategy": "Adaptive Selection", "method": decision["chosen_method"], "clahe": decision["use_clahe"]},
    ]

    records = []
    for s in strategies:
        strat_name = s["strategy"]
        method = s["method"]
        use_clahe = s["clahe"]
        clahe_key = "with_clahe" if use_clahe else "without_clahe"

        s_img = prep["source"][clahe_key]
        r_img = prep["reference"][clahe_key]

        m_res = run_feature_matching(s_img, r_img, method=method, use_clahe=use_clahe, save_viz=False)
        r_res = run_image_registration(
            s_img,
            r_img,
            m_res["good_matches"],
            m_res["keypoints_source"],
            m_res["keypoints_reference"],
            method=method,
            use_clahe=use_clahe,
            save_viz=False,
        )

        records.append({
            "Pair ID": pair_id,
            "Modality": modality.upper(),
            "Strategy": strat_name,
            "Config": f"{method} (CLAHE {'ON' if use_clahe else 'OFF'})",
            "Inliers": r_res["metrics"]["inlier_count"],
            "Inlier Ratio (%)": round(r_res["metrics"]["inlier_ratio"] * 100, 2),
            "Success": r_res["success"],
            "Rationale": decision["rationale"] if strat_name == "Adaptive Selection" else "Fixed Baseline",
        })

    return records


def main():
    print("=" * 65)
    print("PHASE 6.4 — COMPARE ADAPTIVE AND FIXED METHODS")
    print("=" * 65)

    pairs = get_image_pairs(DATA_DIR / "ohrc")
    if not pairs:
        print("No OHRC pairs found.")
        return

    sample = pairs[0]
    records = compare_strategies_on_pair(sample, "ohrc")
    df = pd.DataFrame(records)

    print("\nComparison Results:")
    print(df[["Strategy", "Config", "Inliers", "Inlier Ratio (%)", "Success"]].to_string(index=False))
    print("\nPhase 6.4 completed successfully.")


if __name__ == "__main__":
    main()
