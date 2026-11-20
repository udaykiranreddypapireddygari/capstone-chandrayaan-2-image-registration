"""
Chandrayaan-2 to LRO Lunar Image Registration Pipeline
======================================================
Master CLI runner orchestrating all project phases and subphases:

Phases:
  Phase 1: Project Setup and Data Loading (1.1, 1.2, 1.3)
  Phase 2: Image Preprocessing (2.1, 2.2, 2.3, 2.4)
  Phase 3: SIFT and AKAZE Feature Matching (3.1, 3.2, 3.3, 3.4, 3.5)
  Phase 4: MAGSAC and Image Registration (4.1, 4.2, 4.3, 4.4, 4.5)
  Phase 5: Comparative Performance Evaluation (5.1, 5.2, 5.3, 5.4)
  Phase 6: Metadata-Based Adaptive Selection (6.1, 6.2, 6.3, 6.4)
  Phase 7: Results and Visualization (7.1, 7.2, 7.3)
  Phase 8: Streamlit Application and Final Testing (8.1, 8.2, 8.3, 8.4)

Usage Examples:
  python main.py --all                    # Run all phases 2 through 7 end-to-end
  python main.py --test-single            # Test complete pipeline on 1 pair
  python main.py --phase 2                # Run entire Phase 2
  python main.py --subphase 2.1           # Run Subphase 2.1 (Convert image formats)
  python main.py --subphase 3.1           # Run Subphase 3.1 (SIFT feature detector)
  python main.py --subphase 4.1           # Run Subphase 4.1 (MAGSAC homography)
  python main.py --subphase 8.4           # Run Subphase 8.4 (Full automated system tests)
"""

import sys
import argparse
import subprocess
from pathlib import Path
import numpy as np

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.common.config import DATA_DIR, OUTPUT_DIR
from src.phase1_setup.phase1_data_loading import get_image_pairs

# Subphase dispatcher mapping
SUBPHASE_MAP = {
    # Phase 2
    "2.1": "src.phase2_preprocessing.phase2_1_convert_formats",
    "2.2": "src.phase2_preprocessing.phase2_2_prepare_regions",
    "2.3": "src.phase2_preprocessing.phase2_3_apply_clahe",
    "2.4": "src.phase2_preprocessing.phase2_4_display_results",
    # Phase 3
    "3.1": "src.phase3_feature_matching.phase3_1_sift",
    "3.2": "src.phase3_feature_matching.phase3_2_akaze",
    "3.3": "src.phase3_feature_matching.phase3_3_filter_matches",
    "3.4": "src.phase3_feature_matching.phase3_4_calculate_metrics",
    "3.5": "src.phase3_feature_matching.phase3_5_display_matches",
    # Phase 4
    "4.1": "src.phase4_registration.phase4_1_apply_magsac",
    "4.2": "src.phase4_registration.phase4_2_calculate_metrics",
    "4.3": "src.phase4_registration.phase4_3_estimate_transformation",
    "4.4": "src.phase4_registration.phase4_4_generate_registered_image",
    "4.5": "src.phase4_registration.phase4_5_display_results",
    # Phase 5
    "5.1": "src.phase5_evaluation.phase5_1_run_experiments",
    "5.2": "src.phase5_evaluation.phase5_2_calculate_7_metrics",
    "5.3": "src.phase5_evaluation.phase5_3_store_results",
    "5.4": "src.phase5_evaluation.phase5_4_compare_results",
    # Phase 6
    "6.1": "src.phase6_adaptive_selection.phase6_1_study_results",
    "6.2": "src.phase6_adaptive_selection.phase6_2_selection_rules",
    "6.3": "src.phase6_adaptive_selection.phase6_3_read_metadata",
    "6.4": "src.phase6_adaptive_selection.phase6_4_compare_adaptive_fixed",
    # Phase 7
    "7.1": "src.phase7_results.phase7_1_save_experiment_results",
    "7.2": "src.phase7_results.phase7_2_save_image_outputs",
    "7.3": "src.phase7_results.phase7_3_create_final_graphs",
    # Phase 8
    "8.1": "src.phase8_streamlit.phase8_1_create_interface",
    "8.2": "src.phase8_streamlit.phase8_2_display_results",
    "8.3": "src.phase8_streamlit.phase8_3_display_metrics",
    "8.4": "src.phase8_streamlit.phase8_4_test_complete_system",
}


def run_subphase(subphase_id):
    """
    Imports and runs a specific subphase module.
    """
    if subphase_id not in SUBPHASE_MAP:
        print(f"Error: Unknown subphase '{subphase_id}'. Available: {sorted(SUBPHASE_MAP.keys())}")
        return

    mod_name = SUBPHASE_MAP[subphase_id]
    print(f"\n" + "=" * 70)
    print(f"RUNNING SUBPHASE {subphase_id} ({mod_name})")
    print("=" * 70)

    import importlib
    mod = importlib.import_module(mod_name)
    if hasattr(mod, "main"):
        mod.main()
    else:
        print(f"Subphase module {mod_name} loaded successfully.")


def test_single_pair():
    """
    Test complete pipeline on just one image pair before full batch processing.
    """
    print("\n" + "=" * 70)
    print("TESTING FULL REGISTRATION PIPELINE ON SINGLE IMAGE PAIR")
    print("=" * 70)

    from src.phase2_preprocessing.phase2_preprocessing import preprocess_pair
    from src.phase3_feature_matching.phase3_feature_matching import run_feature_matching
    from src.phase4_registration.phase4_registration import run_image_registration
    from src.phase5_evaluation.phase5_evaluation import calculate_reprojection_rmse
    from src.phase6_adaptive_selection.phase6_adaptive_selection import (
        extract_pair_metadata,
        select_matching_configuration,
    )

    pairs = get_image_pairs(DATA_DIR / "ohrc")
    if not pairs:
        print("No OHRC image pairs found.")
        return

    sample = pairs[0]
    print(f"\n1. Selected Pair: {sample['key']}")

    # 1. Metadata & Adaptive Decision
    meta = extract_pair_metadata(sample, "ohrc")
    decision = select_matching_configuration(meta)
    print(f"2. Extracted Metadata: Solar Incidence={meta.get('incidence_angle')}°, Azimuth={meta.get('sun_azimuth')}°")
    print(f"3. Adaptive Recommendation: {decision['configuration_label']}")
    print(f"   Reason: {decision['explanation']}")

    # 2. Phase 2 Preprocessing
    print("\n4. Running Phase 2 Preprocessing...")
    test_out = OUTPUT_DIR / "test_single_pair"
    test_out.mkdir(parents=True, exist_ok=True)
    prep = preprocess_pair(sample, "ohrc", output_base_dir=test_out, save_images=True)

    # 3. Phase 3 Feature Matching
    chosen_method = decision["method"]
    use_clahe = decision["use_clahe"]
    clahe_key = "with_clahe" if use_clahe else "without_clahe"

    src_img = prep["source"][clahe_key]
    ref_img = prep["reference"][clahe_key]

    print(f"\n5. Running Phase 3 Feature Matching ({chosen_method}, CLAHE {'ON' if use_clahe else 'OFF'})...")
    match_res = run_feature_matching(
        src_img,
        ref_img,
        method=chosen_method,
        use_clahe=use_clahe,
        pair_id=sample["key"],
        output_dir=test_out,
        save_viz=True,
    )

    # 4. Phase 4 Registration
    print("\n6. Running Phase 4 MAGSAC Registration...")
    reg_res = run_image_registration(
        src_img,
        ref_img,
        match_res["good_matches"],
        match_res["keypoints_source"],
        match_res["keypoints_reference"],
        method=chosen_method,
        use_clahe=use_clahe,
        pair_id=sample["key"],
        output_dir=test_out,
        save_viz=True,
    )

    rmse = np.nan
    if reg_res["success"] and reg_res["status"].get("src_pts") is not None:
        rmse = calculate_reprojection_rmse(
            reg_res["homography"],
            reg_res["status"]["src_pts"],
            reg_res["status"]["dst_pts"],
            mask=reg_res["mask"],
        )

    # 5. Core Metrics Summary
    m_match = match_res["metrics"]
    m_reg = reg_res["metrics"]
    total_time = m_match["matching_time_seconds"] + m_reg["registration_time_seconds"]

    print("\n" + "=" * 70)
    print("SINGLE PAIR TEST RESULTS (7 CORE METRICS):")
    print("=" * 70)
    print(f"  1. Keypoint Count (Source / Ref / Total) : {m_match['keypoint_count_source']} / {m_match['keypoint_count_reference']} / {m_match['keypoint_count_total']}")
    print(f"  2. Total Initial Matches                 : {m_match['total_matches']}")
    print(f"  3. Good Matches (Lowe's Ratio Test)      : {m_match['good_matches']}")
    print(f"  4. Inlier Count (MAGSAC Verified)        : {m_reg['inlier_count']}")
    print(f"  5. Inlier Ratio                          : {m_reg['inlier_ratio']*100:.2f}%")
    print(f"  6. Reprojection RMSE                     : {rmse:.4f} pixels" if not np.isnan(rmse) else "  6. Reprojection RMSE                     : N/A")
    print(f"  7. Total Pipeline Execution Time         : {total_time:.3f} seconds")
    print(f"  Registration Status                      : {'SUCCESS' if reg_res['success'] else 'FAILED'}")
    print(f"  Output Artifacts Saved to                : {test_out}")
    print("=" * 70)


def run_phase(phase_num):
    """
    Executes a complete phase module.
    """
    if phase_num == 1:
        from src.phase1_setup.phase1_data_loading import main as p1_main
        p1_main()
    elif phase_num == 2:
        from src.phase2_preprocessing.phase2_preprocessing import main as p2_main
        p2_main()
    elif phase_num == 3:
        from src.phase3_feature_matching.phase3_feature_matching import main as p3_main
        p3_main()
    elif phase_num == 4:
        from src.phase4_registration.phase4_registration import main as p4_main
        p4_main()
    elif phase_num == 5:
        from src.phase5_evaluation.phase5_evaluation import main as p5_main
        p5_main()
    elif phase_num == 6:
        from src.phase6_adaptive_selection.phase6_adaptive_selection import main as p6_main
        p6_main()
    elif phase_num == 7:
        from src.phase7_results.phase7_results import main as p7_main
        p7_main()
    elif phase_num == 8:
        print("Launching Streamlit Application...")
        subprocess.run(["streamlit", "run", str(PROJECT_ROOT / "app.py")])


def main():
    parser = argparse.ArgumentParser(description="Chandrayaan-2 Lunar Image Registration Pipeline")
    parser.add_argument("--all", action="store_true", help="Run full pipeline (Phases 2-7)")
    parser.add_argument("--phase", type=int, choices=range(1, 9), help="Run a specific phase (1 to 8)")
    parser.add_argument("--subphase", type=str, help="Run an exact subphase (e.g. 2.1, 3.1, 4.1, etc.)")
    parser.add_argument("--test-single", action="store_true", help="Test full registration on one pair")

    args = parser.parse_args()

    if args.subphase:
        run_subphase(args.subphase)
    elif args.test_single:
        test_single_pair()
    elif args.phase:
        run_phase(args.phase)
    elif args.all:
        print("\n" + "=" * 70)
        print("RUNNING COMPLETE PIPELINE (PHASES 2 THROUGH 7)")
        print("=" * 70)
        for p in range(2, 8):
            run_phase(p)
        print("\n" + "=" * 70)
        print("ALL PIPELINE PHASES COMPLETED SUCCESSFULLY!")
        print("=" * 70)
    else:
        # Default action: run test_single_pair and display help
        test_single_pair()
        print("\nUse --subphase <id> (e.g. 2.1, 3.1, 4.1) or --all to run full batch.")


if __name__ == "__main__":
    main()
