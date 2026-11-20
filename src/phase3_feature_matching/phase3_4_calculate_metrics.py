"""
Phase 3.4 — Calculate First Three Metrics
=========================================
Computes:
1. Keypoint Count (Source, Reference, Total)
2. Total Matches (Initial correspondences)
3. Good Matches (Filtered by ratio test)
"""

import sys
from pathlib import Path

# Ensure capstone root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def calculate_phase3_metrics(keypoints_src, keypoints_ref, raw_matches, good_matches):
    """
    Computes Metrics 1, 2, and 3:
    - Keypoint Count
    - Total Matches
    - Good Matches
    """
    count_src = len(keypoints_src) if keypoints_src else 0
    count_ref = len(keypoints_ref) if keypoints_ref else 0
    total_kp = count_src + count_ref
    total_matches = len(raw_matches)
    good_matches_count = len(good_matches)

    match_ratio = (good_matches_count / total_matches) if total_matches > 0 else 0.0

    return {
        "keypoint_count_source": count_src,
        "keypoint_count_reference": count_ref,
        "keypoint_count_total": total_kp,
        "total_matches": total_matches,
        "good_matches": good_matches_count,
        "match_ratio": match_ratio,
    }


def main():
    print("=" * 65)
    print("PHASE 3.4 — CALCULATE FIRST THREE METRICS")
    print("=" * 65)

    dummy_kp_s = [1] * 5000
    dummy_kp_r = [1] * 4800
    dummy_raw = [1] * 5000
    dummy_good = [1] * 120

    metrics = calculate_phase3_metrics(dummy_kp_s, dummy_kp_r, dummy_raw, dummy_good)

    print("Phase 3 Metrics Calculation Verification:")
    print(f"  Metric 1 — Keypoint Count: Source={metrics['keypoint_count_source']}, Ref={metrics['keypoint_count_reference']}, Total={metrics['keypoint_count_total']}")
    print(f"  Metric 2 — Total Matches:  {metrics['total_matches']}")
    print(f"  Metric 3 — Good Matches:   {metrics['good_matches']} (Ratio: {metrics['match_ratio']:.2%})")
    print("\nPhase 3.4 completed successfully.")


if __name__ == "__main__":
    main()
