"""
Phase 4.2 — Calculate Inlier Metrics
====================================
Computes:
4. Inlier Count (geometrically consistent matches)
5. Inlier Ratio (inliers / good_matches)
"""

import sys
from pathlib import Path

# Ensure capstone root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def calculate_inlier_metrics(good_matches, inlier_matches):
    """
    Computes Metrics 4 and 5:
    - Inlier Count
    - Inlier Ratio
    """
    inlier_count = len(inlier_matches) if inlier_matches else 0
    good_count = len(good_matches) if good_matches else 0

    inlier_ratio = (inlier_count / good_count) if good_count > 0 else 0.0

    return {
        "inlier_count": inlier_count,
        "inlier_ratio": inlier_ratio,
        "inlier_ratio_percentage": round(inlier_ratio * 100, 2),
    }


def main():
    print("=" * 65)
    print("PHASE 4.2 — CALCULATE INLIER METRICS")
    print("=" * 65)

    dummy_good = [1] * 80
    dummy_inliers = [1] * 32

    m = calculate_inlier_metrics(dummy_good, dummy_inliers)

    print("Phase 4 Metrics Verification:")
    print(f"  Metric 4 — Inlier Count: {m['inlier_count']}")
    print(f"  Metric 5 — Inlier Ratio: {m['inlier_ratio_percentage']}% ({m['inlier_ratio']:.4f})")
    print("\nPhase 4.2 completed successfully.")


if __name__ == "__main__":
    main()
