"""
Phase 5.2 — Calculate All 7 Core Metrics
========================================
1. Keypoint Count (Source, Reference, Total)
2. Total Matches (Initial matches)
3. Good Matches (Filtered matches)
4. Inlier Count (MAGSAC inliers)
5. Inlier Ratio (Inliers / Good Matches)
6. RMSE (Reprojection RMSE on verified correspondences)
7. Total Execution Time (Matching + Registration pipeline)
"""

import sys
from pathlib import Path
import numpy as np

# Ensure capstone root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def compute_reprojection_rmse(H, src_pts, dst_pts, mask=None):
    """
    Calculates Root Mean Square Error (RMSE) of homography transfer on inliers.
    """
    if H is None or src_pts is None or dst_pts is None:
        return np.nan

    src = np.asarray(src_pts).reshape(-1, 2)
    dst = np.asarray(dst_pts).reshape(-1, 2)

    if mask is not None:
        mask_arr = np.asarray(mask).ravel().astype(bool)
        src = src[mask_arr]
        dst = dst[mask_arr]

    if len(src) == 0:
        return np.nan

    ones = np.ones((len(src), 1), dtype=np.float32)
    src_homo = np.hstack([src, ones])

    projected = (H @ src_homo.T).T
    z = projected[:, 2:3]
    z[np.abs(z) < 1e-10] = 1e-10
    projected_2d = projected[:, :2] / z

    errors = np.linalg.norm(projected_2d - dst, axis=1)
    rmse = float(np.sqrt(np.mean(errors**2)))
    return rmse


def compile_7_core_metrics(
    match_metrics,
    reg_metrics,
    H,
    src_pts,
    dst_pts,
    mask,
    total_time_seconds,
):
    """
    Assembles the 7 core standardized metrics into a single dictionary.
    """
    rmse = compute_reprojection_rmse(H, src_pts, dst_pts, mask=mask)

    return {
        "Metric 1 - Keypoints (Total)": match_metrics["keypoint_count_total"],
        "Metric 1a - Keypoints (Source)": match_metrics["keypoint_count_source"],
        "Metric 1b - Keypoints (Ref)": match_metrics["keypoint_count_reference"],
        "Metric 2 - Total Matches": match_metrics["total_matches"],
        "Metric 3 - Good Matches": match_metrics["good_matches"],
        "Metric 4 - Inlier Count": reg_metrics["inlier_count"],
        "Metric 5 - Inlier Ratio (%)": round(reg_metrics["inlier_ratio"] * 100, 2),
        "Metric 6 - RMSE (pixels)": round(rmse, 4) if not np.isnan(rmse) else "N/A",
        "Metric 6_numeric": rmse,
        "Metric 7 - Total Time (s)": round(total_time_seconds, 3),
        "RMSE_Type": "Inlier Transfer Reprojection RMSE",
    }


def main():
    print("=" * 65)
    print("PHASE 5.2 — CALCULATE ALL 7 CORE METRICS")
    print("=" * 65)

    dummy_match_m = {
        "keypoint_count_total": 10000,
        "keypoint_count_source": 5000,
        "keypoint_count_reference": 5000,
        "total_matches": 5000,
        "good_matches": 35,
    }

    dummy_reg_m = {
        "inlier_count": 12,
        "inlier_ratio": 12 / 35,
    }

    src = np.array([[10, 10], [100, 10], [100, 100], [10, 100]], dtype=float)
    dst = src + 2.0  # slight shift
    H = np.array([[1, 0, 2], [0, 1, 2], [0, 0, 1]], dtype=float)
    mask = [1, 1, 1, 1]

    metrics = compile_7_core_metrics(dummy_match_m, dummy_reg_m, H, src, dst, mask, 4.25)

    print("Compiled 7 Core Metrics Summary:")
    for k, v in metrics.items():
        print(f"  {k}: {v}")

    print("\nPhase 5.2 completed successfully.")


if __name__ == "__main__":
    main()
