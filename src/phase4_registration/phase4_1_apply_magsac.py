"""
Phase 4.1 — Apply MAGSAC Outlier Rejection
=========================================
- Take good matches from Phase 3.
- Extract corresponding source and reference pixel coordinates.
- Apply MAGSAC via cv2.findHomography(..., cv2.USAC_MAGSAC).
- Separate inliers from outliers.
"""

import sys
from pathlib import Path
import numpy as np
import cv2

# Ensure capstone root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.common.config import DATA_DIR
from src.common.image_utils import load_image
from src.phase1_setup.phase1_data_loading import get_image_pairs
from src.phase2_preprocessing.phase2_1_convert_formats import convert_image_format
from src.phase3_feature_matching.phase3_1_sift import detect_and_compute_sift
from src.phase3_feature_matching.phase3_3_filter_matches import filter_matches_knn_ratio


def apply_magsac_homography(
    keypoints_src,
    keypoints_ref,
    good_matches,
    reproj_threshold=5.0,
    confidence=0.999,
    max_iters=5000,
):
    """
    Applies USAC_MAGSAC to extract inlier correspondences and estimate homography H.
    """
    if len(good_matches) < 4:
        return None, [], []

    src_pts = np.float32([keypoints_src[m.queryIdx].pt for m in good_matches]).reshape(-1, 1, 2)
    dst_pts = np.float32([keypoints_ref[m.trainIdx].pt for m in good_matches]).reshape(-1, 1, 2)

    flag = cv2.USAC_MAGSAC if hasattr(cv2, "USAC_MAGSAC") else cv2.RANSAC

    H, mask = cv2.findHomography(
        src_pts,
        dst_pts,
        method=flag,
        ransacReprojThreshold=reproj_threshold,
        maxIters=max_iters,
        confidence=confidence,
    )

    if H is None or mask is None:
        return None, [], []

    mask_flat = mask.ravel().tolist()
    inlier_matches = [m for m, is_inlier in zip(good_matches, mask_flat) if is_inlier]
    outlier_matches = [m for m, is_inlier in zip(good_matches, mask_flat) if not is_inlier]

    return H, inlier_matches, outlier_matches, mask_flat, src_pts, dst_pts


def main():
    print("=" * 65)
    print("PHASE 4.1 — APPLY MAGSAC OUTLIER REJECTION")
    print("=" * 65)

    pairs = get_image_pairs(DATA_DIR / "ohrc")
    if not pairs:
        print("No OHRC pairs found.")
        return

    sample = pairs[0]
    s_img = convert_image_format(load_image(sample["source"]))["uint8_image"]
    r_img = convert_image_format(load_image(sample["reference"]))["uint8_image"]

    kp_s, des_s = detect_and_compute_sift(s_img, nfeatures=4000)
    kp_r, des_r = detect_and_compute_sift(r_img, nfeatures=4000)

    _, good = filter_matches_knn_ratio(des_s, des_r)

    H, inliers, outliers, mask_flat, _, _ = apply_magsac_homography(kp_s, kp_r, good)

    print(f"Pair: {sample['key']}")
    print(f"  Input Good Matches: {len(good)}")
    print(f"  MAGSAC Inliers:     {len(inliers)}")
    print(f"  MAGSAC Outliers:    {len(outliers)}")
    print(f"  Homography Matrix Estimated: {H is not None}")
    print("\nPhase 4.1 completed successfully.")


if __name__ == "__main__":
    main()
