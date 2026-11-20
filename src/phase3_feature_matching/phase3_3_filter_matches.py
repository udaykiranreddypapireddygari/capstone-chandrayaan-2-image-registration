"""
Phase 3.3 — Filter Initial Matches
==================================
- Apply KNN matching (k=2).
- Apply Lowe's ratio test to filter out weak, ambiguous matches.
- Returns raw matches and good matches.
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


def filter_matches_knn_ratio(
    descriptors_src,
    descriptors_ref,
    norm_type=cv2.NORM_L2,
    ratio_threshold=0.75,
):
    """
    Performs KNN (k=2) matching and filters using Lowe's ratio test:
        d1 < ratio_threshold * d2
    """
    if descriptors_src is None or descriptors_ref is None:
        return [], []
    if len(descriptors_src) < 2 or len(descriptors_ref) < 2:
        return [], []

    matcher = cv2.BFMatcher(norm_type, crossCheck=False)
    knn_matches = matcher.knnMatch(descriptors_src, descriptors_ref, k=2)

    raw_matches = []
    good_matches = []

    for match_pair in knn_matches:
        if len(match_pair) == 2:
            m, n = match_pair
            raw_matches.append(m)
            if m.distance < ratio_threshold * n.distance:
                good_matches.append(m)
        elif len(match_pair) == 1:
            raw_matches.append(match_pair[0])

    return raw_matches, good_matches


def main():
    print("=" * 65)
    print("PHASE 3.3 — FILTER INITIAL MATCHES (KNN + RATIO TEST)")
    print("=" * 65)

    pairs = get_image_pairs(DATA_DIR / "ohrc")
    if not pairs:
        print("No OHRC pairs found.")
        return

    sample = pairs[0]
    s_img = convert_image_format(load_image(sample["source"]))["uint8_image"]
    r_img = convert_image_format(load_image(sample["reference"]))["uint8_image"]

    _, des_s = detect_and_compute_sift(s_img, nfeatures=3000)
    _, des_r = detect_and_compute_sift(r_img, nfeatures=3000)

    raw, good = filter_matches_knn_ratio(des_s, des_r, norm_type=cv2.NORM_L2, ratio_threshold=0.75)

    print(f"Pair: {sample['key']}")
    print(f"  Initial KNN Matches: {len(raw)}")
    print(f"  Good Matches (Ratio < 0.75): {len(good)}")
    print(f"  Filter Retention: {len(good)/len(raw)*100 if raw else 0:.2f}%")
    print("\nPhase 3.3 completed successfully.")


if __name__ == "__main__":
    main()
