"""
Phase 3.1 — Implement SIFT (Scale-Invariant Feature Transform)
=============================================================
- Create a SIFT detector using OpenCV.
- Detect keypoints in the source image.
- Detect keypoints in the reference image.
- Extract floating-point descriptors.
- Count detected keypoints.
- Match descriptors between images.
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


def detect_and_compute_sift(image, nfeatures=5000, contrast_threshold=0.04, edge_threshold=10):
    """
    Creates OpenCV SIFT detector and extracts keypoints and descriptors.
    """
    sift = cv2.SIFT_create(
        nfeatures=nfeatures,
        contrastThreshold=contrast_threshold,
        edgeThreshold=edge_threshold,
    )
    keypoints, descriptors = sift.detectAndCompute(image, None)
    return keypoints, descriptors


def match_sift_descriptors(des_src, des_ref):
    """
    Matches SIFT descriptors using BFMatcher with L2 norm.
    """
    if des_src is None or des_ref is None or len(des_src) == 0 or len(des_ref) == 0:
        return []

    bf = cv2.BFMatcher(cv2.NORM_L2, crossCheck=False)
    matches = bf.match(des_src, des_ref)
    matches = sorted(matches, key=lambda x: x.distance)
    return matches


def main():
    print("=" * 65)
    print("PHASE 3.1 — SIFT FEATURE DETECTION AND MATCHING")
    print("=" * 65)

    pairs = get_image_pairs(DATA_DIR / "ohrc")
    if not pairs:
        print("No OHRC pairs found.")
        return

    sample = pairs[0]
    s_img = convert_image_format(load_image(sample["source"]))["uint8_image"]
    r_img = convert_image_format(load_image(sample["reference"]))["uint8_image"]

    kp_s, des_s = detect_and_compute_sift(s_img, nfeatures=3000)
    kp_r, des_r = detect_and_compute_sift(r_img, nfeatures=3000)

    matches = match_sift_descriptors(des_s, des_r)

    print(f"Pair: {sample['key']}")
    print(f"  Source SIFT Keypoints:    {len(kp_s)}")
    print(f"  Reference SIFT Keypoints: {len(kp_r)}")
    print(f"  Total Initial Matches:    {len(matches)}")
    print("\nPhase 3.1 completed successfully.")


if __name__ == "__main__":
    main()
