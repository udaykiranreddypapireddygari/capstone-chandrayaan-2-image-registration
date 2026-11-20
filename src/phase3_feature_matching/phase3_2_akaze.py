"""
Phase 3.2 — Implement AKAZE (Accelerated-KAZE)
==============================================
- Create an AKAZE detector using OpenCV.
- Detect keypoints in source and reference images.
- Extract binary descriptors.
- Count keypoints.
- Match binary descriptors using Hamming distance (cv2.NORM_HAMMING).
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


def detect_and_compute_akaze(image, threshold=0.001, n_octaves=4, n_octave_layers=4):
    """
    Creates OpenCV AKAZE detector and extracts keypoints and binary descriptors.
    """
    akaze = cv2.AKAZE_create(
        threshold=threshold,
        nOctaves=n_octaves,
        nOctaveLayers=n_octave_layers,
    )
    keypoints, descriptors = akaze.detectAndCompute(image, None)
    return keypoints, descriptors


def match_akaze_descriptors(des_src, des_ref):
    """
    Matches AKAZE binary descriptors using Hamming norm.
    """
    if des_src is None or des_ref is None or len(des_src) == 0 or len(des_ref) == 0:
        return []

    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
    matches = bf.match(des_src, des_ref)
    matches = sorted(matches, key=lambda x: x.distance)
    return matches


def main():
    print("=" * 65)
    print("PHASE 3.2 — AKAZE FEATURE DETECTION AND MATCHING")
    print("=" * 65)

    pairs = get_image_pairs(DATA_DIR / "ohrc")
    if not pairs:
        print("No OHRC pairs found.")
        return

    sample = pairs[0]
    s_img = convert_image_format(load_image(sample["source"]))["uint8_image"]
    r_img = convert_image_format(load_image(sample["reference"]))["uint8_image"]

    kp_s, des_s = detect_and_compute_akaze(s_img)
    kp_r, des_r = detect_and_compute_akaze(r_img)

    matches = match_akaze_descriptors(des_s, des_r)

    print(f"Pair: {sample['key']}")
    print(f"  Source AKAZE Keypoints:    {len(kp_s)}")
    print(f"  Reference AKAZE Keypoints: {len(kp_r)}")
    print(f"  Total Initial Matches:     {len(matches)}")
    print("\nPhase 3.2 completed successfully.")


if __name__ == "__main__":
    main()
