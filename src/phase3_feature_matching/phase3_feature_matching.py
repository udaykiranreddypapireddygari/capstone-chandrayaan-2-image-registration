"""
Phase 3 — SIFT and AKAZE Feature Matching
==================================================
3.1 Implement SIFT feature detector & descriptor extraction
3.2 Implement AKAZE feature detector & descriptor extraction
3.3 Filter initial matches using KNN and Lowe's ratio test
3.4 Calculate the first three metrics:
    - Keypoint Count (source, reference, total)
    - Total Matches (initial matches)
    - Good Matches (filtered matches)
3.5 Display matching results (drawMatches before and after filtering)
"""

import sys
import time
import logging
from pathlib import Path
import numpy as np
import cv2
import matplotlib.pyplot as plt

# Ensure capstone project root is in path
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.common.config import DATA_DIR, OUTPUT_DIR
from src.phase1_setup.phase1_data_loading import get_image_pairs
from src.phase2_preprocessing.phase2_preprocessing import preprocess_pair

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("Phase3_FeatureMatching")


# ----------------------------------------------------------------------
# 3.1 SIFT FEATURE DETECTOR
# ----------------------------------------------------------------------
def extract_sift_features(image, nfeatures=5000, contrast_threshold=0.04, edge_threshold=10):
    """
    Create SIFT detector and extract keypoints & descriptors.
    """
    sift = cv2.SIFT_create(
        nfeatures=nfeatures,
        contrastThreshold=contrast_threshold,
        edgeThreshold=edge_threshold,
    )
    keypoints, descriptors = sift.detectAndCompute(image, None)
    return keypoints, descriptors


# ----------------------------------------------------------------------
# 3.2 AKAZE FEATURE DETECTOR
# ----------------------------------------------------------------------
def extract_akaze_features(image, threshold=0.001, n_octaves=4, n_octave_layers=4):
    """
    Create AKAZE detector and extract keypoints & binary descriptors.
    """
    akaze = cv2.AKAZE_create(
        threshold=threshold,
        nOctaves=n_octaves,
        nOctaveLayers=n_octave_layers,
    )
    keypoints, descriptors = akaze.detectAndCompute(image, None)
    return keypoints, descriptors


# ----------------------------------------------------------------------
# 3.3 FILTER INITIAL MATCHES (KNN + RATIO TEST)
# ----------------------------------------------------------------------
def match_and_filter(
    descriptors_src,
    descriptors_ref,
    method="SIFT",
    ratio_threshold=0.75,
):
    """
    Match descriptors using KNN (k=2) and filter with Lowe's ratio test.
    - SIFT: cv2.NORM_L2
    - AKAZE: cv2.NORM_HAMMING
    """
    if descriptors_src is None or descriptors_ref is None:
        return [], []

    if len(descriptors_src) < 2 or len(descriptors_ref) < 2:
        return [], []

    # Choose correct distance norm
    if method.upper() == "SIFT":
        matcher = cv2.BFMatcher(cv2.NORM_L2, crossCheck=False)
    elif method.upper() == "AKAZE":
        matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
    else:
        raise ValueError(f"Unsupported method: {method}. Use 'SIFT' or 'AKAZE'.")

    # KNN matching with k=2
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


# ----------------------------------------------------------------------
# 3.4 CALCULATE FIRST THREE METRICS
# ----------------------------------------------------------------------
def calculate_matching_metrics(kp_src, kp_ref, raw_matches, good_matches):
    """
    Computes Phase 3 metrics:
    - Keypoint Count (source, reference, total)
    - Total Matches (initial)
    - Good Matches (filtered)
    """
    count_src = len(kp_src) if kp_src else 0
    count_ref = len(kp_ref) if kp_ref else 0
    total_kp = count_src + count_ref
    total_matches = len(raw_matches)
    good_count = len(good_matches)

    return {
        "keypoint_count_source": count_src,
        "keypoint_count_reference": count_ref,
        "keypoint_count_total": total_kp,
        "total_matches": total_matches,
        "good_matches": good_count,
        "match_ratio": (good_count / total_matches) if total_matches > 0 else 0.0,
    }


# ----------------------------------------------------------------------
# 3.5 DISPLAY & SAVE MATCHING VISUALIZATIONS
# ----------------------------------------------------------------------
def visualize_matches(
    source_img,
    ref_img,
    kp_src,
    kp_ref,
    raw_matches,
    good_matches,
    pair_id="sample",
    method="SIFT",
    clahe_mode="OFF",
    save_path=None,
    max_draw=100,
    show_plot=False,
):
    """
    Visualizes matches before and after ratio test filtering side-by-side.
    """
    # Draw sample of raw matches
    sample_raw = raw_matches[:max_draw] if len(raw_matches) > max_draw else raw_matches
    img_raw = cv2.drawMatches(
        source_img,
        kp_src,
        ref_img,
        kp_ref,
        sample_raw,
        None,
        flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS,
        matchColor=(0, 165, 255),  # Orange for raw
    )

    # Draw good matches
    sample_good = good_matches[:max_draw] if len(good_matches) > max_draw else good_matches
    img_good = cv2.drawMatches(
        source_img,
        kp_src,
        ref_img,
        kp_ref,
        sample_good,
        None,
        flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS,
        matchColor=(0, 255, 0),  # Green for good
    )

    fig, axes = plt.subplots(2, 1, figsize=(16, 12))

    axes[0].imshow(cv2.cvtColor(img_raw, cv2.COLOR_BGR2RGB))
    axes[0].set_title(
        f"Initial Matches (Before Filtering) — Sample of {len(sample_raw)} / {len(raw_matches)} Total",
        fontsize=11,
    )
    axes[0].axis("off")

    axes[1].imshow(cv2.cvtColor(img_good, cv2.COLOR_BGR2RGB))
    axes[1].set_title(
        f"Good Matches (After Lowe's Ratio Test) — Showing {len(sample_good)} / {len(good_matches)} Filtered",
        fontsize=11,
    )
    axes[1].axis("off")

    title_str = f"Phase 3: {method} Matching | CLAHE: {clahe_mode} | Pair: {pair_id}"
    fig.suptitle(title_str, fontsize=14, fontweight="bold")
    plt.tight_layout()

    if save_path:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        logger.info(f"Saved matching visualization to {save_path}")

    if show_plot:
        plt.show()

    plt.close(fig)
    return img_good


# ----------------------------------------------------------------------
# UNIFIED INTERFACE FOR RUNNING FEATURE MATCHING
# ----------------------------------------------------------------------
def run_feature_matching(
    source_img,
    ref_img,
    method="SIFT",
    use_clahe=False,
    ratio_threshold=0.75,
    max_features=5000,
    pair_id="sample",
    output_dir=None,
    save_viz=True,
):
    """
    Executes Phase 3 matching pipeline:
    1. Selects detector (SIFT or AKAZE)
    2. Detects & describes keypoints
    3. Matches with KNN & filters with ratio test
    4. Computes 3 core metrics
    5. Produces visualization
    """
    method = method.upper()
    clahe_mode = "ON" if use_clahe else "OFF"
    start_time = time.perf_counter()

    # Step 1: Feature Detection & Description
    if method == "SIFT":
        kp_src, des_src = extract_sift_features(source_img, nfeatures=max_features)
        kp_ref, des_ref = extract_sift_features(ref_img, nfeatures=max_features)
    elif method == "AKAZE":
        kp_src, des_src = extract_akaze_features(source_img)
        kp_ref, des_ref = extract_akaze_features(ref_img)
    else:
        raise ValueError(f"Unknown feature matching method: {method}")

    # Step 2: Match & Filter
    raw_matches, good_matches = match_and_filter(
        des_src, des_ref, method=method, ratio_threshold=ratio_threshold
    )

    elapsed_time = time.perf_counter() - start_time

    # Step 3: Calculate Metrics
    metrics = calculate_matching_metrics(kp_src, kp_ref, raw_matches, good_matches)
    metrics["matching_time_seconds"] = elapsed_time
    metrics["method"] = method
    metrics["clahe"] = clahe_mode

    # Step 4: Visualizations
    out_img = None
    if output_dir and save_viz:
        viz_path = (
            Path(output_dir)
            / f"{pair_id}_{method.lower()}_clahe_{clahe_mode.lower()}_matches.png"
        )
        out_img = visualize_matches(
            source_img,
            ref_img,
            kp_src,
            kp_ref,
            raw_matches,
            good_matches,
            pair_id=pair_id,
            method=method,
            clahe_mode=clahe_mode,
            save_path=viz_path,
        )

    return {
        "method": method,
        "clahe": clahe_mode,
        "keypoints_source": kp_src,
        "keypoints_reference": kp_ref,
        "descriptors_source": des_src,
        "descriptors_reference": des_ref,
        "raw_matches": raw_matches,
        "good_matches": good_matches,
        "metrics": metrics,
        "visualization": out_img,
    }


# ----------------------------------------------------------------------
# CLI TEST RUNNER
# ----------------------------------------------------------------------
def main():
    print("=" * 65)
    print("PHASE 3 — SIFT AND AKAZE FEATURE MATCHING")
    print("=" * 65)

    base_out = OUTPUT_DIR / "phase3_matching"
    base_out.mkdir(parents=True, exist_ok=True)

    pairs = get_image_pairs(DATA_DIR / "ohrc")
    if not pairs:
        print("No OHRC pairs found.")
        return

    sample_pair = pairs[0]
    prep = preprocess_pair(sample_pair, "ohrc", save_images=False)
    src_no_clahe = prep["source"]["without_clahe"]
    ref_no_clahe = prep["reference"]["without_clahe"]
    src_clahe = prep["source"]["with_clahe"]
    ref_clahe = prep["reference"]["with_clahe"]

    print(f"\nRunning Phase 3 tests on pair: {sample_pair['key']}")

    for method in ["SIFT", "AKAZE"]:
        for use_clahe, s_img, r_img, label in [
            (False, src_no_clahe, ref_no_clahe, "CLAHE OFF"),
            (True, src_clahe, ref_clahe, "CLAHE ON"),
        ]:
            print(f"\n--- Testing {method} with {label} ---")
            res = run_feature_matching(
                s_img,
                r_img,
                method=method,
                use_clahe=use_clahe,
                pair_id=sample_pair["key"],
                output_dir=base_out,
                save_viz=True,
            )
            m = res["metrics"]
            print(
                f"  Keypoints: Src={m['keypoint_count_source']}, Ref={m['keypoint_count_reference']}"
            )
            print(f"  Total Matches: {m['total_matches']}, Good Matches: {m['good_matches']}")
            print(f"  Match Ratio: {m['match_ratio']:.2%}, Time: {m['matching_time_seconds']:.2f}s")

    print("\n" + "=" * 65)
    print("PHASE 3 COMPLETED SUCCESSFULLY")
    print(f"Visualizations saved to: {base_out}")
    print("=" * 65)


if __name__ == "__main__":
    main()
