"""
Phase 3.5 — Display Matching Results
====================================
- Use OpenCV's match-drawing functions to show:
    * SIFT matching points
    * AKAZE matching points
    * Matches before filtering
    * Matches after filtering
- Save visual comparisons to outputs/phase3_matching/
"""

import sys
from pathlib import Path
import numpy as np
import cv2
import matplotlib.pyplot as plt

# Ensure capstone root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.common.config import DATA_DIR, OUTPUT_DIR
from src.common.image_utils import load_image
from src.phase1_setup.phase1_data_loading import get_image_pairs
from src.phase2_preprocessing.phase2_1_convert_formats import convert_image_format
from src.phase3_feature_matching.phase3_1_sift import detect_and_compute_sift
from src.phase3_feature_matching.phase3_3_filter_matches import filter_matches_knn_ratio


def display_feature_matches(
    source_img,
    ref_img,
    kp_src,
    kp_ref,
    raw_matches,
    good_matches,
    method_name="SIFT",
    pair_id="sample_pair",
    save_path=None,
    max_draw=100,
    show_plot=False,
):
    """
    Renders side-by-side match visualizations:
    Panel 1: Raw Matches (Before Filtering)
    Panel 2: Good Matches (After Lowe's Ratio Test)
    """
    sample_raw = raw_matches[:max_draw] if len(raw_matches) > max_draw else raw_matches
    img_raw = cv2.drawMatches(
        source_img,
        kp_src,
        ref_img,
        kp_ref,
        sample_raw,
        None,
        flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS,
        matchColor=(0, 165, 255),
    )

    sample_good = good_matches[:max_draw] if len(good_matches) > max_draw else good_matches
    img_good = cv2.drawMatches(
        source_img,
        kp_src,
        ref_img,
        kp_ref,
        sample_good,
        None,
        flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS,
        matchColor=(0, 255, 0),
    )

    fig, axes = plt.subplots(2, 1, figsize=(16, 11))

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

    fig.suptitle(f"Phase 3.5 — {method_name} Matching Visualizer ({pair_id})", fontsize=14, fontweight="bold")
    plt.tight_layout()

    if save_path:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved matching figure: {save_path}")

    if show_plot:
        plt.show()

    plt.close(fig)
    return img_good


def main():
    print("=" * 65)
    print("PHASE 3.5 — DISPLAY MATCHING RESULTS")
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

    raw, good = filter_matches_knn_ratio(des_s, des_r, norm_type=cv2.NORM_L2)

    out_file = OUTPUT_DIR / "phase3_matching" / f"{sample['key']}_matches_3_5.png"
    display_feature_matches(
        s_img,
        r_img,
        kp_s,
        kp_r,
        raw,
        good,
        method_name="SIFT",
        pair_id=sample["key"],
        save_path=out_file,
    )

    print("\nPhase 3.5 completed successfully.")


if __name__ == "__main__":
    main()
