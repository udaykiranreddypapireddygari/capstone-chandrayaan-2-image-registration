"""
Phase 4.5 — Display Registration Results
========================================
- Display:
    * Source image
    * Reference image
    * Inlier matches
    * Registered image
    * Overlapping/blended image
- Save visual figures to outputs/phase4_registration/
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

from src.common.config import OUTPUT_DIR


def display_registration_results(
    source_img,
    ref_img,
    registered_img,
    blended_dict,
    keypoints_src,
    keypoints_ref,
    good_matches,
    mask_flat,
    pair_id="sample_pair",
    method_name="SIFT",
    save_path=None,
    show_plot=False,
):
    """
    Renders 6-panel comprehensive registration figure:
    1. Source
    2. Reference
    3. MAGSAC Inlier Matches
    4. Warped Registered Source
    5. 50/50 Alpha Blend
    6. False Color Alignment
    """
    matches_mask = mask_flat if mask_flat else [0] * len(good_matches)
    inlier_match_img = cv2.drawMatches(
        source_img,
        keypoints_src,
        ref_img,
        keypoints_ref,
        good_matches,
        None,
        matchColor=(0, 255, 0),
        matchesMask=matches_mask,
        flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS,
    )

    fig = plt.figure(figsize=(18, 12))
    gs = fig.add_gridspec(2, 3)

    # 1. Source
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.imshow(source_img, cmap="gray")
    ax1.set_title(f"Source Image\nShape: {source_img.shape}", fontsize=10)
    ax1.axis("off")

    # 2. Reference
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.imshow(ref_img, cmap="gray")
    ax2.set_title(f"Reference Image (LRO)\nShape: {ref_img.shape}", fontsize=10)
    ax2.axis("off")

    # 3. Inlier Matches
    ax3 = fig.add_subplot(gs[0, 2])
    ax3.imshow(cv2.cvtColor(inlier_match_img, cv2.COLOR_BGR2RGB))
    inlier_count = sum(matches_mask)
    ax3.set_title(
        f"MAGSAC Inliers: {inlier_count} / {len(good_matches)} ({inlier_count/len(good_matches)*100 if good_matches else 0:.1f}%)",
        fontsize=10,
    )
    ax3.axis("off")

    # 4. Registered Source
    ax4 = fig.add_subplot(gs[1, 0])
    ax4.imshow(registered_img, cmap="gray")
    ax4.set_title("Registered Source (Homography Aligned)", fontsize=10)
    ax4.axis("off")

    # 5. Alpha Blend
    ax5 = fig.add_subplot(gs[1, 1])
    ax5.imshow(blended_dict["alpha_blend"], cmap="gray")
    ax5.set_title("50/50 Alpha Blend (Ref + Warped Source)", fontsize=10)
    ax5.axis("off")

    # 6. False Color
    ax6 = fig.add_subplot(gs[1, 2])
    ax6.imshow(cv2.cvtColor(blended_dict["false_color"], cv2.COLOR_BGR2RGB))
    ax6.set_title("False Color (Green=Ref, Magenta=Registered)", fontsize=10)
    ax6.axis("off")

    fig.suptitle(f"Phase 4.5 Registration Results — {pair_id} ({method_name})", fontsize=14, fontweight="bold")
    plt.tight_layout()

    if save_path:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved registration figure to: {save_path}")

    if show_plot:
        plt.show()

    plt.close(fig)
    return inlier_match_img


def main():
    print("=" * 65)
    print("PHASE 4.5 — DISPLAY REGISTRATION RESULTS")
    print("=" * 65)

    s = np.full((200, 200), 180, dtype=np.uint8)
    r = np.full((200, 200), 100, dtype=np.uint8)
    reg = s.copy()
    b = {
        "alpha_blend": ((s.astype(float) + r.astype(float)) / 2).astype(np.uint8),
        "false_color": cv2.merge([reg, r, reg]),
    }

    out_file = OUTPUT_DIR / "phase4_registration" / "dummy_registration_4_5.png"
    display_registration_results(s, r, reg, b, [], [], [], [], save_path=out_file)

    print("\nPhase 4.5 completed successfully.")


if __name__ == "__main__":
    main()
