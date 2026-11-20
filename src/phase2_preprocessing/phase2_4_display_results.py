"""
Phase 2.4 — Display Preprocessing Results
=========================================
- Use Matplotlib to display:
    * Original image
    * Normalized image
    * CLAHE image
    * Side-by-side comparison
- Save visual comparisons to outputs/phase2_preprocessing/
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
from src.common.preprocessing_utils import to_grayscale
from src.phase1_setup.phase1_data_loading import get_image_pairs
from src.phase2_preprocessing.phase2_1_convert_formats import convert_image_format
from src.phase2_preprocessing.phase2_2_prepare_regions import prepare_corresponding_regions
from src.phase2_preprocessing.phase2_3_apply_clahe import generate_clahe_versions


def display_preprocessing_results(
    source_orig,
    source_norm,
    source_clahe,
    ref_orig,
    ref_norm,
    ref_clahe,
    pair_id="sample_pair",
    save_path=None,
    show_plot=False,
):
    """
    Renders 6-panel side-by-side Matplotlib comparison:
    Row 1: Source (Original, Normalized uint8, CLAHE)
    Row 2: Reference (Original, Normalized uint8, CLAHE)
    """
    def prep_disp(img):
        if img.dtype in (np.float32, np.float64):
            valid = img[np.isfinite(img)]
            if valid.size == 0:
                return np.zeros(img.shape[:2])
            lo, hi = np.percentile(valid, 1), np.percentile(valid, 99)
            if hi > lo:
                return np.clip((img - lo) / (hi - lo), 0, 1)
            return np.zeros(img.shape[:2])
        return to_grayscale(img)

    fig, axes = plt.subplots(2, 3, figsize=(16, 10))

    # Row 1: Source
    axes[0, 0].imshow(prep_disp(source_orig), cmap="gray")
    axes[0, 0].set_title(f"Source Original\n{source_orig.shape} | {source_orig.dtype}", fontsize=10)
    axes[0, 0].axis("off")

    axes[0, 1].imshow(source_norm, cmap="gray")
    axes[0, 1].set_title(f"Source Normalized (CLAHE OFF)\n{source_norm.shape} | uint8", fontsize=10)
    axes[0, 1].axis("off")

    axes[0, 2].imshow(source_clahe, cmap="gray")
    axes[0, 2].set_title("Source Enhanced (CLAHE ON)\nClip Limit=2.5", fontsize=10)
    axes[0, 2].axis("off")

    # Row 2: Reference
    axes[1, 0].imshow(prep_disp(ref_orig), cmap="gray")
    axes[1, 0].set_title(f"Reference Original\n{ref_orig.shape} | {ref_orig.dtype}", fontsize=10)
    axes[1, 0].axis("off")

    axes[1, 1].imshow(ref_norm, cmap="gray")
    axes[1, 1].set_title(f"Reference Normalized (CLAHE OFF)\n{ref_norm.shape} | uint8", fontsize=10)
    axes[1, 1].axis("off")

    axes[1, 2].imshow(ref_clahe, cmap="gray")
    axes[1, 2].set_title("Reference Enhanced (CLAHE ON)\nClip Limit=2.5", fontsize=10)
    axes[1, 2].axis("off")

    fig.suptitle(f"Phase 2.4 — Preprocessing Comparison ({pair_id})", fontsize=14, fontweight="bold")
    plt.tight_layout()

    if save_path:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved visualization to: {save_path}")

    if show_plot:
        plt.show()

    plt.close(fig)
    return save_path


def main():
    print("=" * 65)
    print("PHASE 2.4 — DISPLAY PREPROCESSING RESULTS")
    print("=" * 65)

    pairs = get_image_pairs(DATA_DIR / "ohrc")
    if not pairs:
        print("No OHRC pairs found.")
        return

    sample = pairs[0]
    s_raw = load_image(sample["source"])
    r_raw = load_image(sample["reference"])

    s_norm = convert_image_format(s_raw)["uint8_image"]
    r_norm = convert_image_format(r_raw)["uint8_image"]

    s_prep, r_prep, _, _ = prepare_corresponding_regions(s_norm, r_norm, max_dimension=2048)

    s_vers = generate_clahe_versions(s_prep)
    r_vers = generate_clahe_versions(r_prep)

    out_file = OUTPUT_DIR / "phase2_preprocessing" / f"{sample['key']}_comparison_2_4.png"
    display_preprocessing_results(
        s_raw,
        s_vers["without_clahe"],
        s_vers["with_clahe"],
        r_raw,
        r_vers["without_clahe"],
        r_vers["with_clahe"],
        pair_id=sample["key"],
        save_path=out_file,
        show_plot=False,
    )

    print("\nPhase 2.4 completed successfully.")


if __name__ == "__main__":
    main()
