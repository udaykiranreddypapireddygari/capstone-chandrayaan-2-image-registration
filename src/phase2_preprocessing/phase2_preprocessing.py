"""
Phase 2 — Image Preprocessing
==================================================
2.1 Convert image formats (8-bit vs float32, percentile normalization)
2.2 Prepare corresponding image regions (dimensions, spatial overlap, tiling/resizing)
2.3 Apply CLAHE (contrast enhancement for lunar shadow/relief detail)
2.4 Display & save results (side-by-side comparisons)
"""

import sys
import json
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
from src.common.image_utils import load_image, image_statistics
from src.common.preprocessing_utils import (
    to_grayscale,
    normalize_to_uint8,
    apply_clahe,
    prepare_image_versions,
)
from src.phase1_setup.phase1_data_loading import get_image_pairs, find_xml_file
from src.common.xml_utils import read_metadata

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("Phase2_Preprocessing")


# ----------------------------------------------------------------------
# 2.1 CONVERT IMAGE FORMATS
# ----------------------------------------------------------------------
def convert_image_format(image):
    """
    Check whether image is 8-bit or float32/float64.
    Convert float32 into uint8 using 1st-99th percentile scaling.
    Preserves original image unchanged.
    """
    orig_dtype = str(image.dtype)
    is_float = image.dtype in (np.float32, np.float64)

    # Use common utility for robust percentile normalization
    uint8_image = normalize_to_uint8(image)

    return {
        "original_dtype": orig_dtype,
        "is_float": is_float,
        "original_shape": image.shape,
        "uint8_image": uint8_image,
        "normalized_shape": uint8_image.shape,
        "normalized_dtype": str(uint8_image.dtype),
    }


# ----------------------------------------------------------------------
# 2.2 PREPARE CORRESPONDING IMAGE REGIONS
# ----------------------------------------------------------------------
def prepare_corresponding_regions(
    source_img,
    reference_img,
    max_dimension=None,
    tile_size=None,
):
    """
    Examine source and reference dimensions and spatial resolution.
    Prepares corresponding regions for feature matching.
    Optionally scales or extracts overlapping sub-tiles if images are excessively large.
    """
    src_h, src_w = source_img.shape[:2]
    ref_h, ref_w = reference_img.shape[:2]

    scale_factor_src = 1.0
    scale_factor_ref = 1.0

    processed_src = source_img.copy()
    processed_ref = reference_img.copy()

    # If max_dimension is specified and exceeded, scale down proportionally
    if max_dimension is not None:
        if max(src_h, src_w) > max_dimension:
            scale_factor_src = max_dimension / max(src_h, src_w)
            new_src_w = int(src_w * scale_factor_src)
            new_src_h = int(src_h * scale_factor_src)
            processed_src = cv2.resize(
                processed_src, (new_src_w, new_src_h), interpolation=cv2.INTER_AREA
            )

        if max(ref_h, ref_w) > max_dimension:
            scale_factor_ref = max_dimension / max(ref_h, ref_w)
            new_ref_w = int(ref_w * scale_factor_ref)
            new_ref_h = int(ref_h * scale_factor_ref)
            processed_ref = cv2.resize(
                processed_ref, (new_ref_w, new_ref_h), interpolation=cv2.INTER_AREA
            )

    info = {
        "source_original_size": (src_w, src_h),
        "reference_original_size": (ref_w, ref_h),
        "source_prepared_size": (processed_src.shape[1], processed_src.shape[0]),
        "reference_prepared_size": (processed_ref.shape[1], processed_ref.shape[0]),
        "scale_src": scale_factor_src,
        "scale_ref": scale_factor_ref,
    }

    return processed_src, processed_ref, info


# ----------------------------------------------------------------------
# 2.3 APPLY CLAHE (CREATE BOTH VERSIONS)
# ----------------------------------------------------------------------
def create_clahe_versions(image_uint8, clip_limit=2.5, tile_grid_size=(8, 8)):
    """
    Create two versions of each image:
    1. Preprocessed image without CLAHE.
    2. Preprocessed image with CLAHE applied.
    """
    without_clahe = image_uint8.copy()
    with_clahe = apply_clahe(
        image_uint8, clip_limit=clip_limit, tile_grid_size=tile_grid_size
    )

    return {
        "without_clahe": without_clahe,
        "with_clahe": with_clahe,
    }


# ----------------------------------------------------------------------
# 2.4 DISPLAY AND SAVE PREPROCESSING RESULTS
# ----------------------------------------------------------------------
def display_and_save_preprocessing(
    pair_id,
    source_orig,
    source_no_clahe,
    source_clahe,
    ref_orig,
    ref_no_clahe,
    ref_clahe,
    save_dir=None,
    show_plot=False,
):
    """
    Generate side-by-side comparison figure displaying:
    - Original Source & Reference
    - Normalized (without CLAHE)
    - CLAHE Enhanced
    """
    fig, axes = plt.subplots(2, 3, figsize=(16, 10))

    # Helper for displaying original (float or uint8)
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

    # Row 1: Source
    axes[0, 0].imshow(prep_disp(source_orig), cmap="gray")
    axes[0, 0].set_title(f"Source Original\n{source_orig.shape} | {source_orig.dtype}", fontsize=10)
    axes[0, 0].axis("off")

    axes[0, 1].imshow(source_no_clahe, cmap="gray")
    axes[0, 1].set_title(f"Source Normalized (CLAHE OFF)\n{source_no_clahe.shape} | uint8", fontsize=10)
    axes[0, 1].axis("off")

    axes[0, 2].imshow(source_clahe, cmap="gray")
    axes[0, 2].set_title("Source Enhanced (CLAHE ON)\nClip Limit=2.5", fontsize=10)
    axes[0, 2].axis("off")

    # Row 2: Reference
    axes[1, 0].imshow(prep_disp(ref_orig), cmap="gray")
    axes[1, 0].set_title(f"Reference Original\n{ref_orig.shape} | {ref_orig.dtype}", fontsize=10)
    axes[1, 0].axis("off")

    axes[1, 1].imshow(ref_no_clahe, cmap="gray")
    axes[1, 1].set_title(f"Reference Normalized (CLAHE OFF)\n{ref_no_clahe.shape} | uint8", fontsize=10)
    axes[1, 1].axis("off")

    axes[1, 2].imshow(ref_clahe, cmap="gray")
    axes[1, 2].set_title("Reference Enhanced (CLAHE ON)\nClip Limit=2.5", fontsize=10)
    axes[1, 2].axis("off")

    fig.suptitle(f"Phase 2 Preprocessing Comparison — {pair_id}", fontsize=14, fontweight="bold")
    plt.tight_layout()

    out_path = None
    if save_dir:
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)
        out_path = save_dir / "preprocessing_comparison.png"
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
        logger.info(f"Saved preprocessing figure to {out_path}")

    if show_plot:
        plt.show()

    plt.close(fig)
    return out_path


# ----------------------------------------------------------------------
# FULL PREPROCESSING PIPELINE FOR ONE PAIR
# ----------------------------------------------------------------------
def preprocess_pair(pair_dict, modality, output_base_dir=None, save_images=True):
    """
    Executes full Phase 2 pipeline on a single pair dictionary:
    - 2.1 Convert formats
    - 2.2 Prepare corresponding regions
    - 2.3 Apply CLAHE (creating with & without versions)
    - 2.4 Display & save outputs
    """
    pair_key = pair_dict["key"]
    source_path = pair_dict["source"]
    ref_path = pair_dict["reference"]

    logger.info(f"Preprocessing Pair: {pair_key} ({modality})")

    # Load raw images
    src_orig = load_image(source_path)
    ref_orig = load_image(ref_path)

    # 2.1 Format conversion to uint8
    src_conv = convert_image_format(src_orig)
    ref_conv = convert_image_format(ref_orig)

    src_uint8 = src_conv["uint8_image"]
    ref_uint8 = ref_conv["uint8_image"]

    # 2.2 Prepare regions (keep full resolution or resize if appropriate)
    src_prep, ref_prep, region_info = prepare_corresponding_regions(src_uint8, ref_uint8)

    # 2.3 Generate CLAHE and non-CLAHE versions
    src_versions = create_clahe_versions(src_prep)
    ref_versions = create_clahe_versions(ref_prep)

    result = {
        "pair_key": pair_key,
        "modality": modality,
        "source_path": str(source_path),
        "reference_path": str(ref_path),
        "source_orig_shape": src_orig.shape,
        "source_orig_dtype": str(src_orig.dtype),
        "reference_orig_shape": ref_orig.shape,
        "reference_orig_dtype": str(ref_orig.dtype),
        "region_info": region_info,
        "source": {
            "without_clahe": src_versions["without_clahe"],
            "with_clahe": src_versions["with_clahe"],
        },
        "reference": {
            "without_clahe": ref_versions["without_clahe"],
            "with_clahe": ref_versions["with_clahe"],
        },
    }

    # 2.4 Save outputs if directory provided
    if output_base_dir:
        pair_out_dir = Path(output_base_dir) / pair_key
        pair_out_dir.mkdir(parents=True, exist_ok=True)

        if save_images:
            cv2.imwrite(str(pair_out_dir / "source_without_clahe.png"), src_versions["without_clahe"])
            cv2.imwrite(str(pair_out_dir / "source_with_clahe.png"), src_versions["with_clahe"])
            cv2.imwrite(str(pair_out_dir / "reference_without_clahe.png"), ref_versions["without_clahe"])
            cv2.imwrite(str(pair_out_dir / "reference_with_clahe.png"), ref_versions["with_clahe"])

            display_and_save_preprocessing(
                pair_key,
                src_orig,
                src_versions["without_clahe"],
                src_versions["with_clahe"],
                ref_orig,
                ref_versions["without_clahe"],
                ref_versions["with_clahe"],
                save_dir=pair_out_dir,
                show_plot=False,
            )

        # Save metadata report JSON
        report_meta = {
            "pair_key": pair_key,
            "modality": modality,
            "source_file": source_path.name,
            "reference_file": ref_path.name,
            "source_orig_shape": list(src_orig.shape),
            "source_orig_dtype": str(src_orig.dtype),
            "reference_orig_shape": list(ref_orig.shape),
            "reference_orig_dtype": str(ref_orig.dtype),
            "region_info": region_info,
        }
        with open(pair_out_dir / "preprocessing_meta.json", "w", encoding="utf-8") as f:
            json.dump(report_meta, f, indent=4)

    return result


# ----------------------------------------------------------------------
# CLI EXECUTION FOR PHASE 2
# ----------------------------------------------------------------------
def main():
    print("=" * 65)
    print("PHASE 2 — IMAGE PREPROCESSING")
    print("=" * 65)

    base_out = OUTPUT_DIR / "phase2_preprocessing"
    base_out.mkdir(parents=True, exist_ok=True)

    modalities = ["IIRS", "ohrc"]
    total_processed = 0

    for modality in modalities:
        folder = DATA_DIR / modality
        if not folder.exists():
            continue

        pairs = get_image_pairs(folder)
        print(f"\nProcessing {len(pairs)} pairs for modality: {modality.upper()}")

        for p in pairs:
            res = preprocess_pair(p, modality, output_base_dir=base_out, save_images=True)
            total_processed += 1
            print(f"  ✓ Processed and saved: {res['pair_key']}")

    print("\n" + "=" * 65)
    print(f"PHASE 2 COMPLETED: {total_processed} pairs preprocessed successfully.")
    print(f"Outputs saved to: {base_out}")
    print("=" * 65)


if __name__ == "__main__":
    main()
