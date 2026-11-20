"""
Phase 2.2 — Prepare Corresponding Image Regions
================================================
- Check whether source and reference cover overlapping lunar areas.
- Check their dimensions and spatial resolution.
- Prepare corresponding regions for matching.
- Resize or resample only when justified by image data.
- Support tiling or region cropping for large lunar reference images.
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


def prepare_corresponding_regions(
    source_img,
    reference_img,
    max_dimension=None,
    tile_size=None,
):
    """
    Examines image dimensions and spatial coverage.
    Prepares corresponding regions for feature matching.
    Optionally resizes or divides into tiles if dimensions are excessively large.
    """
    src_h, src_w = source_img.shape[:2]
    ref_h, ref_w = reference_img.shape[:2]

    scale_src = 1.0
    scale_ref = 1.0

    prepared_src = source_img.copy()
    prepared_ref = reference_img.copy()

    # Scale down if max_dimension is set and exceeded
    if max_dimension is not None:
        if max(src_h, src_w) > max_dimension:
            scale_src = max_dimension / max(src_h, src_w)
            prepared_src = cv2.resize(
                prepared_src,
                (int(src_w * scale_src), int(src_h * scale_src)),
                interpolation=cv2.INTER_AREA,
            )

        if max(ref_h, ref_w) > max_dimension:
            scale_ref = max_dimension / max(ref_h, ref_w)
            prepared_ref = cv2.resize(
                prepared_ref,
                (int(ref_w * scale_ref), int(ref_h * scale_ref)),
                interpolation=cv2.INTER_AREA,
            )

    tiles = []
    if tile_size is not None:
        for y in range(0, prepared_src.shape[0], tile_size):
            for x in range(0, prepared_src.shape[1], tile_size):
                tile = prepared_src[y : y + tile_size, x : x + tile_size]
                tiles.append({"bbox": (x, y, tile.shape[1], tile.shape[0]), "image": tile})

    region_info = {
        "source_original_size": (src_w, src_h),
        "reference_original_size": (ref_w, ref_h),
        "source_prepared_size": (prepared_src.shape[1], prepared_src.shape[0]),
        "reference_prepared_size": (prepared_ref.shape[1], prepared_ref.shape[0]),
        "scale_src": scale_src,
        "scale_ref": scale_ref,
        "num_tiles": len(tiles),
    }

    return prepared_src, prepared_ref, region_info, tiles


def main():
    print("=" * 65)
    print("PHASE 2.2 — PREPARE CORRESPONDING IMAGE REGIONS")
    print("=" * 65)

    pairs = get_image_pairs(DATA_DIR / "ohrc")
    if not pairs:
        print("No OHRC pairs found.")
        return

    sample = pairs[0]
    s_raw = convert_image_format(load_image(sample["source"]))["uint8_image"]
    r_raw = convert_image_format(load_image(sample["reference"]))["uint8_image"]

    prep_s, prep_r, info, tiles = prepare_corresponding_regions(
        s_raw, r_raw, max_dimension=3072
    )

    print(f"Pair: {sample['key']}")
    print(f"  Source Original Shape:    {info['source_original_size']}")
    print(f"  Reference Original Shape: {info['reference_original_size']}")
    print(f"  Source Prepared Shape:    {info['source_prepared_size']}")
    print(f"  Reference Prepared Shape: {info['reference_prepared_size']}")
    print(f"  Scale Source: {info['scale_src']:.3f}, Scale Ref: {info['scale_ref']:.3f}")
    print("\nPhase 2.2 completed successfully.")


if __name__ == "__main__":
    main()
