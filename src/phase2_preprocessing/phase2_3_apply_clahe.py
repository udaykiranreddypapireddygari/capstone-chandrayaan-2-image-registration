"""
Phase 2.3 — Apply CLAHE (Contrast Limited Adaptive Histogram Equalization)
=========================================================================
- Create two versions of each image:
    1. Preprocessed image without CLAHE.
    2. Preprocessed image with CLAHE applied.
- Improves local contrast and reveals lunar features in harsh shadows / flat illumination.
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
from src.common.preprocessing_utils import apply_clahe
from src.phase1_setup.phase1_data_loading import get_image_pairs
from src.phase2_preprocessing.phase2_1_convert_formats import convert_image_format


def generate_clahe_versions(image_uint8, clip_limit=2.5, tile_grid_size=(8, 8)):
    """
    Creates two versions:
    1. without_clahe (standard uint8)
    2. with_clahe (CLAHE contrast enhanced)
    """
    without_clahe = image_uint8.copy()
    with_clahe = apply_clahe(
        image_uint8,
        clip_limit=clip_limit,
        tile_grid_size=tile_grid_size,
    )

    return {
        "without_clahe": without_clahe,
        "with_clahe": with_clahe,
        "clip_limit": clip_limit,
        "tile_grid_size": tile_grid_size,
    }


def main():
    print("=" * 65)
    print("PHASE 2.3 — APPLY CLAHE")
    print("=" * 65)

    pairs = get_image_pairs(DATA_DIR / "ohrc")
    if not pairs:
        print("No OHRC pairs found.")
        return

    sample = pairs[0]
    s_u8 = convert_image_format(load_image(sample["source"]))["uint8_image"]

    versions = generate_clahe_versions(s_u8, clip_limit=2.5)

    print(f"Pair: {sample['key']}")
    print(f"  Version 1 (Without CLAHE): shape={versions['without_clahe'].shape}, dtype={versions['without_clahe'].dtype}")
    print(f"  Version 2 (With CLAHE):    shape={versions['with_clahe'].shape}, dtype={versions['with_clahe'].dtype}")
    print(f"  Clip Limit: {versions['clip_limit']}, Grid Size: {versions['tile_grid_size']}")
    print("\nPhase 2.3 completed successfully.")


if __name__ == "__main__":
    main()
