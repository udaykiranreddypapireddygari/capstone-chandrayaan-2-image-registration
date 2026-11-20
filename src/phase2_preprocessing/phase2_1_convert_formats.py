"""
Phase 2.1 — Convert Image Formats
==================================
- Check whether the image is 8-bit or float32.
- Convert float32 images into a suitable 8-bit representation for SIFT and AKAZE.
- Use intensity normalization (1st-99th percentile scaling) where necessary.
- Preserve original images.
"""

import sys
from pathlib import Path
import numpy as np

# Ensure capstone root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.common.config import DATA_DIR
from src.common.image_utils import load_image, image_statistics
from src.common.preprocessing_utils import normalize_to_uint8, to_grayscale
from src.phase1_setup.phase1_data_loading import get_image_pairs


def convert_image_format(image):
    """
    Check image data type (8-bit or float32).
    Converts float32 to uint8 using robust percentile normalization.
    Preserves original image.
    """
    orig_dtype = str(image.dtype)
    is_float = image.dtype in (np.float32, np.float64)

    # Use common preprocessing utility
    uint8_img = normalize_to_uint8(image)

    return {
        "is_float": is_float,
        "original_dtype": orig_dtype,
        "original_shape": image.shape,
        "uint8_image": uint8_img,
        "uint8_dtype": str(uint8_img.dtype),
        "uint8_shape": uint8_img.shape,
    }


def main():
    print("=" * 65)
    print("PHASE 2.1 — CONVERT IMAGE FORMATS")
    print("=" * 65)

    for mod in ["IIRS", "ohrc"]:
        folder = DATA_DIR / mod
        if not folder.exists():
            continue
        pairs = get_image_pairs(folder)
        if not pairs:
            continue

        sample = pairs[0]
        print(f"\nTesting Modality: {mod.upper()} (Pair: {sample['key']})")

        s_raw = load_image(sample["source"])
        r_raw = load_image(sample["reference"])

        s_res = convert_image_format(s_raw)
        r_res = convert_image_format(r_raw)

        print(f"  Source Original: {s_res['original_shape']} | dtype={s_res['original_dtype']}")
        print(f"  Source Converted: {s_res['uint8_shape']} | dtype={s_res['uint8_dtype']}")
        print(f"  Ref Original:    {r_res['original_shape']} | dtype={r_res['original_dtype']}")
        print(f"  Ref Converted:    {r_res['uint8_shape']} | dtype={r_res['uint8_dtype']}")

    print("\nPhase 2.1 completed successfully.")


if __name__ == "__main__":
    main()
