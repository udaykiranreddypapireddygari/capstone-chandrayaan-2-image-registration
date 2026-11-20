"""
Phase 4.4 — Generate Registered Image
=====================================
- Use OpenCV's cv2.warpPerspective() to transform source image into reference coordinates.
- Align with reference image dimensions (ref_w, ref_h).
- Create composite overlap images:
    1. 50/50 Alpha Blend
    2. False Color Composite (Green=Reference, Magenta=Registered Source)
    3. Checkerboard Alignment Pattern
"""

import sys
from pathlib import Path
import numpy as np
import cv2

# Ensure capstone root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def generate_registered_image(source_img, H, reference_shape):
    """
    Warps source image into reference coordinates using homography H.
    """
    ref_h, ref_w = reference_shape[:2]

    registered = cv2.warpPerspective(
        source_img,
        H,
        (ref_w, ref_h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    return registered


def create_blends_and_overlays(reference_img, registered_img, alpha=0.5):
    """
    Generates alpha blend, false color composite, and checkerboard.
    """
    ref_gray = reference_img if reference_img.ndim == 2 else cv2.cvtColor(reference_img, cv2.COLOR_BGR2GRAY)
    reg_gray = registered_img if registered_img.ndim == 2 else cv2.cvtColor(registered_img, cv2.COLOR_BGR2GRAY)

    # 1. Alpha blend
    alpha_blend = cv2.addWeighted(ref_gray, 1.0 - alpha, reg_gray, alpha, 0)

    # 2. False color composite: Green=Reference, Magenta=Registered
    false_color = cv2.merge([reg_gray, ref_gray, reg_gray])

    # 3. Checkerboard
    tile_size = 64
    checkerboard = ref_gray.copy()
    for y in range(0, ref_gray.shape[0], tile_size):
        for x in range(0, ref_gray.shape[1], tile_size):
            if ((x // tile_size) + (y // tile_size)) % 2 == 1:
                checkerboard[y : y + tile_size, x : x + tile_size] = reg_gray[
                    y : y + tile_size, x : x + tile_size
                ]

    return {
        "alpha_blend": alpha_blend,
        "false_color": false_color,
        "checkerboard": checkerboard,
    }


def main():
    print("=" * 65)
    print("PHASE 4.4 — GENERATE REGISTERED IMAGE & BLENDS")
    print("=" * 65)

    dummy_src = np.full((300, 300), 180, dtype=np.uint8)
    dummy_ref = np.full((300, 300), 100, dtype=np.uint8)
    H = np.eye(3)

    reg = generate_registered_image(dummy_src, H, dummy_ref.shape)
    blends = create_blends_and_overlays(dummy_ref, reg)

    print("Generated Alignment Products:")
    print(f"  Registered Source Shape: {reg.shape}")
    print(f"  Alpha Blend Shape:       {blends['alpha_blend'].shape}")
    print(f"  False Color Shape:       {blends['false_color'].shape}")
    print(f"  Checkerboard Shape:      {blends['checkerboard'].shape}")
    print("\nPhase 4.4 completed successfully.")


if __name__ == "__main__":
    main()
