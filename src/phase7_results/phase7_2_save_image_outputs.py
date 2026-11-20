"""
Phase 7.2 — Save Image Outputs
==============================
Saves visual artifacts systematically into results/images/:
  - Original images
  - CLAHE images
  - Feature matching visualizations
  - MAGSAC inlier visualizations
  - Registered images
  - Overlapping/blended images
"""

import sys
from pathlib import Path
import cv2

# Ensure capstone root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

RESULTS_IMAGES_DIR = PROJECT_ROOT / "results" / "images"


def save_image_artifacts(
    pair_id,
    method,
    clahe_str,
    source_img,
    ref_img,
    registered_img,
    blend_img,
    match_viz_img=None,
    inlier_viz_img=None,
    base_dir=None,
):
    """
    Saves all image outputs for a given run into a dedicated directory.
    """
    target_dir = Path(base_dir) if base_dir else (RESULTS_IMAGES_DIR / pair_id)
    target_dir.mkdir(parents=True, exist_ok=True)

    prefix = f"{pair_id}_{method.lower()}_clahe_{clahe_str.lower()}"

    saved_paths = {}

    if source_img is not None:
        p_src = target_dir / f"{prefix}_source.png"
        cv2.imwrite(str(p_src), source_img)
        saved_paths["source"] = p_src

    if ref_img is not None:
        p_ref = target_dir / f"{prefix}_reference.png"
        cv2.imwrite(str(p_ref), ref_img)
        saved_paths["reference"] = p_ref

    if registered_img is not None:
        p_reg = target_dir / f"{prefix}_registered.png"
        cv2.imwrite(str(p_reg), registered_img)
        saved_paths["registered"] = p_reg

    if blend_img is not None:
        p_bld = target_dir / f"{prefix}_blend.png"
        cv2.imwrite(str(p_bld), blend_img)
        saved_paths["blend"] = p_bld

    if match_viz_img is not None:
        p_mat = target_dir / f"{prefix}_matches.png"
        cv2.imwrite(str(p_mat), match_viz_img)
        saved_paths["matches"] = p_mat

    if inlier_viz_img is not None:
        p_inl = target_dir / f"{prefix}_inliers.png"
        cv2.imwrite(str(p_inl), inlier_viz_img)
        saved_paths["inliers"] = p_inl

    return saved_paths


def main():
    print("=" * 65)
    print("PHASE 7.2 — SAVE IMAGE OUTPUTS")
    print("=" * 65)

    import numpy as np
    dummy = np.zeros((100, 100), dtype=np.uint8)
    paths = save_image_artifacts("demo_pair", "SIFT", "ON", dummy, dummy, dummy, dummy)

    print("Saved Demo Images:")
    for k, p in paths.items():
        print(f"  {k}: {p}")

    print("\nPhase 7.2 completed successfully.")


if __name__ == "__main__":
    main()
