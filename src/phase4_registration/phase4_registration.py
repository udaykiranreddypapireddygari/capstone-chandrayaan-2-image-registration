"""
Phase 4 — MAGSAC and Image Registration
==================================================
4.1 Apply MAGSAC through cv2.findHomography(..., cv2.USAC_MAGSAC)
4.2 Calculate two more metrics:
    - Inlier Count (geometrically consistent matches)
    - Inlier Ratio (inlier count / good matches)
4.3 Estimate transformation (Homography matrix H & validity checks)
4.4 Generate registered image using cv2.warpPerspective()
4.5 Display results (Source, Reference, Inliers, Registered, Overlap/Blend)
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

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("Phase4_Registration")


# ----------------------------------------------------------------------
# 4.1 & 4.3 APPLY MAGSAC AND ESTIMATE HOMOGRAPHY
# ----------------------------------------------------------------------
def estimate_homography_magsac(
    keypoints_src,
    keypoints_ref,
    good_matches,
    reproj_threshold=5.0,
    confidence=0.999,
    max_iters=5000,
):
    """
    Extract coordinates from good matches and apply MAGSAC.
    Separates inliers from outliers.
    Returns: H matrix, inlier mask, inlier points, status dict
    """
    if len(good_matches) < 4:
        return None, None, [], {
            "success": False,
            "reason": f"Insufficient matches for homography: {len(good_matches)} < 4",
        }

    # Extract source and reference point coordinates
    src_pts = np.float32([keypoints_src[m.queryIdx].pt for m in good_matches]).reshape(-1, 1, 2)
    dst_pts = np.float32([keypoints_ref[m.trainIdx].pt for m in good_matches]).reshape(-1, 1, 2)

    # Use OpenCV's USAC_MAGSAC
    flag = cv2.USAC_MAGSAC if hasattr(cv2, "USAC_MAGSAC") else cv2.RANSAC

    H, mask = cv2.findHomography(
        src_pts,
        dst_pts,
        method=flag,
        ransacReprojThreshold=reproj_threshold,
        maxIters=max_iters,
        confidence=confidence,
    )

    if H is None or mask is None:
        return None, None, [], {
            "success": False,
            "reason": "Homography estimation failed (matrix is None)",
        }

    mask_flat = mask.ravel().tolist()
    inlier_matches = [m for m, is_inlier in zip(good_matches, mask_flat) if is_inlier]

    # Validate homography matrix sanity
    det = np.linalg.det(H)
    if abs(det) < 1e-8 or abs(det) > 1e8 or np.isnan(det):
        return H, mask_flat, inlier_matches, {
            "success": False,
            "reason": f"Degenerate homography determinant: {det:.2e}",
        }

    return H, mask_flat, inlier_matches, {
        "success": True,
        "src_pts": src_pts,
        "dst_pts": dst_pts,
        "determinant": float(det),
    }


# ----------------------------------------------------------------------
# 4.2 CALCULATE INLIER METRICS
# ----------------------------------------------------------------------
def calculate_inlier_metrics(good_matches, inlier_matches):
    """
    Computes Phase 4 metrics:
    - Inlier Count
    - Inlier Ratio (inliers / good_matches)
    """
    inlier_count = len(inlier_matches)
    good_count = len(good_matches)
    inlier_ratio = (inlier_count / good_count) if good_count > 0 else 0.0

    return {
        "inlier_count": inlier_count,
        "inlier_ratio": inlier_ratio,
    }


# ----------------------------------------------------------------------
# 4.4 GENERATE REGISTERED IMAGE
# ----------------------------------------------------------------------
def warp_source_to_reference(source_img, H, reference_shape):
    """
    Transform source image into reference image coordinates using warpPerspective.
    reference_shape: (height, width) of the reference image.
    """
    ref_h, ref_w = reference_shape[:2]

    # Warp perspective
    registered_img = cv2.warpPerspective(
        source_img,
        H,
        (ref_w, ref_h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )

    return registered_img


def create_blended_overlay(reference_img, registered_img, alpha=0.5):
    """
    Create composite overlap/blended images:
    1. Alpha blend (50/50)
    2. False color composite (Green = Reference, Magenta = Registered)
    3. Checkerboard overlay for visual alignment inspection
    """
    ref_gray = reference_img if reference_img.ndim == 2 else cv2.cvtColor(reference_img, cv2.COLOR_BGR2GRAY)
    reg_gray = registered_img if registered_img.ndim == 2 else cv2.cvtColor(registered_img, cv2.COLOR_BGR2GRAY)

    # 1. Standard Alpha Blend
    blend = cv2.addWeighted(ref_gray, 1.0 - alpha, reg_gray, alpha, 0)

    # 2. False Color: Reference in Green, Registered in Red/Blue (Magenta)
    # Perfectly aligned features appear neutral/gray; misalignments show color fringing!
    zeros = np.zeros_like(ref_gray)
    false_color = cv2.merge([reg_gray, ref_gray, reg_gray])

    # 3. Checkerboard Overlay (tiles of 64x64)
    tile_size = 64
    checkerboard = ref_gray.copy()
    for y in range(0, ref_gray.shape[0], tile_size):
        for x in range(0, ref_gray.shape[1], tile_size):
            if ((x // tile_size) + (y // tile_size)) % 2 == 1:
                checkerboard[y : y + tile_size, x : x + tile_size] = reg_gray[
                    y : y + tile_size, x : x + tile_size
                ]

    return {
        "alpha_blend": blend,
        "false_color": false_color,
        "checkerboard": checkerboard,
    }


# ----------------------------------------------------------------------
# 4.5 DISPLAY & SAVE REGISTRATION RESULTS
# ----------------------------------------------------------------------
def visualize_registration(
    source_img,
    ref_img,
    registered_img,
    blended_dict,
    kp_src,
    kp_ref,
    good_matches,
    mask_flat,
    pair_id="sample",
    method="SIFT",
    clahe_mode="OFF",
    save_path=None,
    show_plot=False,
):
    """
    Displays 5 key views:
    - Source image
    - Reference image
    - Inlier matches (green lines)
    - Registered source image
    - Overlapping / blended image
    """
    # Create inlier match visualization
    matches_mask = mask_flat if mask_flat else [0] * len(good_matches)
    draw_params = dict(
        matchColor=(0, 255, 0),  # Inliers in green
        singlePointColor=None,
        matchesMask=matches_mask,
        flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS,
    )

    inlier_match_img = cv2.drawMatches(
        source_img,
        kp_src,
        ref_img,
        kp_ref,
        good_matches,
        None,
        **draw_params,
    )

    fig = plt.figure(figsize=(18, 12))
    gs = fig.add_gridspec(2, 3)

    # Panel 1: Source Image
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.imshow(source_img, cmap="gray")
    ax1.set_title(f"Source Image\nShape: {source_img.shape}", fontsize=10)
    ax1.axis("off")

    # Panel 2: Reference Image
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.imshow(ref_img, cmap="gray")
    ax2.set_title(f"Reference Image (LRO)\nShape: {ref_img.shape}", fontsize=10)
    ax2.axis("off")

    # Panel 3: Inlier Matches
    ax3 = fig.add_subplot(gs[0, 2])
    ax3.imshow(cv2.cvtColor(inlier_match_img, cv2.COLOR_BGR2RGB))
    inlier_count = sum(matches_mask)
    ax3.set_title(
        f"MAGSAC Inliers: {inlier_count} / {len(good_matches)} ({inlier_count/len(good_matches)*100 if good_matches else 0:.1f}%)",
        fontsize=10,
    )
    ax3.axis("off")

    # Panel 4: Registered (Warped) Source
    ax4 = fig.add_subplot(gs[1, 0])
    ax4.imshow(registered_img, cmap="gray")
    ax4.set_title("Registered Source (Homography Aligned)", fontsize=10)
    ax4.axis("off")

    # Panel 5: Alpha Blend (50/50)
    ax5 = fig.add_subplot(gs[1, 1])
    ax5.imshow(blended_dict["alpha_blend"], cmap="gray")
    ax5.set_title("50/50 Overlap Blend (Reference + Registered)", fontsize=10)
    ax5.axis("off")

    # Panel 6: False Color Composite
    ax6 = fig.add_subplot(gs[1, 2])
    ax6.imshow(cv2.cvtColor(blended_dict["false_color"], cv2.COLOR_BGR2RGB))
    ax6.set_title("False Color (Green=Ref, Magenta=Registered)", fontsize=10)
    ax6.axis("off")

    title_str = (
        f"Phase 4 Registration Results — Pair: {pair_id} | Method: {method} | CLAHE: {clahe_mode}"
    )
    fig.suptitle(title_str, fontsize=14, fontweight="bold")
    plt.tight_layout()

    if save_path:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        logger.info(f"Saved registration figure to {save_path}")

    if show_plot:
        plt.show()

    plt.close(fig)
    return inlier_match_img


# ----------------------------------------------------------------------
# UNIFIED REGISTRATION PIPELINE
# ----------------------------------------------------------------------
def run_image_registration(
    source_img,
    ref_img,
    good_matches,
    keypoints_src,
    keypoints_ref,
    method="SIFT",
    use_clahe=False,
    reproj_threshold=5.0,
    pair_id="sample",
    output_dir=None,
    save_viz=True,
):
    """
    Executes Phase 4:
    1. Estimate homography via MAGSAC
    2. Compute inlier metrics
    3. Warp source image to reference coordinates
    4. Generate blended overlays
    5. Save/Display visualizations
    """
    clahe_mode = "ON" if use_clahe else "OFF"
    start_time = time.perf_counter()

    # Step 1: MAGSAC Homography
    H, mask_flat, inlier_matches, status = estimate_homography_magsac(
        keypoints_src,
        keypoints_ref,
        good_matches,
        reproj_threshold=reproj_threshold,
    )

    elapsed_time = time.perf_counter() - start_time

    # Step 2: Inlier Metrics
    inlier_metrics = calculate_inlier_metrics(good_matches, inlier_matches)
    inlier_metrics["registration_time_seconds"] = elapsed_time
    inlier_metrics["registration_success"] = status["success"]
    inlier_metrics["method"] = method
    inlier_metrics["clahe"] = clahe_mode

    # If registration failed or no valid H
    if not status["success"] or H is None:
        logger.warning(f"Registration failed for {pair_id}: {status.get('reason')}")
        return {
            "success": False,
            "homography": None,
            "inlier_matches": [],
            "mask": mask_flat,
            "registered_image": None,
            "blends": None,
            "metrics": inlier_metrics,
            "status": status,
        }

    # Step 3: Warp Image
    registered_img = warp_source_to_reference(source_img, H, ref_img.shape)

    # Step 4: Create Blends
    blends = create_blended_overlay(ref_img, registered_img)

    # Step 5: Visualizations
    if output_dir and save_viz:
        viz_path = (
            Path(output_dir)
            / f"{pair_id}_{method.lower()}_clahe_{clahe_mode.lower()}_registration.png"
        )
        visualize_registration(
            source_img,
            ref_img,
            registered_img,
            blends,
            keypoints_src,
            keypoints_ref,
            good_matches,
            mask_flat,
            pair_id=pair_id,
            method=method,
            clahe_mode=clahe_mode,
            save_path=viz_path,
        )

    return {
        "success": True,
        "homography": H,
        "inlier_matches": inlier_matches,
        "mask": mask_flat,
        "registered_image": registered_img,
        "blends": blends,
        "metrics": inlier_metrics,
        "status": status,
    }


# ----------------------------------------------------------------------
# CLI TEST RUNNER
# ----------------------------------------------------------------------
def main():
    print("=" * 65)
    print("PHASE 4 — MAGSAC AND IMAGE REGISTRATION")
    print("=" * 65)

    from src.phase1_setup.phase1_data_loading import get_image_pairs
    from src.phase2_preprocessing.phase2_preprocessing import preprocess_pair
    from src.phase3_feature_matching.phase3_feature_matching import run_feature_matching

    base_out = OUTPUT_DIR / "phase4_registration"
    base_out.mkdir(parents=True, exist_ok=True)

    pairs = get_image_pairs(DATA_DIR / "ohrc")
    if not pairs:
        print("No OHRC pairs found.")
        return

    sample_pair = pairs[0]
    prep = preprocess_pair(sample_pair, "ohrc", save_images=False)
    src_clahe = prep["source"]["with_clahe"]
    ref_clahe = prep["reference"]["with_clahe"]

    print(f"\nTesting Registration on pair: {sample_pair['key']}")
    match_res = run_feature_matching(
        src_clahe, ref_clahe, method="SIFT", use_clahe=True, save_viz=False
    )

    reg_res = run_image_registration(
        src_clahe,
        ref_clahe,
        match_res["good_matches"],
        match_res["keypoints_source"],
        match_res["keypoints_reference"],
        method="SIFT",
        use_clahe=True,
        pair_id=sample_pair["key"],
        output_dir=base_out,
        save_viz=True,
    )

    print("Registration Result:")
    print("  Success:", reg_res["success"])
    print("  Inliers:", reg_res["metrics"]["inlier_count"])
    print("  Inlier Ratio:", f"{reg_res['metrics']['inlier_ratio']:.2%}")
    print(f"Visualization saved to: {base_out}")


if __name__ == "__main__":
    main()
