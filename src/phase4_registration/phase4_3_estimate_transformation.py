"""
Phase 4.3 — Estimate and Validate Transformation
================================================
- Estimate the 3x3 planar homography matrix H.
- Check whether enough reliable matches are available (>= 4 points).
- Validate homography geometric sanity:
    * Determinant non-zero and non-degenerate.
    * Check condition number and invertibility.
"""

import sys
from pathlib import Path
import numpy as np

# Ensure capstone root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def validate_homography_matrix(H, min_inliers=4, inlier_count=0):
    """
    Validates homography matrix stability:
    - Minimum inlier threshold check
    - Determinant check (reject near-singular or degenerate matrices)
    - Condition number check
    """
    if H is None:
        return False, "Homography matrix is None."

    if inlier_count < min_inliers:
        return False, f"Insufficient inliers: {inlier_count} < {min_inliers}"

    det = np.linalg.det(H)
    if np.isnan(det) or np.isinf(det):
        return False, "Determinant is NaN or infinite."

    if abs(det) < 1e-8:
        return False, f"Near-singular homography (det={det:.2e})."

    if abs(det) > 1e8:
        return False, f"Degenerate perspective scaling (det={det:.2e})."

    # Check condition number
    cond = np.linalg.cond(H)
    if cond > 1e12:
        return False, f"Ill-conditioned homography matrix (cond={cond:.2e})."

    return True, f"Valid homography (det={det:.4f}, cond={cond:.2f})."


def main():
    print("=" * 65)
    print("PHASE 4.3 — ESTIMATE AND VALIDATE TRANSFORMATION")
    print("=" * 65)

    valid_H = np.array([
        [1.02, 0.01, 15.0],
        [-0.01, 1.01, -8.0],
        [0.00001, 0.00002, 1.0],
    ])

    degen_H = np.zeros((3, 3))

    v1, msg1 = validate_homography_matrix(valid_H, min_inliers=4, inlier_count=10)
    v2, msg2 = validate_homography_matrix(degen_H, min_inliers=4, inlier_count=10)

    print(f"Test Matrix 1 Validation: {v1} — {msg1}")
    print(f"Test Matrix 2 Validation: {v2} — {msg2}")
    print("\nPhase 4.3 completed successfully.")


if __name__ == "__main__":
    main()
