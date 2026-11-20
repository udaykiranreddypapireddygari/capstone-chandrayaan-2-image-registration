
import cv2
import numpy as np


# --------------------------------------------------
# 1. CONVERT IMAGE TO GRAYSCALE
# --------------------------------------------------

def to_grayscale(image):
    """
    Convert an image to grayscale.

    Supports:
    - Grayscale images
    - BGR images
    - BGRA images
    """

    if image.ndim == 2:
        return image.copy()

    if image.ndim == 3:

        if image.shape[2] == 3:
            return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        if image.shape[2] == 4:
            return cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)

    raise ValueError(
        f"Unsupported image shape: {image.shape}"
    )


# --------------------------------------------------
# 2. NORMALIZE IMAGE TO 8-BIT
# --------------------------------------------------

def normalize_to_uint8(image):
    """
    Convert an image to uint8 (0-255).

    Important:
    - Original image is not modified.
    - uint8 images are copied directly.
    - Float images are scaled using the 1st and 99th
      percentiles to reduce the effect of extreme values.
    - NaN and infinite values are handled safely.

    This representation is suitable for SIFT and AKAZE.
    """

    gray = to_grayscale(image)

    if gray.dtype == np.uint8:
        return gray.copy()

    valid_pixels = gray[np.isfinite(gray)]

    if valid_pixels.size == 0:
        raise ValueError("Image has no valid pixel values.")

    low = np.percentile(valid_pixels, 1)
    high = np.percentile(valid_pixels, 99)

    if high <= low:
        return np.zeros(gray.shape, dtype=np.uint8)

    safe_image = np.nan_to_num(
        gray,
        nan=low,
        posinf=high,
        neginf=low
    )

    scaled = (safe_image - low) / (high - low)

    scaled = np.clip(scaled, 0, 1)

    return (scaled * 255).astype(np.uint8)


# --------------------------------------------------
# 3. APPLY CLAHE
# --------------------------------------------------

def apply_clahe(
    image,
    clip_limit=2.0,
    tile_grid_size=(8, 8)
):
    """
    Apply CLAHE (Contrast Limited Adaptive
    Histogram Equalization).

    Input:
        uint8 grayscale image

    Output:
        uint8 grayscale image
    """

    if image.dtype != np.uint8:
        raise ValueError(
            "CLAHE requires a uint8 image. "
            "Call normalize_to_uint8() first."
        )

    clahe = cv2.createCLAHE(
        clipLimit=clip_limit,
        tileGridSize=tile_grid_size
    )

    return clahe.apply(image)


# --------------------------------------------------
# 4. PREPARE IMAGE FOR LOFTR
# --------------------------------------------------

def prepare_loftr_image(image):
    """
    Prepare a grayscale image for LoFTR.

    Output:
        float32 image with values between 0 and 1.

    The batch and channel dimensions required by
    PyTorch/Kornia will be added in the LoFTR stage.
    """

    uint8_image = normalize_to_uint8(image)

    loftr_image = uint8_image.astype(
        np.float32
    ) / 255.0

    return np.clip(loftr_image, 0.0, 1.0)


# --------------------------------------------------
# 5. PREPARE BOTH IMAGE VERSIONS
# --------------------------------------------------

def prepare_image_versions(image):
    """
    Create two versions of the same image:

    1. Without CLAHE
    2. With CLAHE

    For each version, return:
    - uint8 image for SIFT and AKAZE
    - float32 image in [0, 1] for LoFTR
    """

    # Convert original image to grayscale uint8
    normal_image = normalize_to_uint8(image)

    # Apply CLAHE to create enhanced version
    clahe_image = apply_clahe(normal_image)

    return {
        "without_clahe": {
            "uint8": normal_image,
            "loftr": prepare_loftr_image(normal_image)
        },

        "with_clahe": {
            "uint8": clahe_image,
            "loftr": prepare_loftr_image(clahe_image)
        }
    }
