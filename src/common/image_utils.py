
import cv2
import numpy as np
import matplotlib.pyplot as plt


def load_image(path):

    image = cv2.imread(
        str(path),
        cv2.IMREAD_UNCHANGED
    )

    if image is None:
        raise ValueError(f"Unable to load image: {path}")

    return image


def image_statistics(image):

    valid_pixels = image[np.isfinite(image)]

    if valid_pixels.size == 0:
        raise ValueError("Image contains no valid pixel values.")

    return {
        "height": image.shape[0],
        "width": image.shape[1],
        "shape": str(image.shape),
        "dtype": str(image.dtype),
        "min": float(np.min(valid_pixels)),
        "max": float(np.max(valid_pixels)),
        "mean": float(np.mean(valid_pixels))
    }


def prepare_display(image):

    if image.ndim == 3:

        if image.shape[2] == 3:
            return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        elif image.shape[2] == 4:
            return cv2.cvtColor(image, cv2.COLOR_BGRA2RGBA)

        return image

    if image.dtype in (np.float32, np.float64):

        valid_pixels = image[np.isfinite(image)]

        if valid_pixels.size == 0:
            return np.zeros(image.shape)

        low = np.percentile(valid_pixels, 1)
        high = np.percentile(valid_pixels, 99)

        if high <= low:
            return np.zeros(image.shape)

        display = (image - low) / (high - low)

        return np.clip(np.nan_to_num(display), 0, 1)

    return image


def display_image(image, title):

    display = prepare_display(image)

    plt.figure(figsize=(9, 6))
    plt.imshow(display, cmap="gray")
    plt.title(title)
    plt.axis("off")
    plt.tight_layout()
    plt.show()


def display_pair(
    source,
    reference,
    source_title,
    reference_title,
    metadata,
    pair_title
):

    source_display = prepare_display(source)
    reference_display = prepare_display(reference)

    source_stats = image_statistics(source)
    reference_stats = image_statistics(reference)

    fig, axes = plt.subplots(1, 2, figsize=(18, 10))

    # Source image
    axes[0].imshow(source_display, cmap="gray")

    axes[0].set_title(
        f"SOURCE IMAGE\n"
        f"{source_title}\n"
        f"Dimensions: {source_stats['width']} x {source_stats['height']}\n"
        f"Data type: {source_stats['dtype']}\n"
        f"Min: {source_stats['min']:.2f} | "
        f"Max: {source_stats['max']:.2f}",
        fontsize=9
    )

    axes[0].axis("off")

    # Reference image
    axes[1].imshow(reference_display, cmap="gray")

    axes[1].set_title(
        f"REFERENCE IMAGE - LRO\n"
        f"{reference_title}\n"
        f"Dimensions: {reference_stats['width']} x "
        f"{reference_stats['height']}\n"
        f"Data type: {reference_stats['dtype']}\n"
        f"Min: {reference_stats['min']:.2f} | "
        f"Max: {reference_stats['max']:.2f}",
        fontsize=9
    )

    axes[1].axis("off")

    metadata_text = (
        "SOURCE XML METADATA\n"
        f"Sun Azimuth: {metadata.get('Sun_azimuth_in_degree', 'Not available')}°  |  "
        f"Sun Elevation: {metadata.get('Sun_elevation_in_degree', 'Not available')}°\n"
        f"Incidence Angle: {metadata.get('Solar_incidence_angle_in_degree', 'Not available')}°  |  "
        f"Resolution: {metadata.get('Resolution_in_meter', 'Not available')} m"
    )

    fig.suptitle(
        pair_title,
        fontsize=16,
        fontweight="bold"
    )

    fig.text(
        0.5,
        0.035,
        metadata_text,
        ha="center",
        fontsize=10
    )

    plt.tight_layout(rect=[0, 0.13, 1, 0.91])

    plt.show(block=True)
    plt.close(fig)
