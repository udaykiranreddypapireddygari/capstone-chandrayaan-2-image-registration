
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import xml.etree.ElementTree as ET


# ============================================================
# 1. PROJECT PATH CONFIGURATION
# ============================================================

# Current file:
# capstone/src/phase1_setup/phase1_data_loading.py

PROJECT_DIR = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_DIR / "data_for_sih_2026"
OUTPUT_DIR = PROJECT_DIR / "outputs"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

IMAGE_EXTENSIONS = {".tif", ".tiff", ".png", ".jpg", ".jpeg"}


# ============================================================
# 2. FIND IMAGE FILES
# ============================================================

def get_image_files(folder):

    if not folder.exists():
        print("Folder not found:", folder)
        return []

    return sorted([
        file for file in folder.rglob("*")
        if file.is_file()
        and file.suffix.lower() in IMAGE_EXTENSIONS
    ])


# ============================================================
# 3. IDENTIFY SOURCE AND REFERENCE IMAGES
# ============================================================

def identify_image(filename):

    name = Path(filename).stem.lower()

    # OHRC source
    if name.endswith("_source_correctly_aligned_at_5m"):
        key = name[:-len("_source_correctly_aligned_at_5m")]
        return key, "source"

    # OHRC reference
    if name.endswith("_reference_at_5m"):
        key = name[:-len("_reference_at_5m")]
        return key, "reference"

    # IIRS source
    if name.endswith("_source"):
        key = name[:-len("_source")]
        return key, "source"

    # IIRS reference
    if name.endswith("_reference"):
        key = name[:-len("_reference")]
        return key, "reference"

    return None, None


# ============================================================
# 4. MATCH SOURCE AND REFERENCE IMAGES
# ============================================================

def get_image_pairs(folder):

    image_files = get_image_files(folder)

    source_images = {}
    reference_images = {}

    for file in image_files:

        key, image_type = identify_image(file.name)

        if key is None:
            continue

        if image_type == "source":
            source_images[key] = file

        elif image_type == "reference":
            reference_images[key] = file

    pairs = []

    for key in sorted(source_images.keys()):

        if key in reference_images:

            pairs.append({
                "key": key,
                "source": source_images[key],
                "reference": reference_images[key]
            })

    print("\n" + "-" * 60)
    print("DATASET:", folder.name.upper())
    print("-" * 60)

    print("Images discovered:", len(image_files))
    print("Source images:", len(source_images))
    print("Reference images:", len(reference_images))
    print("Matched pairs:", len(pairs))

    return pairs


# ============================================================
# 5. LOAD IMAGE
# ============================================================

def load_image(image_path):

    image = cv2.imread(
        str(image_path),
        cv2.IMREAD_UNCHANGED
    )

    if image is None:
        raise ValueError(
            f"Unable to load image: {image_path}"
        )

    return image


# ============================================================
# 6. CALCULATE IMAGE STATISTICS
# ============================================================

def image_statistics(image):

    finite_values = image[np.isfinite(image)]

    if finite_values.size == 0:
        raise ValueError("Image contains no valid pixel values.")

    return {
        "height": image.shape[0],
        "width": image.shape[1],
        "shape": str(image.shape),
        "dtype": str(image.dtype),
        "min": float(np.min(finite_values)),
        "max": float(np.max(finite_values)),
        "mean": float(np.mean(finite_values))
    }


# ============================================================
# 7. FIND MATCHING XML FILE
# ============================================================

def find_xml_file(folder, image_key):

    for xml_file in folder.rglob("*.xml"):

        if xml_file.stem.lower() == image_key.lower():
            return xml_file

    return None


# ============================================================
# 8. READ XML METADATA
# ============================================================

def read_metadata(xml_path):

    if xml_path is None:
        return {}

    try:

        tree = ET.parse(xml_path)
        root = tree.getroot()

        metadata = {}

        for element in root.iter():

            if element.text and element.text.strip():

                tag = element.tag.split("}")[-1]

                metadata[tag] = element.text.strip()

        return metadata

    except Exception as error:

        print("XML reading error:", error)
        return {}


# ============================================================
# 9. EXTRACT IMPORTANT SOURCE METADATA
# ============================================================

def get_important_metadata(metadata):

    return {
        "Sun Azimuth": metadata.get(
            "Sun_azimuth_in_degree", "Not available"
        ),

        "Sun Elevation": metadata.get(
            "Sun_elevation_in_degree", "Not available"
        ),

        "Incidence Angle": metadata.get(
            "Solar_incidence_angle_in_degree", "Not available"
        ),

        "Resolution": metadata.get(
            "Resolution_in_meter", "Not available"
        )
    }


# ============================================================
# 10. PREPARE IMAGE FOR DISPLAY
# ============================================================

def prepare_display(image):

    # Color image conversion: OpenCV BGR to Matplotlib RGB
    if image.ndim == 3:

        if image.shape[2] == 3:
            return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        elif image.shape[2] == 4:
            return cv2.cvtColor(image, cv2.COLOR_BGRA2RGBA)

        else:
            return image

    # Normalize floating-point images for visualization
    if image.dtype in (np.float32, np.float64):

        finite_values = image[np.isfinite(image)]

        if finite_values.size == 0:
            return np.zeros(image.shape, dtype=np.uint8)

        low = np.percentile(finite_values, 1)
        high = np.percentile(finite_values, 99)

        if high <= low:
            return np.zeros(image.shape, dtype=np.uint8)

        display_image = (
            (image - low) / (high - low)
        )

        display_image = np.clip(
            display_image, 0, 1
        )

        return np.nan_to_num(display_image)

    return image


# ============================================================
# 11. DISPLAY ONE IMAGE PAIR
# ============================================================

def display_pair(
    modality,
    source,
    reference,
    source_path,
    reference_path,
    source_stats,
    reference_stats,
    metadata,
    pair_number
):

    source_display = prepare_display(source)
    reference_display = prepare_display(reference)

    fig, axes = plt.subplots(
        1, 2,
        figsize=(18, 10)
    )

    # --------------------------------------------------------
    # SOURCE IMAGE
    # --------------------------------------------------------

    axes[0].imshow(
        source_display,
        cmap="gray"
    )

    axes[0].set_title(
        "SOURCE IMAGE\n"
        f"Sensor: {modality.upper()}\n"
        f"File: {source_path.name}\n"
        f"Dimensions: {source_stats['width']} x "
        f"{source_stats['height']}\n"
        f"Data type: {source_stats['dtype']}\n"
        f"Min: {source_stats['min']:.2f} | "
        f"Max: {source_stats['max']:.2f} | "
        f"Mean: {source_stats['mean']:.2f}",
        fontsize=9,
        fontweight="bold"
    )

    axes[0].axis("off")

    # --------------------------------------------------------
    # REFERENCE IMAGE
    # --------------------------------------------------------

    axes[1].imshow(
        reference_display,
        cmap="gray"
    )

    axes[1].set_title(
        "REFERENCE IMAGE\n"
        "Sensor: LRO (reference product)\n"
        f"File: {reference_path.name}\n"
        f"Dimensions: {reference_stats['width']} x "
        f"{reference_stats['height']}\n"
        f"Data type: {reference_stats['dtype']}\n"
        f"Min: {reference_stats['min']:.2f} | "
        f"Max: {reference_stats['max']:.2f} | "
        f"Mean: {reference_stats['mean']:.2f}",
        fontsize=9,
        fontweight="bold"
    )

    axes[1].axis("off")

    # --------------------------------------------------------
    # SOURCE XML METADATA
    # --------------------------------------------------------

    important = get_important_metadata(metadata)

    metadata_text = (
        "SOURCE XML METADATA\n\n"
        f"Sun Azimuth: {important['Sun Azimuth']}°     |     "
        f"Sun Elevation: {important['Sun Elevation']}°\n"
        f"Incidence Angle: {important['Incidence Angle']}°     |     "
        f"Resolution: {important['Resolution']} m"
    )

    fig.suptitle(
        f"{modality.upper()} - LUNAR IMAGE PAIR {pair_number}",
        fontsize=17,
        fontweight="bold"
    )

    fig.text(
        0.5,
        0.035,
        metadata_text,
        ha="center",
        fontsize=11,
        fontweight="bold"
    )

    plt.tight_layout(
        rect=[0, 0.15, 1, 0.90]
    )

    # --------------------------------------------------------
    # SAVE FIGURE
    # --------------------------------------------------------

    figure_path = (
        OUTPUT_DIR /
        f"{modality.lower()}_pair_{pair_number}_inspection.png"
    )

    plt.savefig(
        figure_path,
        dpi=150,
        bbox_inches="tight"
    )

    print("\nInspection image saved:", figure_path)

    # Show one pair and wait until the window is closed
    plt.show(block=True)

    plt.close(fig)


# ============================================================
# 12. PROCESS ONE PAIR
# ============================================================

def process_pair(pair, modality, pair_number):

    print("\n" + "=" * 65)
    print(f"PROCESSING {modality.upper()} - PAIR {pair_number}")
    print("=" * 65)

    source_path = pair["source"]
    reference_path = pair["reference"]

    print("\nSOURCE FILE:", source_path.name)
    print("REFERENCE FILE:", reference_path.name)

    # Load source and reference images
    source = load_image(source_path)
    reference = load_image(reference_path)

    # Calculate statistics
    source_stats = image_statistics(source)
    reference_stats = image_statistics(reference)

    print("\nSOURCE IMAGE STATISTICS")
    print(source_stats)

    print("\nREFERENCE IMAGE STATISTICS")
    print(reference_stats)

    # Find XML using the source/reference pair key
    modality_folder = DATA_DIR / modality

    xml_path = find_xml_file(
        modality_folder,
        pair["key"]
    )

    metadata = read_metadata(xml_path)

    if xml_path:
        print("\nXML FILE:", xml_path.name)
    else:
        print("\nXML FILE NOT FOUND")

    important = get_important_metadata(metadata)

    print("\nSOURCE XML METADATA")

    for key, value in important.items():
        print(f"{key}: {value}")

    # Display current pair
    display_pair(
        modality,
        source,
        reference,
        source_path,
        reference_path,
        source_stats,
        reference_stats,
        metadata,
        pair_number
    )

    # Return report information
    return {
        "Modality": modality.upper(),
        "Pair": pair["key"],

        "Source_File": source_path.name,
        "Reference_File": reference_path.name,
        "XML_File": xml_path.name if xml_path else "Not found",

        "Source_Shape": source_stats["shape"],
        "Reference_Shape": reference_stats["shape"],

        "Source_Dtype": source_stats["dtype"],
        "Reference_Dtype": reference_stats["dtype"],

        "Source_Min": source_stats["min"],
        "Source_Max": source_stats["max"],
        "Source_Mean": source_stats["mean"],

        "Reference_Min": reference_stats["min"],
        "Reference_Max": reference_stats["max"],
        "Reference_Mean": reference_stats["mean"],

        "Sun_Azimuth": important["Sun Azimuth"],
        "Sun_Elevation": important["Sun Elevation"],
        "Incidence_Angle": important["Incidence Angle"],
        "Resolution": important["Resolution"]
    }


# ============================================================
# 13. MAIN PROGRAM
# ============================================================

def main():

    print("\n" + "=" * 65)
    print("LUNAR IMAGE REGISTRATION PROJECT")
    print("PHASE 1 - DATA LOADING AND INSPECTION")
    print("=" * 65)

    print("\nProject directory:", PROJECT_DIR)
    print("Dataset directory:", DATA_DIR)
    print("Output directory:", OUTPUT_DIR)

    if not DATA_DIR.exists():

        print("\nERROR: Dataset folder not found!")
        return

    all_reports = []
    pair_number = 0

    # Process IIRS first, then OHRC
    modalities = ["IIRS", "ohrc"]

    for modality in modalities:

        modality_folder = DATA_DIR / modality

        if not modality_folder.exists():

            print("\nWARNING: Folder not found:", modality_folder)
            continue

        pairs = get_image_pairs(modality_folder)

        if not pairs:
            print("No matching pairs found in", modality)
            continue

        for pair in pairs:

            pair_number += 1

            try:

                report = process_pair(
                    pair,
                    modality,
                    pair_number
                )

                all_reports.append(report)

            except Exception as error:

                print("\nERROR PROCESSING IMAGE PAIR")
                print("Pair:", pair["key"])
                print("Reason:", error)

    # --------------------------------------------------------
    # SAVE FINAL CSV REPORT
    # --------------------------------------------------------

    if all_reports:

        report_df = pd.DataFrame(all_reports)

        report_path = (
            OUTPUT_DIR / "phase1_loading_report.csv"
        )

        report_df.to_csv(
            report_path,
            index=False
        )

        print("\n" + "=" * 65)
        print("PHASE 1 FINAL SUMMARY")
        print("=" * 65)

        print("Successfully processed pairs:", len(all_reports))
        print("Report saved:", report_path)

        print("\nFINAL REPORT")

        print(
            report_df[
                [
                    "Modality",
                    "Pair",
                    "Source_Dtype",
                    "Reference_Dtype",
                    "Incidence_Angle"
                ]
            ].to_string(index=False)
        )

    else:

        print("\nNo image pairs were successfully processed.")

    print("\nPHASE 1 COMPLETED")


# ============================================================
# 14. EXECUTE PROGRAM
# ============================================================

if __name__ == "__main__":
    main()
