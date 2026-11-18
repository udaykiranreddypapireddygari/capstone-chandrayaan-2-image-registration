

import csv
import sys
from pathlib import Path

# Add the capstone root directory to Python's import path
PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.common.config import DATA_DIR, OUTPUT_DIR, IMAGE_EXTENSIONS

from src.common.image_utils import (
    load_image,
    image_statistics,
    display_pair
)

from src.common.xml_utils import read_metadata

# --------------------------------------------------
# 1. IDENTIFY SOURCE AND REFERENCE IMAGES
# --------------------------------------------------

def identify_image(image_path):

    name = image_path.stem.lower()

    suffixes = [
        ("_source_correctly_aligned_at_5m", "source"),
        ("_reference_at_5m", "reference"),
        ("_source", "source"),
        ("_reference", "reference")
    ]

    for suffix, role in suffixes:

        if name.endswith(suffix):
            pair_key = name[:-len(suffix)]
            return pair_key, role

    return None, None


# --------------------------------------------------
# 2. FIND IMAGE PAIRS
# --------------------------------------------------

def get_image_pairs(modality_folder):

    sources = {}
    references = {}

    for file_path in modality_folder.rglob("*"):

        if not file_path.is_file():
            continue

        if file_path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue

        pair_key, role = identify_image(file_path)

        if role == "source":
            sources[pair_key] = file_path

        elif role == "reference":
            references[pair_key] = file_path

    pairs = []

    for pair_key in sorted(sources.keys()):

        if pair_key in references:

            pairs.append({
                "key": pair_key,
                "source": sources[pair_key],
                "reference": references[pair_key]
            })

        else:
            print(f"WARNING: Reference image missing for {pair_key}")

    for pair_key in references:

        if pair_key not in sources:
            print(f"WARNING: Source image missing for {pair_key}")

    return pairs


# --------------------------------------------------
# 3. FIND MATCHING XML FILE
# --------------------------------------------------

def find_xml_file(modality_folder, pair_key):

    for xml_path in modality_folder.rglob("*.xml"):

        if xml_path.stem.lower() == pair_key.lower():
            return xml_path

    return None


# --------------------------------------------------
# 4. GET METADATA VALUE
# --------------------------------------------------

def get_metadata_value(metadata, possible_names):

    for name in possible_names:

        for key, value in metadata.items():

            if key.lower() == name.lower():
                return value

    return "Not Available"


# --------------------------------------------------
# 5. PROCESS ONE IMAGE PAIR
# --------------------------------------------------

def process_pair(pair, modality, pair_number):

    source_path = pair["source"]
    reference_path = pair["reference"]

    print("\n" + "=" * 65)
    print(f"PROCESSING PAIR {pair_number}")
    print(f"MODALITY: {modality.upper()}")
    print("=" * 65)

    # Load source image
    source_image = load_image(source_path)

    # Load reference image
    reference_image = load_image(reference_path)

    # Find matching XML
    xml_path = find_xml_file(
        DATA_DIR / modality,
        pair["key"]
    )

    # Read XML metadata
    if xml_path is not None:
        metadata = read_metadata(xml_path)
        xml_name = xml_path.name
    else:
        metadata = {}
        xml_name = "Not Found"

        print("WARNING: Matching XML file not found.")

    # Calculate image statistics
    source_stats = image_statistics(source_image)
    reference_stats = image_statistics(reference_image)

    # Display information in terminal
    print("\nSOURCE IMAGE")
    print("Filename:", source_path.name)
    print("Shape:", source_image.shape)
    print("Data type:", source_image.dtype)
    print("Statistics:", source_stats)

    print("\nREFERENCE IMAGE - LRO")
    print("Filename:", reference_path.name)
    print("Shape:", reference_image.shape)
    print("Data type:", reference_image.dtype)
    print("Statistics:", reference_stats)

    print("\nSOURCE XML METADATA")
    print("XML File:", xml_name)

    print(
        "Sun Azimuth:",
        get_metadata_value(
            metadata,
            ["Sun_azimuth_in_degree"]
        )
    )

    print(
        "Sun Elevation:",
        get_metadata_value(
            metadata,
            ["Sun_elevation_in_degree"]
        )
    )

    print(
        "Incidence Angle:",
        get_metadata_value(
            metadata,
            ["Solar_incidence_angle_in_degree"]
        )
    )

    print(
        "Resolution:",
        get_metadata_value(
            metadata,
            ["Resolution_in_meter"]
        )
    )

    # Display source and reference together
    display_pair(
        source_image,
        reference_image,
        f"SOURCE IMAGE\n{source_path.name}",
        reference_path.name,
        metadata,
        f"{modality.upper()} - LUNAR IMAGE PAIR {pair_number}"
    )

    # Prepare report information
    report = {
        "pair_number": pair_number,
        "modality": modality.upper(),
        "pair_key": pair["key"],
        "source_filename": source_path.name,
        "reference_filename": reference_path.name,
        "xml_filename": xml_name,

        "source_shape": str(source_image.shape),
        "source_dtype": str(source_image.dtype),
        "source_min": source_stats["min"],
        "source_max": source_stats["max"],
        "source_mean": source_stats["mean"],

        "reference_shape": str(reference_image.shape),
        "reference_dtype": str(reference_image.dtype),
        "reference_min": reference_stats["min"],
        "reference_max": reference_stats["max"],
        "reference_mean": reference_stats["mean"],

        "sun_azimuth": get_metadata_value(
            metadata, ["Sun_azimuth_in_degree"]
        ),

        "sun_elevation": get_metadata_value(
            metadata, ["Sun_elevation_in_degree"]
        ),

        "incidence_angle": get_metadata_value(
            metadata, ["Solar_incidence_angle_in_degree"]
        ),

        "resolution": get_metadata_value(
            metadata, ["Resolution_in_meter"]
        )
    }

    return report


# --------------------------------------------------
# 6. SAVE PHASE 1 REPORT
# --------------------------------------------------

def save_report(reports):

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    report_path = OUTPUT_DIR / "phase1_loading_report.csv"

    if not reports:
        print("\nNo reports available to save.")
        return

    with open(
        report_path,
        "w",
        newline="",
        encoding="utf-8"
    ) as csv_file:

        writer = csv.DictWriter(
            csv_file,
            fieldnames=reports[0].keys()
        )

        writer.writeheader()
        writer.writerows(reports)

    print("\nReport saved successfully:")
    print(report_path)


# --------------------------------------------------
# 7. MAIN FUNCTION
# --------------------------------------------------

def main():

    print("\n============================================")
    print("LUNAR IMAGE DATA LOADING - PHASE 1")
    print("============================================")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    modalities = ["IIRS", "ohrc"]

    reports = []
    pair_number = 0

    for modality in modalities:

        modality_folder = DATA_DIR / modality

        if not modality_folder.exists():

            print(
                f"\nWARNING: Dataset folder not found: "
                f"{modality_folder}"
            )

            continue

        print("\n--------------------------------------------")
        print(f"SCANNING {modality.upper()} DATASET")
        print("--------------------------------------------")

        pairs = get_image_pairs(modality_folder)

        print(f"Matched image pairs: {len(pairs)}")

        for pair in pairs:

            pair_number += 1

            try:

                report = process_pair(
                    pair,
                    modality,
                    pair_number
                )

                reports.append(report)

            except Exception as error:

                print(
                    f"\nERROR processing pair {pair['key']}: "
                    f"{error}"
                )

    # Save CSV report
    save_report(reports)

    print("\n============================================")
    print("PHASE 1 COMPLETED")
    print("============================================")

    print("Total pairs processed:", len(reports))
    print("Total pairs found:", pair_number)

    print("\nCheck the outputs folder for the CSV report.")


# --------------------------------------------------
# 8. RUN PROGRAM
# --------------------------------------------------

if __name__ == "__main__":
    main()
