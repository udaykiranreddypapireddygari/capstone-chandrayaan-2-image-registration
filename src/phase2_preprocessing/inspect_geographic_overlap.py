
import csv
from pathlib import Path

import rasterio

from src.common.config import DATA_DIR, OUTPUT_DIR
from src.common.xml_utils import read_metadata


# --------------------------------------------------
# 1. CONFIGURATION
# --------------------------------------------------

REPORT_DIR = OUTPUT_DIR / "phase2_geographic_analysis"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

CORNERS = [
    "topleft",
    "topright",
    "bottomright",
    "bottomleft",
]


# --------------------------------------------------
# 2. FIND ALL XML FILES WITHOUT DUPLICATES
# --------------------------------------------------

def find_xml_files():

    xml_files = {
        path.resolve()
        for path in DATA_DIR.rglob("*")
        if path.is_file() and path.suffix.lower() == ".xml"
    }

    return sorted(xml_files)


# --------------------------------------------------
# 3. FIND MATCHING SOURCE AND REFERENCE IMAGES
# --------------------------------------------------

def find_matching_image(xml_path, image_type):

    stem = xml_path.stem
    folder = xml_path.parent

    if image_type == "source":

        patterns = [
            f"{stem}_source.tif",
            f"{stem}_source.tiff",
            f"{stem}_source_correctly_aligned_at_5m.tif",
            f"{stem}_source_correctly_aligned_at_5m.tiff",
        ]

    else:

        patterns = [
            f"{stem}_reference.tif",
            f"{stem}_reference.tiff",
            f"{stem}_reference_at_5m.tif",
            f"{stem}_reference_at_5m.tiff",
        ]

    for pattern in patterns:

        candidate = folder / pattern

        if candidate.exists():
            return candidate

    return None


# --------------------------------------------------
# 4. EXTRACT XML CORNER COORDINATES
# --------------------------------------------------

def get_corner_coordinates(metadata):

    projection = metadata.get("projection", "").strip().lower()

    coordinates = {}

    for corner in CORNERS:

        if "polar stereographic" in projection:

            x_key = f"{corner}_longitude_en"
            y_key = f"{corner}_latitude_en"

        else:

            x_key = f"{corner}_longitude"
            y_key = f"{corner}_latitude"

        x_value = metadata.get(x_key)
        y_value = metadata.get(y_key)

        if x_value is None or y_value is None:
            return None, projection

        try:

            x = float(x_value)
            y = float(y_value)

        except (ValueError, TypeError):

            return None, projection

        coordinates[corner] = (x, y)

    return coordinates, projection


# --------------------------------------------------
# 5. CONVERT CORNERS TO REFERENCE PIXEL COORDINATES
# --------------------------------------------------

def convert_to_reference_pixels(coordinates, reference):

    results = {}

    inverse_transform = ~reference.transform

    for corner, (x, y) in coordinates.items():

        column, row = inverse_transform * (x, y)

        inside = (
            0 <= column < reference.width
            and 0 <= row < reference.height
        )

        results[corner] = {
            "column": round(column, 2),
            "row": round(row, 2),
            "inside_reference": inside,
        }

    return results


# --------------------------------------------------
# 6. ANALYSE ONE IMAGE PAIR
# --------------------------------------------------

def analyse_pair(xml_path):

    print("\n" + "=" * 65)
    print("XML:", xml_path.name)

    record = {
        "pair": xml_path.stem,
        "sensor": xml_path.parent.name,
        "status": "FAILED",
        "projection": "",
        "source_width": "",
        "source_height": "",
        "reference_width": "",
        "reference_height": "",
        "reference_crs": "",
        "corners_inside": "",
    }

    try:

        metadata = read_metadata(xml_path)

        source_path = find_matching_image(xml_path, "source")
        reference_path = find_matching_image(xml_path, "reference")

        if source_path is None:

            print("ERROR: Source image not found.")
            record["status"] = "SOURCE_NOT_FOUND"
            return record

        if reference_path is None:

            print("ERROR: Reference image not found.")
            record["status"] = "REFERENCE_NOT_FOUND"
            return record

        coordinates, projection = get_corner_coordinates(metadata)

        record["projection"] = projection

        print("Projection:", projection)
        print("Source:", source_path.name)
        print("Reference:", reference_path.name)

        if coordinates is None:

            print("ERROR: Required XML corner coordinates missing.")
            record["status"] = "COORDINATES_MISSING"
            return record

        with rasterio.open(source_path) as source, \
             rasterio.open(reference_path) as reference:

            record["source_width"] = source.width
            record["source_height"] = source.height

            record["reference_width"] = reference.width
            record["reference_height"] = reference.height

            record["reference_crs"] = str(reference.crs)

            print("\nSOURCE")
            print("Dimensions:", source.width, "x", source.height)
            print("CRS:", source.crs)

            print("\nREFERENCE")
            print("Dimensions:", reference.width, "x", reference.height)
            print("CRS:", reference.crs)
            print("Resolution:", reference.res)

            print("\nCORNER POSITIONS IN REFERENCE PIXELS")

            pixel_results = convert_to_reference_pixels(
                coordinates,
                reference
            )

            for corner, result in pixel_results.items():

                print(
                    f"{corner:15} "
                    f"Column: {result['column']:10} "
                    f"Row: {result['row']:10} "
                    f"Inside: {result['inside_reference']}"
                )

                record[f"{corner}_column"] = result["column"]
                record[f"{corner}_row"] = result["row"]
                record[f"{corner}_inside"] = result["inside_reference"]

            inside_count = sum(
                result["inside_reference"]
                for result in pixel_results.values()
            )

            record["corners_inside"] = inside_count
            record["status"] = "ANALYSED"

            print("\nCorners inside reference:", inside_count, "/ 4")

            print(
                "NOTE: This is a metadata-based estimate, "
                "not proof of exact image alignment."
            )

    except Exception as error:

        print("ERROR:", error)
        record["status"] = f"ERROR: {error}"

    return record


# --------------------------------------------------
# 7. PROCESS ALL UNIQUE XML FILES
# --------------------------------------------------

def main():

    print("\nPHASE 2.2 - GEOGRAPHIC OVERLAP ANALYSIS")
    print("=" * 65)

    xml_files = find_xml_files()

    print("Unique XML files found:", len(xml_files))

    if len(xml_files) != 6:

        print(
            "WARNING: Expected 6 XML files, "
            f"but found {len(xml_files)}."
        )

    if not xml_files:

        print("ERROR: No XML files found.")
        return

    all_results = []

    for index, xml_path in enumerate(xml_files, start=1):

        print(f"\nPROCESSING PAIR {index}/{len(xml_files)}")

        result = analyse_pair(xml_path)

        all_results.append(result)

    # --------------------------------------------------
    # 8. SAVE CSV REPORT
    # --------------------------------------------------

    csv_path = REPORT_DIR / "geographic_overlap_report.csv"

    fieldnames = [
        "pair",
        "sensor",
        "status",
        "projection",
        "source_width",
        "source_height",
        "reference_width",
        "reference_height",
        "reference_crs",
        "corners_inside",
    ]

    for corner in CORNERS:

        fieldnames.extend([
            f"{corner}_column",
            f"{corner}_row",
            f"{corner}_inside",
        ])

    with open(csv_path, "w", newline="", encoding="utf-8") as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames,
            extrasaction="ignore"
        )

        writer.writeheader()
        writer.writerows(all_results)

    # --------------------------------------------------
    # 9. FINAL SUMMARY
    # --------------------------------------------------

    successful = sum(
        result["status"] == "ANALYSED"
        for result in all_results
    )

    print("\n" + "=" * 65)
    print("GEOGRAPHIC ANALYSIS COMPLETED")
    print("=" * 65)

    print("Unique XML files:", len(xml_files))
    print("Pairs processed:", len(all_results))
    print("Pairs analysed:", successful)
    print("Pairs failed:", len(all_results) - successful)

    print("\nCSV report saved at:")
    print(csv_path)


if __name__ == "__main__":
    main()
