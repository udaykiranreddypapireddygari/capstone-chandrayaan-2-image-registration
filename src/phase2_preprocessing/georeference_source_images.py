import csv
from pathlib import Path

import rasterio
from rasterio.control import GroundControlPoint

from src.common.config import DATA_DIR, OUTPUT_DIR
from src.common.xml_utils import read_metadata


# --------------------------------------------------
# PATHS AND SETTINGS
# --------------------------------------------------

OUTPUT_DIR = Path(OUTPUT_DIR) / "phase2_georeferenced"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CORNERS = ["topleft", "topright", "bottomright", "bottomleft"]


# --------------------------------------------------
# FIND XML AND MATCHING TIFF FILES
# --------------------------------------------------

def find_xml_files():
    return sorted(
        path
        for path in Path(DATA_DIR).rglob("*")
        if path.is_file() and path.suffix.lower() == ".xml"
    )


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
# EXTRACT CORNER COORDINATES FROM XML
# --------------------------------------------------

def get_corner_coordinates(metadata):
    projection = metadata.get("projection", "").strip().lower()

    if "selenographic" in projection:
        suffix = ""
        coordinate_type = "GEOGRAPHIC"

    elif "polar stereographic" in projection:
        suffix = "_en"
        coordinate_type = "PROJECTED"

    else:
        return None, projection, "UNKNOWN"

    coordinates = {}

    for corner in CORNERS:
        x_key = f"{corner}_longitude{suffix}"
        y_key = f"{corner}_latitude{suffix}"

        x_value = metadata.get(x_key)
        y_value = metadata.get(y_key)

        if x_value is None or y_value is None:
            return None, projection, coordinate_type

        try:
            x = float(x_value)
            y = float(y_value)
        except (ValueError, TypeError):
            return None, projection, coordinate_type

        coordinates[corner] = (x, y)

    return coordinates, projection, coordinate_type


# --------------------------------------------------
# VALIDATE XML COORDINATES AGAINST REFERENCE TIFF
# --------------------------------------------------

def check_reference_overlap(coordinates, reference):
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
            "inside": inside,
        }

    return results


# --------------------------------------------------
# CHECK CRS COMPATIBILITY
# --------------------------------------------------

def check_crs_compatibility(coordinate_type, reference):

    if reference.crs is None:
        return False, "Reference TIFF has no CRS"

    if coordinate_type == "GEOGRAPHIC":

        if not reference.crs.is_geographic:
            return False, "Expected geographic CRS but reference is not geographic"

    elif coordinate_type == "PROJECTED":

        if not reference.crs.is_projected:
            return False, "Expected projected CRS but reference is not projected"

    else:
        return False, "Unknown coordinate type"

    return True, "CRS type is compatible"


# --------------------------------------------------
# CREATE GROUND CONTROL POINTS
# --------------------------------------------------

def create_gcps(coordinates, width, height):

    pixel_positions = {
        "topleft": (0, 0),
        "topright": (width, 0),
        "bottomright": (width, height),
        "bottomleft": (0, height),
    }

    gcps = []

    for corner in CORNERS:

        x, y = coordinates[corner]
        column, row = pixel_positions[corner]

        gcp = GroundControlPoint(
            row=row,
            col=column,
            x=x,
            y=y,
            id=corner,
        )

        gcps.append(gcp)

    return gcps


# --------------------------------------------------
# WRITE GEOREFERENCED TIFF
# --------------------------------------------------

def save_georeferenced_image(
    source_path,
    output_path,
    gcps,
    reference_crs,
    xml_path,
    projection,
    reference_path,
):

    with rasterio.open(source_path) as source:

        profile = source.profile.copy()

        profile.update(
            driver="GTiff",
            compress="deflate",
        )

        with rasterio.open(output_path, "w", **profile) as destination:

            for band_number in range(1, source.count + 1):
                destination.write(
                    source.read(band_number),
                    band_number,
                )

            destination.gcps = (gcps, reference_crs)

            destination.update_tags(
                GEOREFERENCING_METHOD="XML_CORNER_GCPS",
                SOURCE_XML=xml_path.name,
                REFERENCE_IMAGE=reference_path.name,
                XML_PROJECTION=projection,
                GCP_COUNT=str(len(gcps)),
            )


# --------------------------------------------------
# PROCESS ONE IMAGE PAIR
# --------------------------------------------------

def process_pair(xml_path):

    metadata = read_metadata(xml_path)

    source_path = find_matching_image(xml_path, "source")
    reference_path = find_matching_image(xml_path, "reference")

    result = {
        "image": xml_path.stem,
        "status": "FAILED",
        "coordinate_type": "",
        "reference_crs": "",
        "corners_inside": 0,
        "gcp_count": 0,
        "output": "",
        "remarks": "",
    }

    if source_path is None:
        result["remarks"] = "Source TIFF not found"
        return result

    if reference_path is None:
        result["remarks"] = "Reference TIFF not found"
        return result

    coordinates, projection, coordinate_type = (
        get_corner_coordinates(metadata)
    )

    result["coordinate_type"] = coordinate_type

    if coordinates is None:
        result["remarks"] = "Could not extract all four XML corners"
        return result

    with rasterio.open(source_path) as source:
        width = source.width
        height = source.height

    with rasterio.open(reference_path) as reference:

        result["reference_crs"] = (
            reference.crs.to_string()
            if reference.crs
            else "None"
        )

        compatible, message = check_crs_compatibility(
            coordinate_type,
            reference,
        )

        if not compatible:
            result["status"] = "SKIPPED"
            result["remarks"] = message
            return result

        overlap = check_reference_overlap(
            coordinates,
            reference,
        )

        corners_inside = sum(
            1 for value in overlap.values()
            if value["inside"]
        )

        result["corners_inside"] = corners_inside

        if corners_inside != 4:
            result["status"] = "REVIEW_REQUIRED"
            result["remarks"] = (
                "Not all four XML corners fall inside reference image"
            )
            return result

        gcps = create_gcps(
            coordinates,
            width,
            height,
        )

        output_path = OUTPUT_DIR / f"{xml_path.stem}_georeferenced.tif"

        save_georeferenced_image(
            source_path=source_path,
            output_path=output_path,
            gcps=gcps,
            reference_crs=reference.crs,
            xml_path=xml_path,
            projection=projection,
            reference_path=reference_path,
        )

        result["status"] = "GCP_GEOREFERENCED"
        result["gcp_count"] = len(gcps)
        result["output"] = str(output_path)
        result["remarks"] = (
            "Four XML corner GCPs written; further spatial validation required"
        )

    return result


# --------------------------------------------------
# MAIN
# --------------------------------------------------

def main():

    xml_files = find_xml_files()

    print("\n======================================")
    print(" PHASE 2 - SOURCE GEOREFERENCING")
    print("======================================")

    print(f"\nXML files found: {len(xml_files)}")

    results = []

    for index, xml_path in enumerate(xml_files, start=1):

        print(f"\n[{index}/{len(xml_files)}] {xml_path.stem}")

        result = process_pair(xml_path)

        results.append(result)

        print("Status:", result["status"])
        print("Coordinate type:", result["coordinate_type"])
        print("Corners inside reference:", result["corners_inside"], "/ 4")
        print("Remarks:", result["remarks"])

        if result["output"]:
            print("Output:", result["output"])

    report_path = OUTPUT_DIR / "georeferencing_report.csv"

    with open(report_path, "w", newline="", encoding="utf-8") as csv_file:

        fieldnames = [
            "image",
            "status",
            "coordinate_type",
            "reference_crs",
            "corners_inside",
            "gcp_count",
            "output",
            "remarks",
        ]

        writer = csv.DictWriter(
            csv_file,
            fieldnames=fieldnames,
        )

        writer.writeheader()
        writer.writerows(results)

    print("\n======================================")
    print(" GEOREFERENCING SUMMARY")
    print("======================================")

    for result in results:
        print(
            result["image"],
            "->",
            result["status"],
        )

    print("\nReport saved at:")
    print(report_path)

    print("\nProcessing completed.")


if __name__ == "__main__":
    main()