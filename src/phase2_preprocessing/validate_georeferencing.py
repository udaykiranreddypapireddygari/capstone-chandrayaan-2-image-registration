
from pathlib import Path

import rasterio
from rasterio.transform import from_gcps

from src.common.config import OUTPUT_DIR
from src.phase2_preprocessing.georeference_source_images import (
    find_matching_image,
    find_xml_files,
)

OUTPUT_DIR = Path(OUTPUT_DIR) / "phase2_georeferenced"


def validate_image(xml_path):

    output_path = OUTPUT_DIR / f"{xml_path.stem}_georeferenced.tif"
    reference_path = find_matching_image(xml_path, "reference")

    if not output_path.exists() or reference_path is None:
        print("MISSING OUTPUT OR REFERENCE:", xml_path.stem)
        return

    with rasterio.open(output_path) as src, \
            rasterio.open(reference_path) as ref:

        gcps, gcp_crs = src.gcps

        print("\n" + "=" * 70)
        print("IMAGE:", xml_path.stem)
        print("=" * 70)

        # -----------------------------------------
        # 1. CHECK GCP COUNT
        # -----------------------------------------

        print("\nGCP count:", len(gcps))

        if len(gcps) != 4:
            print("FAIL: Expected exactly 4 GCPs")
            return

        # -----------------------------------------
        # 2. CHECK CRS
        # -----------------------------------------

        crs_matches = gcp_crs == ref.crs

        print("GCP CRS matches reference:", crs_matches)
        print("GCP CRS:", gcp_crs)
        print("Reference CRS:", ref.crs)

        if not crs_matches:
            print("WARNING: CRS mismatch")

        # -----------------------------------------
        # 3. CALCULATE AFFINE TRANSFORMATION
        # -----------------------------------------

        transform = from_gcps(gcps)

        print("\nCalculated affine transformation:")
        print(transform)

        # -----------------------------------------
        # 4. CALCULATE GCP RESIDUALS
        # -----------------------------------------

        residuals = []

        for gcp in gcps:

            predicted_x, predicted_y = transform * (
                gcp.col,
                gcp.row,
            )

            error = (
                (predicted_x - gcp.x) ** 2
                + (predicted_y - gcp.y) ** 2
            ) ** 0.5

            residuals.append(error)

        print("\nGCP residuals:")
        print([round(value, 6) for value in residuals])

        print(
            "Maximum residual:",
            round(max(residuals), 6),
        )

        # -----------------------------------------
        # 5. CALCULATE ERRORS IN REFERENCE PIXELS
        # -----------------------------------------

        inverse_ref = ~ref.transform

        print("\nGCP errors in reference pixels:")

        pixel_errors = []

        for gcp in gcps:

            # Predicted geographic position from affine transform
            predicted_x, predicted_y = transform * (
                gcp.col,
                gcp.row,
            )

            # Convert predicted coordinates to reference pixels
            predicted_col, predicted_row = inverse_ref * (
                predicted_x,
                predicted_y,
            )

            # Convert actual GCP coordinates to reference pixels
            actual_col, actual_row = inverse_ref * (
                gcp.x,
                gcp.y,
            )

            pixel_error = (
                (predicted_col - actual_col) ** 2
                + (predicted_row - actual_row) ** 2
            ) ** 0.5

            pixel_errors.append(pixel_error)

            print(
                gcp.id,
                "Error:",
                round(pixel_error, 3),
                "reference pixels",
            )

        print(
            "Maximum reference-pixel error:",
            round(max(pixel_errors), 3),
        )

        # -----------------------------------------
        # 6. CHECK GCP LOCATIONS INSIDE REFERENCE
        # -----------------------------------------

        print("\nReference image corner positions:")

        for gcp in gcps:

            column, row = inverse_ref * (
                gcp.x,
                gcp.y,
            )

            inside = (
                0 <= column < ref.width
                and 0 <= row < ref.height
            )

            print(
                gcp.id,
                "Reference pixel:",
                (round(column, 2), round(row, 2)),
                "Inside:",
                inside,
            )

        # -----------------------------------------
        # 7. VALIDATION SUMMARY
        # -----------------------------------------

        all_inside = all(
            0 <= (inverse_ref * (gcp.x, gcp.y))[0] < ref.width
            and 0 <= (inverse_ref * (gcp.x, gcp.y))[1] < ref.height
            for gcp in gcps
        )

        print("\nVALIDATION SUMMARY")
        print("Four GCPs available:", len(gcps) == 4)
        print("CRS matches:", crs_matches)
        print("All GCPs inside reference:", all_inside)
        print(
            "Maximum GCP error:",
            round(max(pixel_errors), 3),
            "reference pixels",
        )


def main():

    xml_files = find_xml_files()

    print("\n==========================================")
    print(" PHASE 2 - GEOREFERENCING VALIDATION")
    print("==========================================")

    print("Images to validate:", len(xml_files))

    for xml_path in xml_files:

        output_path = OUTPUT_DIR / (
            f"{xml_path.stem}_georeferenced.tif"
        )

        if output_path.exists():
            validate_image(xml_path)
        else:
            print("\nSKIPPED:", xml_path.stem)
            print("Reason: Georeferenced output not available")

    print("\n==========================================")
    print(" VALIDATION COMPLETED")
    print("==========================================")


if __name__ == "__main__":
    main()
