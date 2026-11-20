
import csv
from pathlib import Path

import numpy as np
import rasterio

from src.common.config import DATA_DIR, OUTPUT_DIR


# --------------------------------------------------
# 1. CONFIGURATION
# --------------------------------------------------

REPORT_DIR = Path(OUTPUT_DIR) / "phase2_preprocessing" / "intensity_reports"

REPORT_DIR.mkdir(parents=True, exist_ok=True)

CSV_PATH = REPORT_DIR / "intensity_statistics.csv"

PERCENTILES = [1, 5, 50, 95, 99]


# --------------------------------------------------
# 2. FIND ALL TIFF IMAGES
# --------------------------------------------------

def find_tiff_files():

    image_files = [
        path
        for path in DATA_DIR.rglob("*")
        if path.is_file()
        and path.suffix.lower() in {".tif", ".tiff"}
    ]

    return sorted(set(path.resolve() for path in image_files))


# --------------------------------------------------
# 3. IDENTIFY IMAGE TYPE
# --------------------------------------------------

def identify_image_type(image_path):

    name = image_path.stem.lower()

    if "source" in name:
        return "SOURCE"

    if "reference" in name:
        return "REFERENCE"

    return "UNKNOWN"


# --------------------------------------------------
# 4. CALCULATE BAND STATISTICS
# --------------------------------------------------

def calculate_band_statistics(dataset, band_index):

    band = dataset.read(
        band_index,
        masked=True
    )

    # Extract unmasked values
    values = np.asarray(band.compressed())

    # Remove NaN and infinite values
    values = values[np.isfinite(values)]

    total_pixels = dataset.height * dataset.width

    valid_count = values.size
    invalid_count = total_pixels - valid_count

    if valid_count == 0:

        return {
            "valid_pixels": 0,
            "invalid_pixels": invalid_count,
            "minimum": "",
            "maximum": "",
            "mean": "",
            "std": "",
            "p1": "",
            "p5": "",
            "p50": "",
            "p95": "",
            "p99": "",
        }

    percentile_values = np.percentile(
        values,
        PERCENTILES
    )

    return {
        "valid_pixels": valid_count,
        "invalid_pixels": invalid_count,

        "minimum": float(np.min(values)),
        "maximum": float(np.max(values)),

        "mean": float(np.mean(values)),
        "std": float(np.std(values)),

        "p1": float(percentile_values[0]),
        "p5": float(percentile_values[1]),
        "p50": float(percentile_values[2]),
        "p95": float(percentile_values[3]),
        "p99": float(percentile_values[4]),
    }


# --------------------------------------------------
# 5. INSPECT ONE TIFF IMAGE
# --------------------------------------------------

def inspect_image(image_path):

    print("\n" + "=" * 65)
    print("IMAGE:", image_path.name)
    print("=" * 65)

    records = []

    try:

        with rasterio.open(image_path) as dataset:

            image_type = identify_image_type(image_path)

            print("Image type:", image_type)
            print("Dimensions:", dataset.width, "x", dataset.height)
            print("Band count:", dataset.count)
            print("Data types:", dataset.dtypes)
            print("CRS:", dataset.crs)
            print("NoData:", dataset.nodata)

            for band_index in range(1, dataset.count + 1):

                stats = calculate_band_statistics(
                    dataset,
                    band_index
                )

                record = {
                    "image_name": image_path.name,
                    "relative_path": str(
                        image_path.relative_to(DATA_DIR)
                    ),
                    "image_type": image_type,

                    "width": dataset.width,
                    "height": dataset.height,

                    "band_count": dataset.count,
                    "band_index": band_index,

                    "data_type": dataset.dtypes[band_index - 1],

                    "crs": str(dataset.crs),
                    "nodata_value": dataset.nodata,

                    **stats,

                    "status": (
                        "INSPECTED"
                        if stats["valid_pixels"] > 0
                        else "NO_VALID_PIXELS"
                    ),
                }

                records.append(record)

                print(f"\nBand {band_index}")

                print("Valid pixels:", stats["valid_pixels"])
                print("Invalid pixels:", stats["invalid_pixels"])

                if stats["valid_pixels"] > 0:

                    print("Minimum:", stats["minimum"])
                    print("Maximum:", stats["maximum"])
                    print("Mean:", round(stats["mean"], 4))
                    print("Standard deviation:", round(stats["std"], 4))

                    print("1st percentile:", stats["p1"])
                    print("5th percentile:", stats["p5"])
                    print("50th percentile:", stats["p50"])
                    print("95th percentile:", stats["p95"])
                    print("99th percentile:", stats["p99"])

                else:

                    print("WARNING: No valid pixels found.")

    except Exception as error:

        print("ERROR:", error)

        records.append({
            "image_name": image_path.name,
            "relative_path": str(image_path),
            "image_type": identify_image_type(image_path),
            "status": f"ERROR: {error}",
        })

    return records


# --------------------------------------------------
# 6. SAVE CSV REPORT
# --------------------------------------------------

def save_report(all_records):

    fieldnames = [
        "image_name",
        "relative_path",
        "image_type",
        "width",
        "height",
        "band_count",
        "band_index",
        "data_type",
        "crs",
        "nodata_value",
        "valid_pixels",
        "invalid_pixels",
        "minimum",
        "maximum",
        "mean",
        "std",
        "p1",
        "p5",
        "p50",
        "p95",
        "p99",
        "status",
    ]

    with open(
        CSV_PATH,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames,
            extrasaction="ignore"
        )

        writer.writeheader()
        writer.writerows(all_records)

    print("\nCSV REPORT SAVED:")
    print(CSV_PATH)


# --------------------------------------------------
# 7. MAIN
# --------------------------------------------------

def main():

    print("\n" + "=" * 65)
    print("PHASE 2.1 - IMAGE INTENSITY INSPECTION")
    print("=" * 65)

    image_files = find_tiff_files()

    print("\nTotal TIFF images found:", len(image_files))

    if not image_files:

        print("ERROR: No TIFF images found.")
        return

    all_records = []

    for index, image_path in enumerate(image_files, start=1):

        print(
            f"\nPROCESSING IMAGE {index}/{len(image_files)}"
        )

        records = inspect_image(image_path)

        all_records.extend(records)

    save_report(all_records)

    inspected = sum(
        record.get("status") == "INSPECTED"
        for record in all_records
    )

    failed = sum(
        str(record.get("status", "")).startswith("ERROR")
        for record in all_records
    )

    print("\n" + "=" * 65)
    print("INTENSITY INSPECTION COMPLETED")
    print("=" * 65)

    print("TIFF images found:", len(image_files))
    print("Bands successfully inspected:", inspected)
    print("Failed records:", failed)
    print("Report:", CSV_PATH)


if __name__ == "__main__":
    main()
