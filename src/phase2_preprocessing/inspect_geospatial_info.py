
from pathlib import Path
import rasterio

from src.common.config import DATA_DIR, IMAGE_EXTENSIONS


def inspect_geospatial_info():

    print("\n" + "=" * 70)
    print("          TIFF GEOSPATIAL INFORMATION INSPECTION")
    print("=" * 70)

    image_files = sorted(
        path for path in DATA_DIR.rglob("*")
        if path.is_file()
        and path.suffix.lower() in {".tif", ".tiff"}
    )

    if not image_files:
        print("\nNo TIFF images found.")
        return

    print(f"\nTotal TIFF images found: {len(image_files)}")

    for index, image_path in enumerate(image_files, start=1):

        print("\n" + "-" * 70)
        print(f"IMAGE {index}: {image_path.name}")
        print("-" * 70)

        try:
            with rasterio.open(image_path) as dataset:

                print(f"Dimensions       : {dataset.height} x {dataset.width}")
                print(f"Band count       : {dataset.count}")
                print(f"Data type        : {dataset.dtypes}")
                print(f"CRS              : {dataset.crs}")
                print(f"Transform        : {dataset.transform}")
                print(f"Bounds           : {dataset.bounds}")
                print(f"Resolution       : {dataset.res}")
                print(f"No-data value    : {dataset.nodata}")

                if dataset.crs is None:
                    print("Georeferencing   : CRS not available")
                else:
                    print("Georeferencing   : CRS available")

                if dataset.transform.is_identity:
                    print("Spatial transform: Identity transform")
                else:
                    print("Spatial transform: Non-identity transform")

        except Exception as error:

            print(f"Could not inspect this TIFF: {error}")

    print("\n" + "=" * 70)
    print("          GEOSPATIAL INSPECTION COMPLETED")
    print("=" * 70)


if __name__ == "__main__":
    inspect_geospatial_info()
