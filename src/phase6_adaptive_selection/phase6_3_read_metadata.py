"""
Phase 6.3 — Read Metadata for Adaptive Selector
===============================================
- Extracts lighting and camera geometry from XML:
    * Sun incidence angle
    * Sun azimuth angle
    * Sun elevation angle
    * Resolution / pixel scale
- Handles missing reference metadata safely.
"""

import sys
from pathlib import Path

# Ensure capstone root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.common.config import DATA_DIR
from src.common.xml_utils import read_metadata
from src.phase1_setup.phase1_data_loading import get_image_pairs, find_xml_file, get_metadata_value


def read_lighting_metadata(pair_dict, modality):
    """
    Parses illumination parameters from corresponding XML metadata file.
    """
    mod_folder = DATA_DIR / modality
    xml_file = find_xml_file(mod_folder, pair_dict["key"])

    if xml_file is None or not xml_file.exists():
        return {
            "pair_key": pair_dict["key"],
            "modality": modality.upper(),
            "xml_found": False,
            "incidence_angle": None,
            "sun_azimuth": None,
            "sun_elevation": None,
            "resolution": None,
        }

    raw = read_metadata(xml_file)

    def to_float(val):
        try:
            return float(val) if val not in ("Not Available", None, "") else None
        except (ValueError, TypeError):
            return None

    inc = to_float(get_metadata_value(raw, ["Solar_incidence_angle_in_degree", "incidence_angle"]))
    az = to_float(get_metadata_value(raw, ["Sun_azimuth_in_degree", "sun_azimuth"]))
    elev = to_float(get_metadata_value(raw, ["Sun_elevation_in_degree", "sun_elevation"]))
    res = to_float(get_metadata_value(raw, ["Resolution_in_meter", "resolution"]))

    return {
        "pair_key": pair_dict["key"],
        "modality": modality.upper(),
        "xml_found": True,
        "xml_filename": xml_file.name,
        "incidence_angle": inc,
        "sun_azimuth": az,
        "sun_elevation": elev,
        "resolution": res,
    }


def main():
    print("=" * 65)
    print("PHASE 6.3 — READ METADATA FOR ADAPTIVE SELECTION")
    print("=" * 65)

    for mod in ["IIRS", "ohrc"]:
        folder = DATA_DIR / mod
        if not folder.exists():
            continue
        pairs = get_image_pairs(folder)
        for p in pairs[:2]:
            meta = read_lighting_metadata(p, mod)
            print(f"\nPair: {meta['pair_key']} ({meta['modality']})")
            print(f"  XML File:        {meta.get('xml_filename', 'Not Found')}")
            print(f"  Solar Incidence: {meta['incidence_angle']}°")
            print(f"  Sun Azimuth:     {meta['sun_azimuth']}°")
            print(f"  Sun Elevation:   {meta['sun_elevation']}°")
            print(f"  Resolution:      {meta['resolution']} m")

    print("\nPhase 6.3 completed successfully.")


if __name__ == "__main__":
    main()
