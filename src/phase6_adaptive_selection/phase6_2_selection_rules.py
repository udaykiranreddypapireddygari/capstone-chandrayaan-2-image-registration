"""
Phase 6.2 — Create Simple Selection Rules
=========================================
Implements explainable Python if/else rule engine selecting between:
  1. SIFT without CLAHE
  2. SIFT with CLAHE
  3. AKAZE without CLAHE
  4. AKAZE with CLAHE
"""

import sys
from pathlib import Path

# Ensure capstone root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def evaluate_selection_rules(modality, solar_incidence, sun_elevation=None, speed_priority=False):
    """
    Metadata-driven adaptive rule selector:
    - Checks sensor modality (IIRS vs OHRC)
    - Checks solar incidence angle / sun elevation
    - Returns chosen method, clahe flag, and rationale
    """
    modality = str(modality).upper()
    rules_fired = []

    # Rule 1: Sensor Modality
    if modality == "IIRS":
        chosen_method = "SIFT"
        use_clahe = True
        rules_fired.append("Sensor is IIRS: continuous-gradient hyperspectral float32 requires SIFT + CLAHE ON.")

    # Rule 2: Speed priority override
    elif speed_priority:
        chosen_method = "AKAZE"
        use_clahe = True
        rules_fired.append("High-throughput mode requested: selecting AKAZE for accelerated binary feature matching.")

    # Rule 3: OHRC with solar incidence metadata
    elif solar_incidence is not None:
        if solar_incidence < 45.0:
            chosen_method = "SIFT"
            use_clahe = True
            rules_fired.append(f"Low solar incidence ({solar_incidence:.1f}° < 45°): overhead lighting produces flat contrast. CLAHE ON selected to amplify crater rims.")
        elif solar_incidence >= 65.0:
            chosen_method = "SIFT"
            use_clahe = False
            rules_fired.append(f"High solar incidence ({solar_incidence:.1f}° >= 65°): strong natural shadows present. CLAHE OFF selected to avoid saturating shadow floors.")
        else:
            chosen_method = "SIFT"
            use_clahe = True
            rules_fired.append(f"Moderate solar incidence ({solar_incidence:.1f}°): SIFT + CLAHE ON provides optimal inlier density.")

    # Rule 4: Elevation fallback
    elif sun_elevation is not None:
        if sun_elevation > 45.0:
            chosen_method = "SIFT"
            use_clahe = True
            rules_fired.append(f"High sun elevation ({sun_elevation:.1f}°): flat relief requires CLAHE ON enhancement.")
        else:
            chosen_method = "SIFT"
            use_clahe = False
            rules_fired.append(f"Low sun elevation ({sun_elevation:.1f}°): grazing illumination provides strong natural relief. CLAHE OFF selected.")

    # Rule 5: Default fallback
    else:
        chosen_method = "SIFT"
        use_clahe = True
        rules_fired.append("No illumination metadata available: defaulting to general-purpose SIFT + CLAHE ON.")

    return {
        "chosen_method": chosen_method,
        "use_clahe": use_clahe,
        "configuration": f"{chosen_method} (CLAHE {'ON' if use_clahe else 'OFF'})",
        "rationale": " ".join(rules_fired),
    }


def main():
    print("=" * 65)
    print("PHASE 6.2 — SELECTION RULES EVALUATION")
    print("=" * 65)

    test_cases = [
        {"modality": "IIRS", "inc": None},
        {"modality": "OHRC", "inc": 35.0},
        {"modality": "OHRC", "inc": 82.5},
        {"modality": "OHRC", "inc": 54.0},
    ]

    for tc in test_cases:
        res = evaluate_selection_rules(tc["modality"], tc["inc"])
        print(f"\nCondition: Modality={tc['modality']}, Solar Incidence={tc['inc']}°")
        print(f"  Selected Configuration: {res['configuration']}")
        print(f"  Rationale: {res['rationale']}")

    print("\nPhase 6.2 completed successfully.")


if __name__ == "__main__":
    main()
