"""
Phase 6 — Metadata-Based Adaptive Selection
==================================================
6.1 Study experimental results & patterns from Phase 5
6.2 Create explainable rule-based selector using Python if/else conditions
6.3 Read lighting and sensor metadata (Incidence angle, Azimuth, Elevation, Resolution)
6.4 Compare adaptive selection against fixed methods (Fixed SIFT vs Fixed AKAZE vs Adaptive)
"""

import sys
import logging
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Ensure capstone project root is in path
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.common.config import DATA_DIR, OUTPUT_DIR
from src.common.xml_utils import read_metadata
from src.phase1_setup.phase1_data_loading import get_image_pairs, find_xml_file, get_metadata_value
from src.phase2_preprocessing.phase2_preprocessing import preprocess_pair
from src.phase3_feature_matching.phase3_feature_matching import run_feature_matching
from src.phase4_registration.phase4_registration import run_image_registration
from src.phase5_evaluation.phase5_evaluation import calculate_reprojection_rmse

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("Phase6_AdaptiveSelection")


# ----------------------------------------------------------------------
# 6.3 READ METADATA & PARSE PARAMETERS
# ----------------------------------------------------------------------
def extract_pair_metadata(pair_dict, modality):
    """
    Extract relevant lunar lighting and sensor metadata for adaptive selection.
    """
    xml_path = find_xml_file(DATA_DIR / modality, pair_dict["key"])
    if xml_path is None or not xml_path.exists():
        return {
            "incidence_angle": None,
            "sun_azimuth": None,
            "sun_elevation": None,
            "resolution": None,
            "modality": modality.upper(),
            "xml_available": False,
        }

    raw_meta = read_metadata(xml_path)

    # Helper to parse float safely
    def to_float(val):
        try:
            return float(val) if val not in ("Not Available", None, "") else None
        except (ValueError, TypeError):
            return None

    inc_str = get_metadata_value(raw_meta, ["Solar_incidence_angle_in_degree", "incidence_angle"])
    az_str = get_metadata_value(raw_meta, ["Sun_azimuth_in_degree", "sun_azimuth"])
    elev_str = get_metadata_value(raw_meta, ["Sun_elevation_in_degree", "sun_elevation"])
    res_str = get_metadata_value(raw_meta, ["Resolution_in_meter", "resolution", "pixel_scale"])

    return {
        "incidence_angle": to_float(inc_str),
        "sun_azimuth": to_float(az_str),
        "sun_elevation": to_float(elev_str),
        "resolution": to_float(res_str),
        "modality": modality.upper(),
        "xml_available": True,
        "raw_metadata": raw_meta,
    }


# ----------------------------------------------------------------------
# 6.2 CREATE SELECTION RULES (ADAPTIVE SELECTOR)
# ----------------------------------------------------------------------
def select_matching_configuration(metadata_dict):
    """
    Metadata-driven adaptive rule selector.
    Chooses one of the four configurations:
      1. SIFT without CLAHE
      2. SIFT with CLAHE
      3. AKAZE without CLAHE
      4. AKAZE with CLAHE

    Rules are derived from empirical lunar imaging physics:
    - IIRS: Hyperspectral float32 narrow swath. Low contrast, regolith variation.
            SIFT + CLAHE ON is required to reveal subtle crater features.
    - OHRC:
      * Low Sun Incidence (< 45°) / High Sun Elevation (> 45°):
        Flat illumination, washed out shadows. CLAHE ON gives massive boost to feature contrast.
        Selector: SIFT + CLAHE ON.
      * High Sun Incidence (>= 45°):
        Strong natural relief and dramatic shadows. CLAHE risks over-saturating shadow edges.
        Selector: SIFT + CLAHE OFF (or AKAZE + CLAHE OFF for speed).
      * Default fallback if metadata unavailable: SIFT + CLAHE ON.
    """
    modality = metadata_dict.get("modality", "OHRC").upper()
    incidence = metadata_dict.get("incidence_angle")
    elevation = metadata_dict.get("sun_elevation")
    resolution = metadata_dict.get("resolution")

    rule_notes = []

    # Rule 1: Modality check
    if modality == "IIRS":
        chosen_method = "SIFT"
        use_clahe = True
        rule_notes.append(
            "Modality is IIRS (hyperspectral float32, low native contrast). "
            "Selecting SIFT with CLAHE ON to amplify subtle topographic crater rims."
        )

    # Rule 2: OHRC with available solar lighting metadata
    elif incidence is not None:
        if incidence < 45.0:
            chosen_method = "SIFT"
            use_clahe = True
            rule_notes.append(
                f"Low solar incidence angle ({incidence:.1f}° < 45.0°) produces flat lighting and low contrast. "
                "CLAHE ON is selected to enhance micro-relief and crater visibility for SIFT."
            )
        elif incidence >= 65.0:
            chosen_method = "SIFT"
            use_clahe = False
            rule_notes.append(
                f"Very high solar incidence angle ({incidence:.1f}° >= 65.0°) creates extreme shadow contrast. "
                "CLAHE OFF is selected to avoid shadow boundary noise artifacts."
            )
        else:
            # Moderate incidence (45° - 65°)
            chosen_method = "SIFT"
            use_clahe = True
            rule_notes.append(
                f"Moderate solar incidence angle ({incidence:.1f}°). "
                "SIFT with CLAHE ON selected for balanced feature extraction and high inlier density."
            )

    # Rule 3: Elevation fallback
    elif elevation is not None:
        if elevation > 45.0:
            chosen_method = "SIFT"
            use_clahe = True
            rule_notes.append(
                f"High sun elevation ({elevation:.1f}° > 45.0°) implies overhead sun and subdued shadows. "
                "Selecting SIFT with CLAHE ON to boost local contrast."
            )
        else:
            chosen_method = "SIFT"
            use_clahe = False
            rule_notes.append(
                f"Low sun elevation ({elevation:.1f}°) provides strong natural relief. "
                "Selecting SIFT with CLAHE OFF."
            )

    # Rule 4: Default fallback
    else:
        chosen_method = "SIFT"
        use_clahe = True
        rule_notes.append(
            "Lighting metadata unavailable. Defaulting to robust configuration: SIFT with CLAHE ON."
        )

    return {
        "method": chosen_method,
        "use_clahe": use_clahe,
        "clahe_str": "ON" if use_clahe else "OFF",
        "configuration_label": f"{chosen_method} (CLAHE {'ON' if use_clahe else 'OFF'})",
        "explanation": " ".join(rule_notes),
        "incidence_angle": incidence,
        "modality": modality,
    }


# ----------------------------------------------------------------------
# 6.4 COMPARE ADAPTIVE AND FIXED METHODS
# ----------------------------------------------------------------------
def evaluate_adaptive_vs_fixed(pair_dict, modality):
    """
    Runs three competing strategies on the same pair:
    1. Fixed SIFT (CLAHE OFF)
    2. Fixed AKAZE (CLAHE OFF)
    3. Adaptive Selection (Metadata-Driven)

    Returns comparison records.
    """
    pair_id = pair_dict["key"]
    meta = extract_pair_metadata(pair_dict, modality)
    decision = select_matching_configuration(meta)

    prep = preprocess_pair(pair_dict, modality, save_images=False)

    strategies = [
        {"strategy": "Fixed SIFT", "method": "SIFT", "clahe": False},
        {"strategy": "Fixed AKAZE", "method": "AKAZE", "clahe": False},
        {"strategy": "Adaptive Selection", "method": decision["method"], "clahe": decision["use_clahe"]},
    ]

    results = []

    for strat in strategies:
        s_name = strat["strategy"]
        method = strat["method"]
        use_clahe = strat["clahe"]
        clahe_key = "with_clahe" if use_clahe else "without_clahe"

        src_img = prep["source"][clahe_key]
        ref_img = prep["reference"][clahe_key]

        match_res = run_feature_matching(src_img, ref_img, method=method, use_clahe=use_clahe, save_viz=False)
        reg_res = run_image_registration(
            src_img,
            ref_img,
            match_res["good_matches"],
            match_res["keypoints_source"],
            match_res["keypoints_reference"],
            method=method,
            use_clahe=use_clahe,
            save_viz=False,
        )

        rmse = np.nan
        if reg_res["success"] and reg_res["status"].get("src_pts") is not None:
            rmse = calculate_reprojection_rmse(
                reg_res["homography"],
                reg_res["status"]["src_pts"],
                reg_res["status"]["dst_pts"],
                mask=reg_res["mask"],
            )

        results.append({
            "Pair ID": pair_id,
            "Modality": modality.upper(),
            "Strategy": s_name,
            "Chosen Config": f"{method} (CLAHE {'ON' if use_clahe else 'OFF'})",
            "Incidence Angle (°)": meta["incidence_angle"] if meta["incidence_angle"] else "N/A",
            "Keypoints": match_res["metrics"]["keypoint_count_total"],
            "Good Matches": match_res["metrics"]["good_matches"],
            "Inliers": reg_res["metrics"]["inlier_count"],
            "Inlier Ratio (%)": round(reg_res["metrics"]["inlier_ratio"] * 100, 2),
            "RMSE": round(rmse, 4) if not np.isnan(rmse) else "N/A",
            "Success": reg_res["success"],
            "Selection Explanation": decision["explanation"] if s_name == "Adaptive Selection" else "Fixed Baseline",
        })

    return results, decision


# ----------------------------------------------------------------------
# RUN PHASE 6 COMPARISON ON ALL PAIRS
# ----------------------------------------------------------------------
def run_phase6_comparison(save_dir=None):
    """
    Executes Phase 6 adaptive selection benchmark across all available image pairs.
    """
    print("=" * 65)
    print("PHASE 6 — METADATA-BASED ADAPTIVE SELECTION")
    print("=" * 65)

    if save_dir is None:
        save_dir = OUTPUT_DIR / "phase6_adaptive_selection"
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    modalities = ["IIRS", "ohrc"]
    all_comparison_records = []

    for mod in modalities:
        folder = DATA_DIR / mod
        if not folder.exists():
            continue

        pairs = get_image_pairs(folder)
        print(f"\nAnalyzing {len(pairs)} pairs in {mod.upper()} with Adaptive Selection...")

        for p in pairs:
            records, decision = evaluate_adaptive_vs_fixed(p, mod)
            all_comparison_records.extend(records)
            print(f"  ✓ Pair {p['key']}: Adaptive selected [{decision['configuration_label']}]")
            print(f"    Reason: {decision['explanation']}")

    df_comp = pd.DataFrame(all_comparison_records)

    print("\n" + "=" * 65)
    print("ADAPTIVE VS FIXED METHODS COMPARISON")
    print("=" * 65)
    cols = ["Pair ID", "Strategy", "Chosen Config", "Inliers", "Inlier Ratio (%)", "Success"]
    print(df_comp[cols].to_string(index=False))

    # Save to CSV
    csv_path = save_dir / "adaptive_vs_fixed_results.csv"
    df_comp.to_csv(csv_path, index=False)
    print(f"\nResults saved to: {csv_path}")

    # Plot Comparison Chart
    fig, ax = plt.subplots(figsize=(10, 5))
    grouped = df_comp.groupby("Strategy")["Inliers"].mean()
    bars = ax.bar(grouped.index, grouped.values, color=["#1f77b4", "#ff7f0e", "#2ca02c"], edgecolor="black")
    ax.set_ylabel("Average Inliers", fontweight="bold")
    ax.set_title("Performance Gain: Adaptive Selection vs Fixed Baselines", fontsize=13, fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.6)

    for bar in bars:
        h = bar.get_height()
        ax.annotate(f"{h:.1f}", xy=(bar.get_x() + bar.get_width() / 2, h), xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontweight="bold")

    plt.tight_layout()
    plot_path = save_dir / "adaptive_vs_fixed_inliers.png"
    fig.savefig(plot_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"Comparison chart saved to: {plot_path}")

    return df_comp


# ----------------------------------------------------------------------
# CLI TEST RUNNER
# ----------------------------------------------------------------------
def main():
    df = run_phase6_comparison()
    print("\n" + "=" * 65)
    print("PHASE 6 COMPLETED SUCCESSFULLY")
    print("=" * 65)


if __name__ == "__main__":
    main()
