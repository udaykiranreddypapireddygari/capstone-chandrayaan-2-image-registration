
import sys
import time
from pathlib import Path

import numpy as np
import cv2
import pandas as pd
import streamlit as st
from PIL import Image

# Ensure capstone project root is in path
PROJECT_ROOT = Path(__file__).resolve().parents[2]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


# ----------------------------------------------------------------------
# IMPORTS
# ----------------------------------------------------------------------

from src.common.config import DATA_DIR, OUTPUT_DIR
from src.common.image_utils import load_image

from src.phase1_setup.phase1_data_loading import get_image_pairs

from src.phase2_preprocessing.phase2_preprocessing import (
    convert_image_format,
    prepare_corresponding_regions,
    create_clahe_versions,
)

from src.phase3_feature_matching.phase3_feature_matching import (
    extract_sift_features,
    extract_akaze_features,
    match_and_filter,
    calculate_matching_metrics,
    run_feature_matching,
)

from src.phase4_registration.phase4_registration import (
    estimate_homography_magsac,
    calculate_inlier_metrics,
    warp_source_to_reference,
    create_blended_overlay,
    run_image_registration,
)

from src.phase5_evaluation.phase5_evaluation import (
    calculate_reprojection_rmse,
)

from src.phase6_adaptive_selection.phase6_adaptive_selection import (
    extract_pair_metadata,
    select_matching_configuration,
)


# ----------------------------------------------------------------------
# 8.1 PAGE SETUP & STYLING
# ----------------------------------------------------------------------

st.set_page_config(
    page_title="Chandrayaan-2 Lunar Image Registration",
    page_icon="🌕",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .main-title {
        font-size: 2.1rem;
        font-weight: 700;
        color: #1E3A8A;
        margin-bottom: 0.2rem;
    }

    .sub-title {
        font-size: 1.05rem;
        color: #4B5563;
        margin-bottom: 1.2rem;
    }

    .metric-card {
        background-color: #F3F4F6;
        border-radius: 8px;
        padding: 12px;
        border-left: 4px solid #3B82F6;
        margin-bottom: 10px;
    }

    .badge-info {
        background-color: #DBEAFE;
        color: #1E40AF;
        padding: 4px 8px;
        border-radius: 4px;
        font-size: 0.85rem;
        font-weight: 600;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ----------------------------------------------------------------------
# DATASET LOADING
# ----------------------------------------------------------------------

def load_dataset_pairs():

    pairs_by_modality = {}

    for mod in ["ohrc", "IIRS"]:

        folder = DATA_DIR / mod

        if folder.exists():
            pairs_by_modality[mod.upper()] = get_image_pairs(folder)

    return pairs_by_modality


# ----------------------------------------------------------------------
# MAIN APPLICATION
# ----------------------------------------------------------------------

def main():

    st.markdown(
        '<div class="main-title">'
        '🌕 Chandrayaan-2 to LRO Image Registration Platform'
        '</div>',
        unsafe_allow_html=True,
    )

    st.markdown(
        '<div class="sub-title">'
        'Automated High-Precision Lunar Terrain Registration '
        'with SIFT, AKAZE, MAGSAC & Metadata-Driven Adaptation'
        '</div>',
        unsafe_allow_html=True,
    )

    # ------------------------------------------------------------------
    # SIDEBAR: DATA & SETTINGS
    # ------------------------------------------------------------------

    st.sidebar.header("🕹️ Registration Controls")

    dataset_dict = load_dataset_pairs()

    all_options = []
    pair_lookup = {}

    for mod, pairs in dataset_dict.items():

        for p in pairs:

            label = f"[{mod}] {p['key']}"

            all_options.append(label)

            pair_lookup[label] = (p, mod)

    input_mode = st.sidebar.radio(
        "Data Input Mode",
        [
            "Select from Lunar Dataset",
            "Custom Image Upload",
        ],
    )

    source_img_raw = None
    ref_img_raw = None

    selected_meta = {}
    pair_name = "custom"

    # ------------------------------------------------------------------
    # DATASET INPUT
    # ------------------------------------------------------------------

    if input_mode == "Select from Lunar Dataset":

        if not all_options:

            st.sidebar.error(
                "No dataset image pairs found in data directory."
            )

            return

        selected_label = st.sidebar.selectbox(
            "Choose Image Pair",
            all_options,
        )

        selected_pair, selected_mod = pair_lookup[selected_label]

        pair_name = selected_pair["key"]

        selected_meta = extract_pair_metadata(
            selected_pair,
            selected_mod,
        )

        try:

            source_img_raw = load_image(
                selected_pair["source"]
            )

            ref_img_raw = load_image(
                selected_pair["reference"]
            )

        except Exception as e:

            st.error(f"Failed to load image pair: {e}")

            return

    # ------------------------------------------------------------------
    # CUSTOM IMAGE UPLOAD
    # ------------------------------------------------------------------

    else:

        uploaded_source = st.sidebar.file_uploader(
            "Upload Source Image (TIFF / PNG / JPG)",
            type=["tif", "tiff", "png", "jpg"],
        )

        uploaded_ref = st.sidebar.file_uploader(
            "Upload Reference Image (TIFF / PNG / JPG)",
            type=["tif", "tiff", "png", "jpg"],
        )

        if uploaded_source and uploaded_ref:

            try:

                src_bytes = uploaded_source.read()
                ref_bytes = uploaded_ref.read()

                source_img_raw = cv2.imdecode(
                    np.frombuffer(src_bytes, np.uint8),
                    cv2.IMREAD_UNCHANGED,
                )

                ref_img_raw = cv2.imdecode(
                    np.frombuffer(ref_bytes, np.uint8),
                    cv2.IMREAD_UNCHANGED,
                )

                pair_name = "uploaded_pair"

                if source_img_raw is None or ref_img_raw is None:
                    st.error("Unable to decode one or both uploaded images.")
                    return

            except Exception as e:

                st.error(f"Error reading uploaded files: {e}")

                return

    # ------------------------------------------------------------------
    # ALGORITHM SELECTION
    # ------------------------------------------------------------------

    st.sidebar.subheader("⚙️ Algorithm Selection")

    method_choice = st.sidebar.selectbox(
        "Feature Matcher",
        [
            "Adaptive Selection (Metadata-Driven)",
            "SIFT",
            "AKAZE",
        ],
        help=(
            "Choose feature detection & description algorithm "
            "or let adaptive rules decide based on solar lighting."
        ),
    )

    clahe_choice = st.sidebar.selectbox(
        "CLAHE Contrast Enhancement",
        [
            "Auto (Adaptive)",
            "ON",
            "OFF",
        ],
        help=(
            "Contrast Limited Adaptive Histogram Equalization "
            "improves local contrast on shadow boundaries."
        ),
    )

    # ------------------------------------------------------------------
    # ADVANCED PARAMETERS
    # ------------------------------------------------------------------

    with st.sidebar.expander(
        "🛠️ Advanced Parameters",
        expanded=False,
    ):

        max_features = st.slider(
            "Max Keypoints",
            min_value=1000,
            max_value=10000,
            value=5000,
            step=500,
        )

        ratio_threshold = st.slider(
            "Lowe's Ratio Threshold",
            min_value=0.5,
            max_value=0.9,
            value=0.75,
            step=0.05,
        )

        reproj_thresh = st.slider(
            "MAGSAC Inlier Threshold (px)",
            min_value=1.0,
            max_value=10.0,
            value=5.0,
            step=0.5,
        )

        resize_limit = st.select_slider(
            "Max Image Dimension for Matching",
            options=[
                None,
                2048,
                3072,
                4096,
                6000,
            ],
            value=3072,
            help=(
                "Resizing large lunar references accelerates matching "
                "while retaining full scale for warp."
            ),
        )

    # ------------------------------------------------------------------
    # ADAPTIVE SELECTION
    # ------------------------------------------------------------------

    adaptive_decision = select_matching_configuration(
        selected_meta
    )

    if method_choice == "Adaptive Selection (Metadata-Driven)":

        final_method = adaptive_decision["method"]

    else:

        final_method = method_choice

    if clahe_choice == "Auto (Adaptive)":

        final_use_clahe = adaptive_decision["use_clahe"]

        decision_explanation = (
            f"{final_method} with Auto CLAHE "
            f"({'ON' if final_use_clahe else 'OFF'} based on metadata)."
        )

    else:

        final_use_clahe = clahe_choice == "ON"

        decision_explanation = (
            f"Manual configuration: {final_method} "
            f"(CLAHE {clahe_choice})."
        )

    # ------------------------------------------------------------------
    # METADATA BANNER
    # ------------------------------------------------------------------

    col_m1, col_m2, col_m3, col_m4, col_m5 = st.columns(5)

    with col_m1:

        st.metric(
            "Modality",
            selected_meta.get("modality", "Custom"),
        )

    with col_m2:

        inc = selected_meta.get("incidence_angle")

        st.metric(
            "Solar Incidence",
            f"{inc:.1f}°" if inc is not None else "N/A",
        )

    with col_m3:

        elev = selected_meta.get("sun_elevation")

        st.metric(
            "Sun Elevation",
            f"{elev:.1f}°" if elev is not None else "N/A",
        )

    with col_m4:

        az = selected_meta.get("sun_azimuth")

        st.metric(
            "Sun Azimuth",
            f"{az:.1f}°" if az is not None else "N/A",
        )

    with col_m5:

        res_m = selected_meta.get("resolution")

        st.metric(
            "Pixel Scale",
            f"{res_m:.1f} m" if res_m is not None else "5.0 m (ref)",
        )

    st.info(
        f"💡 **Adaptive Selection:** "
        f"**{final_method} "
        f"(CLAHE {'ON' if final_use_clahe else 'OFF'})** "
        f"— *{decision_explanation}*"
    )

    # ------------------------------------------------------------------
    # CHECK INPUT IMAGES
    # ------------------------------------------------------------------

    if source_img_raw is None or ref_img_raw is None:

        st.warning(
            "Please select or upload images to proceed with registration."
        )

        return

    # ------------------------------------------------------------------
    # RUN BUTTON
    # ------------------------------------------------------------------

    run_button = st.sidebar.button(
        "🚀 Run Registration Pipeline",
        type="primary",
        use_container_width=True,
    )

    # ------------------------------------------------------------------
    # PIPELINE EXECUTION
    # ------------------------------------------------------------------

    if (
        run_button
        or "reg_state" not in st.session_state
        or st.session_state.get("last_pair") != pair_name
    ):

        try:

            with st.spinner(
                "Processing Image Pipeline "
                "(Preprocessing → Feature Extraction → Matching → MAGSAC Registration)..."
            ):

                start_total_time = time.perf_counter()

                # ------------------------------------------------------
                # PHASE 2: PREPROCESSING
                # ------------------------------------------------------

                src_conv = convert_image_format(
                    source_img_raw
                )

                ref_conv = convert_image_format(
                    ref_img_raw
                )

                src_u8 = src_conv["uint8_image"]
                ref_u8 = ref_conv["uint8_image"]

                src_prep, ref_prep, region_info = (
                    prepare_corresponding_regions(
                        src_u8,
                        ref_u8,
                        max_dimension=resize_limit,
                    )
                )

                src_versions = create_clahe_versions(
                    src_prep
                )

                ref_versions = create_clahe_versions(
                    ref_prep
                )

                src_active = (
                    src_versions["with_clahe"]
                    if final_use_clahe
                    else src_versions["without_clahe"]
                )

                ref_active = (
                    ref_versions["with_clahe"]
                    if final_use_clahe
                    else ref_versions["without_clahe"]
                )

                # ------------------------------------------------------
                # PHASE 3: FEATURE MATCHING
                # ------------------------------------------------------

                match_res = run_feature_matching(
                    src_active,
                    ref_active,
                    method=final_method,
                    use_clahe=final_use_clahe,
                    ratio_threshold=ratio_threshold,
                    max_features=max_features,
                    pair_id=pair_name,
                    save_viz=False,
                )

                # ------------------------------------------------------
                # PHASE 4: IMAGE REGISTRATION
                # ------------------------------------------------------

                reg_res = run_image_registration(
                    src_active,
                    ref_active,
                    match_res["good_matches"],
                    match_res["keypoints_source"],
                    match_res["keypoints_reference"],
                    method=final_method,
                    use_clahe=final_use_clahe,
                    reproj_threshold=reproj_thresh,
                    pair_id=pair_name,
                    save_viz=False,
                )

                total_elapsed = (
                    time.perf_counter() - start_total_time
                )

                # ------------------------------------------------------
                # PHASE 5: REPROJECTION RMSE
                # ------------------------------------------------------

                rmse = np.nan

                if (
                    reg_res["success"]
                    and reg_res["status"].get("src_pts") is not None
                ):

                    rmse = calculate_reprojection_rmse(
                        reg_res["homography"],
                        reg_res["status"]["src_pts"],
                        reg_res["status"]["dst_pts"],
                        mask=reg_res["mask"],
                    )

                # ------------------------------------------------------
                # STORE RESULTS
                # ------------------------------------------------------

                st.session_state["reg_state"] = {

                    "pair_name": pair_name,

                    "src_prep": src_prep,
                    "ref_prep": ref_prep,

                    "src_versions": src_versions,
                    "ref_versions": ref_versions,

                    "match_res": match_res,
                    "reg_res": reg_res,

                    "rmse": rmse,
                    "total_time": total_elapsed,

                    "final_method": final_method,
                    "final_use_clahe": final_use_clahe,
                }

                st.session_state["last_pair"] = pair_name

        except Exception as e:

            st.error(
                f"Registration pipeline failed: {e}"
            )

            st.exception(e)

            return

    # ------------------------------------------------------------------
    # RETRIEVE SESSION RESULTS
    # ------------------------------------------------------------------

    state = st.session_state["reg_state"]

    match_res = state["match_res"]
    reg_res = state["reg_res"]

    rmse = state["rmse"]
    total_time = state["total_time"]

    # ------------------------------------------------------------------
    # 8.3 DISPLAY ALL 7 CORE METRICS
    # ------------------------------------------------------------------

    st.subheader("📊 7 Core Registration Metrics")

    (
        m_col1,
        m_col2,
        m_col3,
        m_col4,
        m_col5,
        m_col6,
        m_col7,
    ) = st.columns(7)

    with m_col1:

        st.metric(
            "1. Keypoints",
            f"{match_res['metrics']['keypoint_count_total']:,}",
            help="Total keypoints detected across source and reference",
        )

    with m_col2:

        st.metric(
            "2. Initial Matches",
            f"{match_res['metrics']['total_matches']:,}",
            help="Unfiltered KNN matches",
        )

    with m_col3:

        st.metric(
            "3. Good Matches",
            f"{match_res['metrics']['good_matches']:,}",
            help="Matches passing Lowe's ratio test",
        )

    with m_col4:

        st.metric(
            "4. Inlier Count",
            f"{reg_res['metrics']['inlier_count']:,}",
            help="Geometrically verified inliers via MAGSAC",
        )

    with m_col5:

        st.metric(
            "5. Inlier Ratio",
            f"{reg_res['metrics']['inlier_ratio'] * 100:.1f}%",
            help="Inliers divided by good matches",
        )

    with m_col6:

        st.metric(
            "6. RMSE",
            f"{rmse:.2f} px" if not np.isnan(rmse) else "N/A",
            help="Root mean square reprojection error on verified inliers",
        )

    with m_col7:

        st.metric(
            "7. Total Time",
            f"{total_time:.2f} s",
            help="End-to-end pipeline execution time",
        )

    if not reg_res["success"]:

        st.error(
            "⚠️ Registration Unsuccessful: "
            f"{reg_res['status'].get('reason', 'Could not establish reliable homography matrix.')} "
            "Try switching to SIFT + CLAHE ON or adjusting MAGSAC threshold."
        )

    # ------------------------------------------------------------------
    # 8.2 DISPLAY VISUAL RESULTS IN TABS
    # ------------------------------------------------------------------

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "🖼️ Registered Alignment & Overlays",
            "🎯 Feature Matching & Inliers",
            "🌓 Preprocessing & CLAHE",
            "📈 Benchmarks & Report",
        ]
    )

    # ------------------------------------------------------------------
    # TAB 1: REGISTRATION & BLENDS
    # ------------------------------------------------------------------

    with tab1:

        if (
            reg_res["success"]
            and reg_res["registered_image"] is not None
        ):

            st.markdown("#### Dynamic Alignment Viewer")

            slider_col, _ = st.columns([2, 1])

            with slider_col:

                alpha = st.slider(
                    "Alpha Blend Transparency (Reference ↔ Registered Source)",
                    0.0,
                    1.0,
                    0.5,
                    0.05,
                )

            ref_disp = state["ref_prep"]

            reg_disp = reg_res["registered_image"]

            blended_interactive = cv2.addWeighted(
                ref_disp,
                1.0 - alpha,
                reg_disp,
                alpha,
                0,
            )

            c1, c2 = st.columns(2)

            with c1:

                st.image(
                    ref_disp,
                    caption=f"Reference Image (LRO) — {ref_disp.shape}",
                    use_container_width=True,
                )

                st.image(
                    blended_interactive,
                    caption=f"Interactive Alpha Blend (Alpha={alpha:.2f})",
                    use_container_width=True,
                )

            with c2:

                st.image(
                    reg_disp,
                    caption=f"Warped Registered Source — {reg_disp.shape}",
                    use_container_width=True,
                )

                st.image(
                    reg_res["blends"]["false_color"],
                    caption=(
                        "False Color Alignment "
                        "(Green=Ref, Magenta=Registered Source)"
                    ),
                    use_container_width=True,
                )

        else:

            st.warning(
                "Registered image unavailable due to insufficient feature inliers."
            )

    # ------------------------------------------------------------------
    # TAB 2: MATCHING & INLIERS
    # ------------------------------------------------------------------

    with tab2:

        st.markdown("#### Feature Matches & Inlier Vectors")

        mask_flat = (
            reg_res["mask"]
            if reg_res["mask"] is not None
            else [0] * len(match_res["good_matches"])
        )

        inlier_img = cv2.drawMatches(
            state["src_prep"],
            match_res["keypoints_source"],
            state["ref_prep"],
            match_res["keypoints_reference"],
            match_res["good_matches"],
            None,
            matchColor=(0, 255, 0),
            matchesMask=mask_flat,
            flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS,
        )

        st.image(
            cv2.cvtColor(
                inlier_img,
                cv2.COLOR_BGR2RGB,
            ),
            caption=(
                f"MAGSAC Inliers: "
                f"{reg_res['metrics']['inlier_count']} "
                "Geometric Correspondences Highlighted in Green"
            ),
            use_container_width=True,
        )

        st.markdown(
            "#### Initial Matches vs Ratio Test Filtered Matches"
        )

        sample_raw = match_res["raw_matches"][:150]

        raw_img = cv2.drawMatches(
            state["src_prep"],
            match_res["keypoints_source"],
            state["ref_prep"],
            match_res["keypoints_reference"],
            sample_raw,
            None,
            matchColor=(255, 128, 0),
            flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS,
        )

        st.image(
            cv2.cvtColor(
                raw_img,
                cv2.COLOR_BGR2RGB,
            ),
            caption=(
                f"Initial Raw Matches "
                f"(Sample of {len(sample_raw)})"
            ),
            use_container_width=True,
        )

    # ------------------------------------------------------------------
    # TAB 3: PREPROCESSING & CLAHE
    # ------------------------------------------------------------------

    with tab3:

        st.markdown(
            "#### Phase 2 Preprocessing: CLAHE Enhancement Comparison"
        )

        col_p1, col_p2 = st.columns(2)

        with col_p1:

            st.image(
                state["src_versions"]["without_clahe"],
                caption="Source (Normalized uint8, CLAHE OFF)",
                use_container_width=True,
            )

            st.image(
                state["src_versions"]["with_clahe"],
                caption="Source (CLAHE ON, Clip Limit=2.5)",
                use_container_width=True,
            )

        with col_p2:

            st.image(
                state["ref_versions"]["without_clahe"],
                caption="Reference (Normalized uint8, CLAHE OFF)",
                use_container_width=True,
            )

            st.image(
                state["ref_versions"]["with_clahe"],
                caption="Reference (CLAHE ON, Clip Limit=2.5)",
                use_container_width=True,
            )

    # ------------------------------------------------------------------
    # TAB 4: BENCHMARKS & REPORT
    # ------------------------------------------------------------------

    with tab4:

        st.markdown("#### Benchmark Results Table")

        res_csv = (
            PROJECT_ROOT
            / "results"
            / "comparison_results.csv"
        )

        if res_csv.exists():

            df_comp = pd.read_csv(res_csv)

            st.dataframe(
                df_comp,
                use_container_width=True,
            )

        else:

            st.info(
                "Run the Phase 5 / Phase 7 evaluation from main.py "
                "to populate full benchmark tables."
            )

        graph_path = (
            PROJECT_ROOT
            / "results"
            / "graphs"
            / "final_4way_metric_comparison.png"
        )

        if graph_path.exists():

            st.image(
                str(graph_path),
                caption=(
                    "Benchmark: SIFT vs AKAZE with and without CLAHE"
                ),
                use_container_width=True,
            )


# ----------------------------------------------------------------------
# APPLICATION ENTRY POINT
# ----------------------------------------------------------------------

if __name__ == "__main__":
    main()
