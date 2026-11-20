"""
Phase 8.1 — Streamlit Interface Components
==========================================
Builds UI input and configuration controls:
  - Project Title & Banner
  - Source & Reference image selector (Lunar Dataset vs Upload)
  - Method Selector (SIFT, AKAZE, Adaptive)
  - CLAHE Option (Auto, ON, OFF)
  - Advanced Tuning (max features, ratio threshold, inlier threshold)
"""

import streamlit as st


def render_project_header():
    """
    Renders header and mission title.
    """
    st.markdown(
        """
        <div style="background: linear-gradient(90deg, #0F172A, #1E3A8A); padding: 18px 24px; border-radius: 10px; margin-bottom: 20px;">
            <h1 style="color: #F8FAFC; margin: 0; font-size: 1.9rem;">🌕 Chandrayaan-2 to LRO Image Registration Platform</h1>
            <p style="color: #94A3B8; margin: 5px 0 0 0; font-size: 0.95rem;">Automated Precision Lunar Surface Alignment using SIFT, AKAZE, MAGSAC & Metadata-Driven Adaptation</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_sidebar_controls(pair_options):
    """
    Renders sidebar configuration controls.
    """
    st.sidebar.header("🕹️ Registration Controls")

    input_mode = st.sidebar.radio("Input Source", ["Select from Lunar Dataset", "Custom Image Upload"])

    selected_label = None
    uploaded_files = None

    if input_mode == "Select from Lunar Dataset":
        selected_label = st.sidebar.selectbox("Choose Image Pair", pair_options)
    else:
        src_up = st.sidebar.file_uploader("Source Image", type=["tif", "tiff", "png", "jpg"])
        ref_up = st.sidebar.file_uploader("Reference Image", type=["tif", "tiff", "png", "jpg"])
        uploaded_files = (src_up, ref_up)

    st.sidebar.subheader("⚙️ Matcher Selection")
    method = st.sidebar.selectbox("Feature Matcher", ["Adaptive Selection (Metadata-Driven)", "SIFT", "AKAZE"])
    clahe = st.sidebar.selectbox("CLAHE Contrast Enhancement", ["Auto (Adaptive)", "ON", "OFF"])

    with st.sidebar.expander("🛠️ Advanced Settings", expanded=False):
        max_kp = st.slider("Max Keypoints", 1000, 10000, 5000, 500)
        ratio = st.slider("Lowe's Ratio", 0.5, 0.9, 0.75, 0.05)
        thresh = st.slider("MAGSAC Inlier Threshold (px)", 1.0, 10.0, 5.0, 0.5)

    return {
        "input_mode": input_mode,
        "selected_pair_label": selected_label,
        "uploaded_files": uploaded_files,
        "method": method,
        "clahe": clahe,
        "max_keypoints": max_kp,
        "ratio_threshold": ratio,
        "reproj_threshold": thresh,
    }
