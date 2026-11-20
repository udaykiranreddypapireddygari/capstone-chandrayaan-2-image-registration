"""
Phase 8.3 — Display All 7 Core Metrics in Streamlit
===================================================
Renders metric dashboard cards:
  1. Keypoint Count
  2. Total Matches
  3. Good Matches
  4. Inlier Count
  5. Inlier Ratio (%)
  6. Reprojection RMSE (px)
  7. Total Execution Time (s)
"""

import numpy as np
import streamlit as st


def render_7_core_metrics_dashboard(
    keypoint_count_total,
    total_matches,
    good_matches,
    inlier_count,
    inlier_ratio,
    rmse_value,
    total_time_seconds,
):
    """
    Renders 7 clean stat metric columns.
    """
    st.subheader("📊 7 Core Performance Metrics")
    c1, c2, c3, c4, c5, c6, c7 = st.columns(7)

    with c1:
        st.metric("1. Keypoints", f"{keypoint_count_total:,}", help="Total detected keypoints (Source + Ref)")
    with c2:
        st.metric("2. Initial Matches", f"{total_matches:,}", help="Initial correspondences prior to filtering")
    with c3:
        st.metric("3. Good Matches", f"{good_matches:,}", help="Filtered correspondences passing Lowe's ratio test")
    with c4:
        st.metric("4. Inlier Count", f"{inlier_count:,}", help="Geometrically verified MAGSAC inliers")
    with c5:
        st.metric("5. Inlier Ratio", f"{inlier_ratio*100:.1f}%", help="Inliers / Good Matches")
    with c6:
        st.metric("6. RMSE", f"{rmse_value:.2f} px" if not np.isnan(rmse_value) else "N/A", help="Inlier transfer root mean square positional error")
    with c7:
        st.metric("7. Total Time", f"{total_time_seconds:.2f} s", help="End-to-end matching and registration duration")
