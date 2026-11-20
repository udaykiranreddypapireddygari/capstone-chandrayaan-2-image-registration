"""
Phase 8.2 — Display Streamlit Results
=====================================
Renders:
  - Source image & Reference image
  - Keypoints & Feature Matches
  - MAGSAC Inlier vectors
  - Registered image
  - Interactive Alpha Blend Overlay (slider) & False Color
"""

import cv2
import streamlit as st


def render_registration_results_view(
    ref_img,
    reg_img,
    inlier_match_img,
    raw_match_img,
    src_img=None,
    false_color_img=None,
):
    """
    Renders visual alignment viewer inside Streamlit tabs.
    """
    tab_reg, tab_match = st.tabs(["🖼️ Alignment & Overlays", "🎯 Correspondences & Inliers"])

    with tab_reg:
        if reg_img is not None:
            st.markdown("#### Interactive Alignment Slider")
            alpha = st.slider("Alpha Blend Transparency", 0.0, 1.0, 0.5, 0.05)
            blend = cv2.addWeighted(ref_img, 1.0 - alpha, reg_img, alpha, 0)

            c1, c2 = st.columns(2)
            with c1:
                st.image(ref_img, caption=f"Reference (LRO) — {ref_img.shape}", use_container_width=True)
                st.image(blend, caption=f"Alpha Blend (Alpha={alpha:.2f})", use_container_width=True)
            with c2:
                st.image(reg_img, caption=f"Registered Source (Warped) — {reg_img.shape}", use_container_width=True)
                if false_color_img is not None:
                    st.image(false_color_img, caption="False Color (Green=Ref, Magenta=Registered Source)", use_container_width=True)
        else:
            st.warning("Registered image unavailable due to insufficient inlier correspondences.")

    with tab_match:
        if inlier_match_img is not None:
            st.markdown("#### MAGSAC Geometrically Verified Inliers")
            st.image(cv2.cvtColor(inlier_match_img, cv2.COLOR_BGR2RGB), caption="Verified Inlier Matches (Green)", use_container_width=True)

        if raw_match_img is not None:
            st.markdown("#### Initial Matches (Before Filtering)")
            st.image(cv2.cvtColor(raw_match_img, cv2.COLOR_BGR2RGB), caption="Initial Correspondences", use_container_width=True)
