# Chandrayaan-2 to LRO Lunar Image Registration Platform

An automated, high-precision image registration system aligning **Chandrayaan-2** lunar orbital imagery (**OHRC** and **IIRS**) with corresponding **Lunar Reconnaissance Orbiter (LRO)** reference images using **SIFT**, **AKAZE**, **USAC-MAGSAC**, and **Metadata-Driven Adaptive Selection**.

---

## 🗂️ Detailed Subphase Architecture

Every single subphase from your project plan has its own dedicated, standalone-runnable script under `src/`:

```
capstone 2/
├── app.py                                       # Streamlit interactive portal entry point
├── main.py                                      # Master CLI orchestrator with subphase dispatcher
├── requirements.txt                             # Python dependencies
├── README.md                                    # Documentation
│
├── src/
│   ├── common/                                  # (Preserved without modification)
│   │   ├── config.py
│   │   ├── image_utils.py
│   │   ├── preprocessing_utils.py
│   │   └── xml_utils.py
│   │
│   ├── phase1_setup/                            # Phase 1: Setup & Data Loading
│   │   └── phase1_data_loading.py               # (Preserved without modification)
│   │
│   ├── phase2_preprocessing/                    # Phase 2: Image Preprocessing
│   │   ├── phase2_1_convert_formats.py          # 2.1 Convert formats (8-bit vs float32 percentile scaling)
│   │   ├── phase2_2_prepare_regions.py          # 2.2 Prepare corresponding regions & tiling
│   │   ├── phase2_3_apply_clahe.py              # 2.3 Apply CLAHE (generate without & with CLAHE versions)
│   │   ├── phase2_4_display_results.py          # 2.4 Display Matplotlib side-by-side comparisons
│   │   └── phase2_preprocessing.py              # Unified Phase 2 pipeline
│   │
│   ├── phase3_feature_matching/                 # Phase 3: SIFT and AKAZE Feature Matching
│   │   ├── phase3_1_sift.py                     # 3.1 SIFT detector & descriptor extraction
│   │   ├── phase3_2_akaze.py                    # 3.2 AKAZE detector & binary descriptor extraction
│   │   ├── phase3_3_filter_matches.py           # 3.3 KNN matching (k=2) & Lowe's ratio test filtering
│   │   ├── phase3_4_calculate_metrics.py        # 3.4 Calculate Metrics 1, 2, 3 (Keypoints, Matches, Good)
│   │   ├── phase3_5_display_matches.py          # 3.5 Display matches before and after ratio test
│   │   └── phase3_feature_matching.py           # Unified Phase 3 pipeline
│   │
│   ├── phase4_registration/                     # Phase 4: MAGSAC and Image Registration
│   │   ├── phase4_1_apply_magsac.py             # 4.1 Apply USAC-MAGSAC outlier rejection
│   │   ├── phase4_2_calculate_metrics.py        # 4.2 Calculate Metrics 4 & 5 (Inlier Count & Ratio)
│   │   ├── phase4_3_estimate_transformation.py  # 4.3 Estimate & validate homography matrix
│   │   ├── phase4_4_generate_registered_image.py# 4.4 warpPerspective registration & alpha/false-color blend
│   │   ├── phase4_5_display_results.py          # 4.5 Display 6-panel registration composite view
│   │   └── phase4_registration.py               # Unified Phase 4 pipeline
│   │
│   ├── phase5_evaluation/                       # Phase 5: Comparative Evaluation
│   │   ├── phase5_1_run_experiments.py          # 5.1 Run 4 experiments (SIFT/AKAZE x CLAHE ON/OFF)
│   │   ├── phase5_2_calculate_7_metrics.py      # 5.2 Compile all 7 core metrics & reprojection RMSE
│   │   ├── phase5_3_store_results.py            # 5.3 Store results in Pandas DataFrame & CSV table
│   │   ├── phase5_4_compare_results.py          # 5.4 Matplotlib comparative bar charts
│   │   └── phase5_evaluation.py                 # Unified Phase 5 pipeline
│   │
│   ├── phase6_adaptive_selection/               # Phase 6: Metadata-Based Adaptive Selection
│   │   ├── phase6_1_study_results.py            # 6.1 Analyze empirical trends from Phase 5
│   │   ├── phase6_2_selection_rules.py          # 6.2 Python if/else rule engine with explanations
│   │   ├── phase6_3_read_metadata.py            # 6.3 Parse XML solar incidence, azimuth, elevation
│   │   ├── phase6_4_compare_adaptive_fixed.py   # 6.4 Benchmark Adaptive vs Fixed SIFT / Fixed AKAZE
│   │   └── phase6_adaptive_selection.py         # Unified Phase 6 pipeline
│   │
│   ├── phase7_results/                          # Phase 7: Results and Visualization
│   │   ├── phase7_1_save_experiment_results.py  # 7.1 Save sift, akaze, comparison, adaptive CSVs
│   │   ├── phase7_2_save_image_outputs.py       # 7.2 Save intermediate, registered, and blend images
│   │   ├── phase7_3_create_final_graphs.py      # 7.3 Generate final publication comparison graphs
│   │   └── phase7_results.py                    # Unified Phase 7 pipeline
│   │
│   └── phase8_streamlit/                        # Phase 8: Streamlit Web Portal & Tests
│       ├── phase8_1_create_interface.py         # 8.1 UI layout, sidebar controls, pair selection
│       ├── phase8_2_display_results.py          # 8.2 Registration alignment viewer & blend sliders
│       ├── phase8_3_display_metrics.py          # 8.3 Metric dashboard cards for all 7 metrics
│       ├── phase8_4_test_complete_system.py     # 8.4 Full automated system test suite
│       └── phase8_streamlit_app.py              # Complete interactive dashboard
```

---

## 💻 How to Run

### 1. Run Any Specific Subphase
You can execute any individual subphase independently directly through `main.py`:
```powershell
.\venv\Scripts\python.exe main.py --subphase 2.1    # Run 2.1 (Convert formats)
.\venv\Scripts\python.exe main.py --subphase 2.2    # Run 2.2 (Prepare regions)
.\venv\Scripts\python.exe main.py --subphase 2.3    # Run 2.3 (Apply CLAHE)
.\venv\Scripts\python.exe main.py --subphase 3.1    # Run 3.1 (SIFT detector)
.\venv\Scripts\python.exe main.py --subphase 3.2    # Run 3.2 (AKAZE detector)
.\venv\Scripts\python.exe main.py --subphase 3.3    # Run 3.3 (Filter matches)
.\venv\Scripts\python.exe main.py --subphase 4.1    # Run 4.1 (MAGSAC)
.\venv\Scripts\python.exe main.py --subphase 5.1    # Run 5.1 (Run 4 experiments)
.\venv\Scripts\python.exe main.py --subphase 6.2    # Run 6.2 (Selection rules)
.\venv\Scripts\python.exe main.py --subphase 7.1    # Run 7.1 (Save CSVs)
.\venv\Scripts\python.exe main.py --subphase 8.4    # Run 8.4 (Full system tests)
```

### 2. Test Single Pair Full Pipeline
```powershell
.\venv\Scripts\python.exe main.py --test-single
```

### 3. Run Entire Phase or All Phases
```powershell
.\venv\Scripts\python.exe main.py --phase 2        # Run complete Phase 2
.\venv\Scripts\python.exe main.py --all            # Run Phases 2 through 7 end-to-end
```

### 4. Launch Interactive Streamlit Application
```powershell
.\venv\Scripts\streamlit.exe run app.py
```
Open your browser at `http://localhost:8501`.
