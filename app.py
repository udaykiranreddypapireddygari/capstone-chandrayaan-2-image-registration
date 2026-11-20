"""
Chandrayaan-2 to LRO Lunar Image Registration Application
=========================================================
Entry point for launching the interactive Streamlit user interface.
Run with:
    streamlit run app.py
"""

import sys
from pathlib import Path

# Set up project root
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.phase8_streamlit.phase8_streamlit_app import main

if __name__ == "__main__":
    main()
