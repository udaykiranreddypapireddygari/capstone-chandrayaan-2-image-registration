
from pathlib import Path

# Root project directory: capstone
BASE_DIR = Path(__file__).resolve().parents[2]

# Dataset folder in your existing structure
DATA_DIR = BASE_DIR / "data_for_sih_2026"

# Output directory
OUTPUT_DIR = BASE_DIR / "outputs"

# Supported image formats
IMAGE_EXTENSIONS = {".tif", ".tiff", ".png", ".jpg", ".jpeg"}
