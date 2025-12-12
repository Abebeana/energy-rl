from pathlib import Path
import os

# ======================================
# Directory Paths
# ======================================
BASE_DIR = Path(__file__).resolve().parent.parent.parent
SRC_DIR = BASE_DIR / 'src'
CONFIG_DIR = SRC_DIR / 'config'
DATA_DIR = BASE_DIR / 'data'
RAW_DATA_DIR = DATA_DIR / 'raw'
PROCESSED_DATA_DIR = DATA_DIR / 'processed'
INTERMEDIATE_DATA_DIR = DATA_DIR / 'intermediate'
FIGURES_DIR = BASE_DIR / 'figures'
CHECKPOINTS_DIR = BASE_DIR / 'checkpoints'

# ======================================
# Raw Data Files
# ======================================
RAW_BUILDING_ENERGY_FILE = "building_energy_data_extended.csv"
RAW_SOLAR_FILE = "solar_uae.csv"
RAW_WIND_FILE = "wind_uae.csv"

# ======================================
# Processed Data Files (Intermediate)
# ======================================
INTERMEDIATE_BUILDING_FILE = f"processed_{RAW_BUILDING_ENERGY_FILE}"
INTERMEDIATE_SOLAR_FILE = f"processed_energy_data_{RAW_SOLAR_FILE}"
INTERMEDIATE_WIND_FILE = f"processed_energy_data_{RAW_WIND_FILE}"

# ======================================
# Final Processed Data Files (NumPy)
# ======================================
PROCESSED_BUILDING_NPY = "processed_building_energy_data_extended.npy"
PROCESSED_SOLAR_NPY = "processed_energy_data_solar_uae.npy"
PROCESSED_WIND_NPY = "processed_energy_data_wind_uae.npy"

# ======================================
# Data Processing Parameters
# ======================================
BUILDING_ID = "B002"  # Default building to process
HOURS_PER_DAY = 24
HOURS_PER_YEAR = 8784  # 366 days * 24 hours (leap year)

def ensure_directories():
    """Create all necessary directories if they don't exist."""
    dirs = [
        CONFIG_DIR,
        DATA_DIR,
        RAW_DATA_DIR,
        PROCESSED_DATA_DIR,
        INTERMEDIATE_DATA_DIR,
        FIGURES_DIR,
        CHECKPOINTS_DIR
    ]
    for directory in dirs:
        os.makedirs(directory, exist_ok=True)