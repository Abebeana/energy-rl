print("Importing config package...")

from .config import (
    # Directories
    CONFIG_DIR,
    DATA_DIR,
    RAW_DATA_DIR,
    PROCESSED_DATA_DIR,
    INTERMEDIATE_DATA_DIR,
    FIGURES_DIR,
    CHECKPOINTS_DIR,
    # Raw data files
    RAW_BUILDING_ENERGY_FILE,
    RAW_SOLAR_FILE,
    RAW_WIND_FILE,
    # Intermediate files
    INTERMEDIATE_BUILDING_FILE,
    INTERMEDIATE_SOLAR_FILE,
    INTERMEDIATE_WIND_FILE,
    # Processed files
    PROCESSED_BUILDING_NPY,
    PROCESSED_SOLAR_NPY,
    PROCESSED_WIND_NPY,
    # Parameters
    BUILDING_ID,
    HOURS_PER_DAY,
    HOURS_PER_YEAR,
    # Functions
    ensure_directories
)
ensure_directories()
