# Standard library imports
import os
from pathlib import Path

# Third-party imports
import numpy as np
import pandas as pd

# Local imports
from src.config import (
    RAW_DATA_DIR,
    PROCESSED_DATA_DIR,
    INTERMEDIATE_DATA_DIR,
    RAW_BUILDING_ENERGY_FILE,
    RAW_SOLAR_FILE,
    RAW_WIND_FILE,
    INTERMEDIATE_BUILDING_FILE,
    INTERMEDIATE_SOLAR_FILE,
    INTERMEDIATE_WIND_FILE,
    BUILDING_ID,
    HOURS_PER_DAY,
    HOURS_PER_YEAR,
)


def process_solar_data():
    """Process solar energy data from raw to intermediate format."""
    data = pd.read_csv(RAW_DATA_DIR / RAW_SOLAR_FILE, comment='#')
    data['time'] = pd.to_datetime(data['time'])
    
    # Select only time and electricity columns
    final_data = data[['time', 'electricity']].copy()
    final_data = final_data.rename(columns={'electricity': 'electricity_kwh'})
    
    # Sort by time
    final_data = final_data.sort_values('time')
    final_data.to_csv(INTERMEDIATE_DATA_DIR / INTERMEDIATE_SOLAR_FILE, index=False)
    return final_data


def process_wind_data():
    """Process wind energy data from raw to intermediate format."""
    data = pd.read_csv(RAW_DATA_DIR / RAW_WIND_FILE, comment='#')
    data['time'] = pd.to_datetime(data['time'])
    
    # Select only time and electricity columns
    final_data = data[['time', 'electricity']].copy()
    final_data = final_data.rename(columns={'electricity': 'electricity_kwh'})
    
    # Sort by time
    final_data = final_data.sort_values('time')
    final_data.to_csv(INTERMEDIATE_DATA_DIR / INTERMEDIATE_WIND_FILE, index=False)
    return final_data


def process_building_energy_data():
    """Process building energy usage data from raw to intermediate format."""
    data = pd.read_csv(RAW_DATA_DIR / RAW_BUILDING_ENERGY_FILE)
    
    # Filter for specific building
    df_building = data[data["Building_ID"] == BUILDING_ID]
    final_data = df_building[["Timestamp", "Energy_Usage (kWh)"]].copy()
    final_data = final_data.rename(
        columns={
            "Timestamp": "time",
            "Energy_Usage (kWh)": "electricity_kwh"
        }
    )
    final_data = final_data.set_index("time")
    
    # Get the electricity values
    electricity_values = final_data['electricity_kwh'].values
    
    # Calculate how many times to repeat the pattern to reach HOURS_PER_YEAR
    num_repeats = int(np.ceil(HOURS_PER_YEAR / len(electricity_values)))
    
    # Repeat the values to fill a full year
    repeated_values = np.tile(electricity_values, num_repeats)[:HOURS_PER_YEAR]
    
    # Create new time index from 2024-01-01 00:00:00 to 2024-12-31 23:00:00
    start_date = pd.Timestamp('2024-01-01 00:00:00')
    new_time_index = pd.date_range(start=start_date, periods=HOURS_PER_YEAR, freq='H')
    
    # Create new dataframe with repeated pattern
    final_data = pd.DataFrame({
        "time": new_time_index,
        'electricity_kwh': repeated_values
    })
    final_data.to_csv(INTERMEDIATE_DATA_DIR / INTERMEDIATE_BUILDING_FILE, index=False)
    return final_data


def create_numpy_matrices():
    """Convert all intermediate CSV files to NumPy matrices (days × hours)."""
    for file in os.listdir(INTERMEDIATE_DATA_DIR):
        if file.endswith(".csv"):
            data = pd.read_csv(INTERMEDIATE_DATA_DIR / file)
            electricity_values = data["electricity_kwh"].values
            
            # Ensure length is divisible by HOURS_PER_DAY
            remaining_values = len(electricity_values) % HOURS_PER_DAY
            if remaining_values != 0:
                electricity_values = electricity_values[:-remaining_values]
            
            # Reshape into (days, hours_per_day) matrix
            matrix = electricity_values.reshape(-1, HOURS_PER_DAY)
            
            # Save as .npy file
            npy_file_name = file.replace(".csv", ".npy")
            np.save(PROCESSED_DATA_DIR / npy_file_name, matrix)
            print(f"Created {npy_file_name} with shape {matrix.shape}")


def process_all_data():
    """Run the complete data processing pipeline."""
    print("Processing solar data...")
    process_solar_data()
    
    print("Processing wind data...")
    process_wind_data()
    
    print("Processing building energy data...")
    process_building_energy_data()
    
    print("Creating NumPy matrices...")
    create_numpy_matrices()
    
    print("Data processing complete!")