"""Building energy management gym environment."""

# Standard library imports
from pathlib import Path

# Third-party imports
import numpy as np
import gymnasium as gym
from gymnasium import spaces

# Local imports
from src.config import (
    PROCESSED_DATA_DIR,
    HOURS_PER_YEAR,
    HOURS_PER_DAY,
    PROCESSED_BUILDING_NPY,
    PROCESSED_SOLAR_NPY,
    PROCESSED_WIND_NPY,
)


class BuildingEnergyEnv(gym.Env):
    metadata = {'render.modes': ['human']}

    def __init__(self):
        super().__init__()
        print("Initializing Building Energy Environment...")

        # Episode configuration - use 2 days (48 hours) for faster learning
        # Training on first 15 days only for consistent temporal patterns
        self.max_steps = 48  # 2 days of hourly steps
        self.training_window = 15 * 24  # First 15 days (360 hours)
        self.total_data_hours = HOURS_PER_YEAR  # Full data available
        self.current_step = 0
        self.episode_start_idx = 0  # Start within training window (not random across year)
        self.dt = 1.0  # one hour per step

        # Load profiles (flatten to 1D hour vectors)
        self.energy_consumption_profile = self._prepare_profile(PROCESSED_BUILDING_NPY)
        self.solar_generation_profile = self._prepare_profile(PROCESSED_SOLAR_NPY)
        self.wind_generation_profile = self._prepare_profile(PROCESSED_WIND_NPY)
        self.total_data_hours = len(self.energy_consumption_profile)
        self._update_normalization()

        # ============================================================
        # ACTION SPACE - RLlib reads this to create output layer
        # ============================================================
        # Discrete(3) means 3 possible actions:
        #   Action 0: CHARGE    - Battery charges from grid/renewables (-200 kW)
        #   Action 1: IDLE      - No battery operation (0 kW)
        #   Action 2: DISCHARGE - Battery supplies building (+200 kW)
        # RLlib will automatically create output layer with 3 neurons
        self.action_space = spaces.Discrete(3)

        # ============================================================
        # OBSERVATION SPACE - RLlib reads this to create input layer
        # ============================================================
        # Box(6,) means 6 continuous values, all normalized to [0, 1]:
        #   [0] battery_soc    - Battery state of charge (0=empty, 1=full)
        #   [1] consumption    - Building demand (normalized)
        #   [2] solar          - Solar generation (normalized)
        #   [3] wind           - Wind generation (normalized)
        #   [4] time_of_day    - Hour/24 (0=midnight, 0.5=noon, 1=midnight)
        #   [5] day_of_year    - Day/365 (seasonal indicator)
        # RLlib will automatically create input layer with 6 neurons
        self.observation_space = spaces.Box(
            low=np.zeros(6, dtype=np.float32),
            high=np.ones(6, dtype=np.float32),
            dtype=np.float32,
        )

        # Battery parameters - scaled to be meaningful relative to demand
        # Typical demand is 100-500 kWh/hour, so battery should cover significant portion
        self.battery_capacity_kwh = 500.0  # Can store ~1-2 hours of demand
        self.battery_max_power_kw = 200.0  # Can cover ~50% of peak demand

        # Safety buffers on renewables (fraction reserved, not used directly)
        self.solar_buffer_fraction = 0.0
        self.wind_buffer_fraction = 0.0

        # State variables
        self.battery_soc = 0.5

    def _prepare_profile(self, file_name: str) -> np.ndarray:
        """Load a processed .npy file, sanitize, flatten, and fit to max_steps."""
        data = np.load(Path(PROCESSED_DATA_DIR) / file_name)
        flat = data.reshape(-1)
        return flat

    def step(self, action):
        """One timestep using charge/idle/discharge mapping and grid-minimizing reward."""
        assert self.action_space.contains(action), "Invalid action"

        # Data index = episode start + current step
        data_idx = self.episode_start_idx + self.current_step

        # Fetch current profiles (sanitized)
        demand = float(np.nan_to_num(self.energy_consumption_profile[data_idx], nan=0.0))
        solar = float(np.nan_to_num(self.solar_generation_profile[data_idx], nan=0.0))
        wind = float(np.nan_to_num(self.wind_generation_profile[data_idx], nan=0.0))

        # Map action: 0 charge, 1 idle, 2 discharge
        if action == 0:
            desired_power = -self.battery_max_power_kw  # charge (grid or renewables into battery)
        elif action == 1:
            desired_power = 0.0
        else:  # action == 2
            desired_power = self.battery_max_power_kw   # discharge (battery supplies)

        # Battery energy update (dt hours)
        old_energy = self.battery_soc * self.battery_capacity_kwh
        new_energy = np.clip(old_energy - desired_power * self.dt, 0.0, self.battery_capacity_kwh)
        actual_power = (old_energy - new_energy) / self.dt  # positive means discharge to load
        self.battery_soc = new_energy / self.battery_capacity_kwh

        # Effective renewables after buffer margins
        solar_effective = solar * (1.0 - self.solar_buffer_fraction)
        wind_effective = wind * (1.0 - self.wind_buffer_fraction)
        renewable = solar_effective + wind_effective

        # Grid import (cannot be negative)
        grid = max(demand - renewable - actual_power, 0.0)

        # Reward design for clear learning signal:
        # 1. Base: penalize grid usage relative to demand
        grid_ratio = grid / (demand + 1e-6)
        reward = -grid_ratio  # ranges from 0 (no grid) to -1 (all from grid)
        
        # 2. Bonus for discharging when demand > renewables (smart discharge)
        if actual_power > 0 and demand > renewable:
            reward += 0.2 * (actual_power / self.battery_max_power_kw)
        
        # 3. Bigger bonus for charging when renewables > demand (store excess)
        if actual_power < 0 and renewable > demand:
            reward += 0.3 * (-actual_power / self.battery_max_power_kw)
        
        # 4. Bonus for maintaining good SOC level (ready to discharge when needed)
        if self.battery_soc > 0.3:
            reward += 0.05
        elif self.battery_soc < 0.1:
            reward -= 0.1  # Penalty for running too low
        
        reward = float(np.clip(reward, -2.0, 0.5))

        # Advance time
        self.current_step += 1
        terminated = self.current_step >= self.max_steps
        truncated = False
        if terminated:
            self.current_step = self.max_steps - 1  # clamp for safe obs indexing

        observation = self._get_observation()
        info = {
            "demand": demand,
            "solar": solar,
            "wind": wind,
            "actual_battery_power_kw": actual_power,
            "grid_import_kw": grid,
        }
        return observation, reward, terminated, truncated, info

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.current_step = 0
        # Start within first 15 days only (consistent temporal patterns)
        # This prevents model confusion from random seasonal jumps
        max_start = self.training_window - self.max_steps - 1
        self.episode_start_idx = self.np_random.integers(0, max(1, max_start))
        self.battery_soc = 0.5
        return self._get_observation(), {}

    def render(self, mode='human'):
        data_idx = self.episode_start_idx + self.current_step
        print(
            f"Step {self.current_step}: SOC={self.battery_soc:.2f}, "
            f"cons={self.energy_consumption_profile[data_idx]:.2f}, "
            f"solar={self.solar_generation_profile[data_idx]:.2f}, "
            f"wind={self.wind_generation_profile[data_idx]:.2f}"
        )

    def _get_observation(self):
        data_idx = self.episode_start_idx + min(self.current_step, self.max_steps - 1)
        soc_norm = self.battery_soc  # already in [0, 1]
        consumption = np.nan_to_num(self.energy_consumption_profile[data_idx] / self.max_consumption, nan=0.0)
        solar_gen = np.nan_to_num(self.solar_generation_profile[data_idx] / self.max_solar_generation, nan=0.0)
        wind_gen = np.nan_to_num(self.wind_generation_profile[data_idx] / self.max_wind_generation, nan=0.0)
        # Clip to [0,1] to respect observation space
        consumption = float(np.clip(consumption, 0.0, 1.0))
        solar_gen = float(np.clip(solar_gen, 0.0, 1.0))
        wind_gen = float(np.clip(wind_gen, 0.0, 1.0))
        time_of_day = (data_idx % HOURS_PER_DAY) / HOURS_PER_DAY
        day_of_year = (data_idx % HOURS_PER_YEAR) / HOURS_PER_YEAR
        return np.array(
            [
                soc_norm,
                consumption,
                solar_gen,
                wind_gen,
                time_of_day,
                day_of_year,
            ],
            dtype=np.float32,
        )

    def _update_normalization(self):
        # Avoid division by zero when normalizing
        self.max_consumption = max(np.max(self.energy_consumption_profile), 1e-3)
        self.max_solar_generation = max(np.max(self.solar_generation_profile), 1e-3)
        self.max_wind_generation = max(np.max(self.wind_generation_profile), 1e-3)


def create_env():
    """Factory for BuildingEnergyEnv to keep a clean import surface."""
    return BuildingEnergyEnv()


