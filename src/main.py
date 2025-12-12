from src import (
        config, data, envs, 
        evaluation, training,
        visualization
        )

def config_info():
        print("=" * 70)
        print("CONFIG INFO")
        print("=" * 70)
        print(f"Config directory: {config.CONFIG_DIR}")
        print(f"Data directory: {config.DATA_DIR}")
        print(f"Checkpoints: {config.CHECKPOINTS_DIR}")
        print(f"Figures: {config.FIGURES_DIR}")

def data_info():
        print("=" * 70)
        print("DATA PROCESSING")
        print("=" * 70)
        # reload_data = input("Reload and process data? (y/n): ").strip().lower() == 'y'
        # if reload_data:
        data.process_all_data()
        print("Data processed successfully.")

def envs_info():
        print("=" * 70)
        print("ENVIRONMENT TEST")
        print("=" * 70)
        env = envs.create_env()
        obs, _ = env.reset()
        print(f"Action space: {env.action_space}")
        print(f"Observation space: {env.observation_space}")
        print(f"Episode length: {env.max_steps} steps")
        print(f"Battery: {env.battery_capacity_kwh} kWh, {env.battery_max_power_kw} kW")
        
        # Quick test run
        total_reward = 0
        for _ in range(10):
                action = env.action_space.sample()
                obs, reward, done, _, info = env.step(action)
                total_reward += reward
        print(f"Test run (10 steps): total reward = {total_reward:.2f}")

def training_info():
        print("=" * 70)
        print("TRAINING")
        print("=" * 70)
        training.train_ppo()
        print("\ntraining completed.")

def evaluation_info():
        print("=" * 70)
        print("EVALUATION")
        print("=" * 70)
        evaluation.policy()

def visualization_info():
        print("=" * 70)
        print("VISUALIZATION")
        print("=" * 70)
        visualization.visualize()

def main():
        config_info()
        data_info()
        envs_info()
        training_info()
        evaluation_info()
        visualization_info()
        print("=" * 70)
        print("ALL DONE!")
        print("=" * 70)

if __name__ == "__main__":
        main()