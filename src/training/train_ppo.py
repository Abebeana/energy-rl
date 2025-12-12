# Standard library imports
import os
from pathlib import Path

# Third-party imports
import ray
from ray import tune
from ray.rllib.algorithms.ppo import PPOConfig

# Local imports
from src.config import CHECKPOINTS_DIR
from src.envs import create_env


MODELS_DIR = CHECKPOINTS_DIR

def train_ppo(num_iterations=100, checkpoint_freq=20):
    """Train a PPO agent using the new RLlib API stack."""
    print("Starting PPO training (new API stack)...")
    tune.register_env("BuildingEnergyEnv", lambda config: create_env())
    
    # Initialize Ray
    ray.shutdown()
    ray.init(ignore_reinit_error=True)

    # Ensure checkpoint directory exists
    os.makedirs(MODELS_DIR, exist_ok=True)

    # Configure PPO with new API stack
    config = (
        PPOConfig()
        .environment(env="BuildingEnergyEnv")
        .framework("torch")
        # New API stack (default in newer RLlib)
        .api_stack(
            enable_rl_module_and_learner=True,
            enable_env_runner_and_connector_v2=True,
        )
        # Environment runners
        .env_runners(
            num_env_runners=0,
            rollout_fragment_length="auto",
        )
        # Resources
        .resources(
            num_gpus=0,
        )
        # ============================================================
        # NEURAL NETWORK ARCHITECTURE
        # ============================================================
        # RLlib automatically reads from environment:
        #   - observation_space (6,) → Input layer: 6 neurons
        #   - action_space Discrete(3) → Output layer: 3 neurons
        #
        # Full architecture with LSTM:
        #   Input (6) → LSTM (128) → FC (256) → FC (256) → FC (128) → Output (3)
        #
        # Data flow:
        #   obs[6] → LSTM keeps memory → FC layers process → action logits[3]
        # ============================================================
        .rl_module(
            model_config={
                "use_lstm": True,           # Enable LSTM for temporal memory
                "lstm_cell_size": 128,      # LSTM hidden state size
                "max_seq_len": 48,          # Max sequence length for training
                "fcnet_hiddens": [256, 256, 128],  # FC layers after LSTM
                "fcnet_activation": "tanh",
                "vf_share_layers": False,   # Separate value network
            }
        )
        # Training hyperparameters
        .training(
            lr=3e-4,
            train_batch_size_per_learner=2048,
            minibatch_size=256,
            num_epochs=10,
            gamma=0.99,
            lambda_=0.95,
            clip_param=0.2,
            entropy_coeff=0.01,
            vf_loss_coeff=0.5,
            grad_clip=0.5,
        )
        # Disable loggers
        .debugging(logger_config={"type": "ray.tune.logger.NoopLogger"})
    )

    # Build algorithm
    algo = config.build()

    print(f"Starting PPO training for {num_iterations} iterations...")
    print(f"Checkpoints will be saved to: {MODELS_DIR}")
    
    # Training loop
    for i in range(num_iterations):
        result = algo.train()

        # Extract mean return from new API results
        mean_return = None
        if "env_runners" in result:
            er = result["env_runners"]
            mean_return = er.get("episode_return_mean", 
                                 er.get("episode_reward_mean", None))
        
        # Fallback
        if mean_return is None:
            mean_return = result.get("episode_reward_mean", 
                                     result.get("episode_return_mean", None))

        print(f"Iteration {i+1}/{num_iterations}, mean return: {mean_return}")

        # Save checkpoint periodically
        if checkpoint_freq and (i + 1) % checkpoint_freq == 0:
            checkpoint_path = algo.save_to_path(str(MODELS_DIR / f"checkpoint_{i+1}"))
            print(f"Checkpoint saved: {checkpoint_path}")

    # Save final checkpoint
    final_path = algo.save_to_path(str(MODELS_DIR / "checkpoint_final"))
    print(f"\nTraining complete! Final checkpoint: {final_path}")
    
    ray.shutdown()
    return algo





