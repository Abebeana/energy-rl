# Standard library imports
import os
from pathlib import Path

# Third-party imports
import numpy as np
import ray
from ray import tune
from ray.rllib.algorithms.ppo import PPO

# Local imports
from src.config import CHECKPOINTS_DIR, FIGURES_DIR
from src.envs import create_env


def load_trained_model(checkpoint_path=None):
    """Load a trained PPO model from checkpoint (new API)."""
    if checkpoint_path is None:
        checkpoint_path = CHECKPOINTS_DIR / "checkpoint_final"
    
    # Initialize Ray if needed
    if not ray.is_initialized():
        ray.init(ignore_reinit_error=True)
    
    # Register the environment
    tune.register_env("BuildingEnergyEnv", lambda config: create_env())
    
    # Restore using new API
    algo = PPO.from_checkpoint(str(checkpoint_path))
    return algo


def evaluate_episode(env, algo, render=False):
    """Run one episode and collect metrics using env_runner (supports LSTM)."""
    import torch
    
    # Use env_runner.sample() which properly handles LSTM states
    env_runner = algo.env_runner
    
    # Sample until we get a complete full-length episode (48 steps)
    max_attempts = 10
    for attempt in range(max_attempts):
        episodes = env_runner.sample()
        
        # Find a complete full-length episode (48 steps)
        complete_episodes = [ep for ep in episodes if ep.is_done and len(ep.get_rewards()) == 48]
        
        if complete_episodes:
            break
    
    if not complete_episodes:
        # Fall back to any complete episode
        for attempt in range(max_attempts):
            episodes = env_runner.sample()
            complete_episodes = [ep for ep in episodes if ep.is_done]
            if complete_episodes:
                break
    
    if not complete_episodes:
        raise RuntimeError("Could not get a complete episode")
    
    episode = complete_episodes[0]
    
    # Extract data from episode
    rewards = episode.get_rewards()
    actions = episode.get_actions()
    observations = episode.get_observations()
    
    total_reward = episode.get_return()
    steps = len(rewards)
    
    # Build metrics from observations
    # Obs format: [hour, demand, solar, wind, soc, net_demand]
    metrics = {
        "rewards": list(rewards),
        "soc": list(observations[:-1, 4]),  # SOC from observations (exclude final obs)
        "demand": list(observations[:-1, 1] * 500),  # Denormalize demand
        "solar": list(observations[:-1, 2] * 500),   # Denormalize solar  
        "wind": list(observations[:-1, 3] * 500),    # Denormalize wind
        "grid": [],  # Will estimate from net_demand
        "actions": list(actions),
        "battery_power": [],  # Will estimate
    }
    
    # Estimate grid and battery from observations
    for i in range(steps):
        net_demand = observations[i, 5] * 500  # Denormalize
        action = actions[i]
        
        # Estimate battery power from action
        if action == 0:  # charge
            battery_power = -200  # Max charge
        elif action == 2:  # discharge
            battery_power = 200  # Max discharge
        else:
            battery_power = 0
        
        # Grid = net_demand - battery_discharge
        grid = max(0, net_demand - battery_power)
        
        metrics["grid"].append(grid)
        metrics["battery_power"].append(battery_power)
    
    return total_reward, steps, metrics


def evaluate_episode_detailed(env, algo, render=False):
    """Run one episode with detailed metrics by stepping through env manually.
    
    Note: This function is for non-LSTM models. For LSTM, use evaluate_episode().
    """
    import torch
    
    obs, _ = env.reset()
    done = False
    total_reward = 0
    steps = 0
    
    # Track metrics
    metrics = {
        "rewards": [],
        "soc": [],
        "demand": [],
        "solar": [],
        "wind": [],
        "grid": [],
        "actions": [],
        "battery_power": [],
    }
    
    # Get RLModule for inference (new API)
    rl_module = algo.get_module()
    
    # Check if using LSTM (has state)
    has_lstm = hasattr(rl_module, "get_initial_state") and rl_module.get_initial_state()
    
    if has_lstm:
        # For LSTM models, use the env_runner approach instead
        return evaluate_episode(env, algo, render)
    
    while not done:
        # Convert obs to tensor batch format
        obs_tensor = torch.tensor(obs, dtype=torch.float32).unsqueeze(0)
        
        # Forward pass through the module
        with torch.no_grad():
            output = rl_module.forward_inference({"obs": obs_tensor})
        
        # Get action from output
        action_logits = output["action_dist_inputs"]
        action = int(torch.argmax(action_logits, dim=-1).item())
        
        # Step environment
        obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        
        # Record metrics
        total_reward += reward
        steps += 1
        metrics["rewards"].append(reward)
        metrics["soc"].append(env.battery_soc)
        metrics["demand"].append(info["demand"])
        metrics["solar"].append(info["solar"])
        metrics["wind"].append(info["wind"])
        metrics["grid"].append(info["grid_import_kw"])
        metrics["actions"].append(action)
        metrics["battery_power"].append(info["actual_battery_power_kw"])
        
        if render:
            env.render()
    
    return total_reward, steps, metrics


def evaluate_policy(num_episodes=10, checkpoint_path=None):
    """Evaluate trained policy over multiple episodes."""
    print("=" * 60)
    print("POLICY EVALUATION")
    print("=" * 60)
    
    # Load model
    print("Loading trained model...")
    try:
        algo = load_trained_model(checkpoint_path)
    except Exception as e:
        print(f"Could not load model: {e}")
        print("Make sure training has completed and checkpoint exists.")
        return None
    
    # Create environment
    env = create_env()
    
    # Run evaluation episodes
    all_rewards = []
    all_metrics = []
    
    print(f"Running {num_episodes} evaluation episodes...")
    for ep in range(num_episodes):
        reward, steps, metrics = evaluate_episode(env, algo)
        all_rewards.append(reward)
        all_metrics.append(metrics)
        print(f"  Episode {ep+1}: reward={reward:.2f}, steps={steps}")
    
    # Summary statistics
    mean_reward = np.mean(all_rewards)
    std_reward = np.std(all_rewards)
    min_reward = np.min(all_rewards)
    max_reward = np.max(all_rewards)
    
    print("\n" + "=" * 60)
    print("EVALUATION SUMMARY")
    print("=" * 60)
    print(f"Episodes:    {num_episodes}")
    print(f"Mean Reward: {mean_reward:.2f} +/- {std_reward:.2f}")
    print(f"Min Reward:  {min_reward:.2f}")
    print(f"Max Reward:  {max_reward:.2f}")
    
    # Calculate grid reduction
    worst_case = -env.max_steps  # All from grid = -1 per step
    grid_reduction = (1 - mean_reward / worst_case) * 100
    print(f"Grid Reduction: {grid_reduction:.1f}%")
    
    # Save results
    results = {
        "rewards": all_rewards,
        "mean_reward": mean_reward,
        "std_reward": std_reward,
        "grid_reduction": grid_reduction,
        "metrics": all_metrics,
    }
    
    # Save last episode metrics for visualization
    os.makedirs(FIGURES_DIR, exist_ok=True)
    np.save(FIGURES_DIR / "eval_metrics.npy", all_metrics[-1], allow_pickle=True)
    print(f"\nMetrics saved to {FIGURES_DIR / 'eval_metrics.npy'}")
    
    ray.shutdown()
    return results


def compare_with_baseline(num_episodes=5):
    """Compare trained policy with random baseline."""
    print("\n" + "=" * 60)
    print("BASELINE COMPARISON")
    print("=" * 60)
    
    env = create_env()
    
    # Random baseline
    random_rewards = []
    for _ in range(num_episodes):
        obs, _ = env.reset()
        done = False
        total = 0
        while not done:
            action = env.action_space.sample()
            obs, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            total += reward
        random_rewards.append(total)
    
    print(f"Random Policy: {np.mean(random_rewards):.2f} +/- {np.std(random_rewards):.2f}")
    
    # Idle baseline (always action 1)
    idle_rewards = []
    for _ in range(num_episodes):
        obs, _ = env.reset()
        done = False
        total = 0
        while not done:
            obs, reward, terminated, truncated, _ = env.step(1)  # idle
            done = terminated or truncated
            total += reward
        idle_rewards.append(total)
    
    print(f"Idle Policy:   {np.mean(idle_rewards):.2f} +/- {np.std(idle_rewards):.2f}")
    
    return {
        "random": np.mean(random_rewards),
        "idle": np.mean(idle_rewards),
    }


def policy():
    """Main evaluation function called from main.py."""
    results = evaluate_policy(num_episodes=10)
    if results:
        compare_with_baseline(num_episodes=5)
    return results