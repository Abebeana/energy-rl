# Standard library imports
import os
from pathlib import Path

# Third-party imports
import numpy as np
import matplotlib.pyplot as plt

# Local imports
from src.config import FIGURES_DIR


def plot_episode_metrics(metrics, save_path=None):
    """Plot energy metrics from one episode."""
    steps = range(len(metrics["demand"]))
    
    fig, axes = plt.subplots(4, 1, figsize=(12, 10), sharex=True)
    
    # Plot 1: Energy sources and demand
    ax1 = axes[0]
    ax1.plot(steps, metrics["demand"], label="Demand", color="red", linewidth=2)
    ax1.plot(steps, metrics["solar"], label="Solar", color="orange")
    ax1.plot(steps, metrics["wind"], label="Wind", color="skyblue")
    ax1.fill_between(steps, 0, metrics["grid"], alpha=0.3, color="gray", label="Grid Import")
    ax1.set_ylabel("Power (kW)")
    ax1.set_title("Energy Supply and Demand")
    ax1.legend(loc="upper right")
    ax1.grid(True, alpha=0.3)
    
    # Plot 2: Battery state of charge
    ax2 = axes[1]
    ax2.plot(steps, np.array(metrics["soc"]) * 100, color="green", linewidth=2)
    ax2.fill_between(steps, 0, np.array(metrics["soc"]) * 100, alpha=0.3, color="green")
    ax2.set_ylabel("SOC (%)")
    ax2.set_title("Battery State of Charge")
    ax2.set_ylim(0, 100)
    ax2.grid(True, alpha=0.3)
    
    # Plot 3: Battery power (charge/discharge)
    ax3 = axes[2]
    power = metrics["battery_power"]
    colors = ["green" if p > 0 else "red" for p in power]
    ax3.bar(steps, power, color=colors, alpha=0.7)
    ax3.axhline(y=0, color="black", linestyle="-", linewidth=0.5)
    ax3.set_ylabel("Power (kW)")
    ax3.set_title("Battery Power (+ discharge, - charge)")
    ax3.grid(True, alpha=0.3)
    
    # Plot 4: Actions and rewards
    ax4 = axes[3]
    action_names = {0: "Charge", 1: "Idle", 2: "Discharge"}
    action_colors = {0: "red", 1: "gray", 2: "green"}
    for i, a in enumerate(metrics["actions"]):
        ax4.bar(i, 1, color=action_colors[a], alpha=0.7)
    ax4.set_ylabel("Action")
    ax4.set_xlabel("Time Step (hours)")
    ax4.set_title("Actions Taken")
    ax4.set_yticks([0.5])
    ax4.set_yticklabels([""])
    
    # Add legend for actions
    from matplotlib.patches import Patch
    legend_elements = [Patch(facecolor=action_colors[k], label=v) 
                       for k, v in action_names.items()]
    ax4.legend(handles=legend_elements, loc="upper right")
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved: {save_path}")
    
    plt.close(fig)
    return fig


def plot_reward_comparison(trained_reward, random_reward, idle_reward, save_path=None):
    """Plot bar chart comparing policy rewards."""
    policies = ["Trained PPO", "Random", "Idle"]
    rewards = [trained_reward, random_reward, idle_reward]
    colors = ["green", "orange", "gray"]
    
    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(policies, rewards, color=colors, edgecolor="black")
    
    # Add value labels on bars
    for bar, reward in zip(bars, rewards):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                f"{reward:.1f}", ha="center", va="bottom", fontsize=12)
    
    ax.set_ylabel("Episode Reward")
    ax.set_title("Policy Comparison")
    ax.axhline(y=0, color="black", linestyle="-", linewidth=0.5)
    ax.grid(True, alpha=0.3, axis="y")
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved: {save_path}")
    
    plt.close(fig)
    return fig


def plot_grid_reduction(metrics, save_path=None):
    """Plot grid import reduction analysis."""
    demand = np.array(metrics["demand"])
    grid = np.array(metrics["grid"])
    renewable = np.array(metrics["solar"]) + np.array(metrics["wind"])
    
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    # Pie chart: energy sources
    ax1 = axes[0]
    total_demand = demand.sum()
    from_grid = grid.sum()
    from_renewable = renewable.sum()
    from_battery = max(0, total_demand - from_grid - from_renewable)
    
    sizes = [from_grid, from_renewable, from_battery]
    labels = [f"Grid\n{from_grid:.0f} kWh", 
              f"Renewables\n{from_renewable:.0f} kWh",
              f"Battery\n{from_battery:.0f} kWh"]
    colors = ["gray", "green", "blue"]
    
    ax1.pie(sizes, labels=labels, colors=colors, autopct="%1.1f%%",
            startangle=90, explode=(0.05, 0, 0))
    ax1.set_title("Energy Source Distribution")
    
    # Bar chart: hourly comparison
    ax2 = axes[1]
    hours = range(len(demand))
    ax2.bar(hours, demand, label="Demand", color="red", alpha=0.5)
    ax2.bar(hours, grid, label="Grid Used", color="gray", alpha=0.8)
    ax2.set_xlabel("Hour")
    ax2.set_ylabel("Energy (kWh)")
    ax2.set_title("Demand vs Grid Import")
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved: {save_path}")
    
    plt.close(fig)
    return fig


def visualize():
    """Main visualization function called from main.py."""
    print("=" * 60)
    print("VISUALIZATION")
    print("=" * 60)
    
    # Ensure figures directory exists
    os.makedirs(FIGURES_DIR, exist_ok=True)
    
    # Load saved metrics
    metrics_path = FIGURES_DIR / "eval_metrics.npy"
    if not metrics_path.exists():
        print(f"No metrics found at {metrics_path}")
        print("Run evaluation first to generate metrics.")
        return
    
    print(f"Loading metrics from {metrics_path}")
    metrics = np.load(metrics_path, allow_pickle=True).item()
    
    # Generate plots
    print("\nGenerating episode metrics plot...")
    plot_episode_metrics(metrics, save_path=FIGURES_DIR / "episode_metrics.png")
    
    print("\nGenerating grid reduction plot...")
    plot_grid_reduction(metrics, save_path=FIGURES_DIR / "grid_reduction.png")
    
    print("\n" + "=" * 60)
    print(f"All figures saved to: {FIGURES_DIR}")
    print("=" * 60)