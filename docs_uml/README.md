# RL Energy Management Documentation

## Project Overview

This project uses **Reinforcement Learning (PPO with LSTM)** to optimize building energy management. The agent learns to control a battery system to minimize grid electricity consumption by intelligently charging from renewable sources (solar/wind) and discharging during high demand.

### Key Results
- **54% average grid reduction** (best episodes: 77%)
- LSTM enables temporal pattern learning across 48-hour episodes
- Outperforms random baseline policy

## Diagrams Overview

This folder contains PlantUML diagrams explaining the project structure and concepts.

### Project Structure
- **`architecture.puml`** - Overall project architecture and module relationships
- **`full_pipeline.puml`** - Complete flow from main.py through all stages

### Module Documentation
- **`module_config.puml`** - Config module (paths and constants)
- **`module_data.puml`** - Data loading and processing
- **`module_environment.puml`** - Gymnasium RL environment
- **`module_training.puml`** - PPO training with RLlib (New API Stack)
- **`module_evaluation.puml`** - Policy evaluation with LSTM support
- **`module_visualization.puml`** - Plotting results

### LSTM & Neural Network
- **`lstm_architecture.puml`** - LSTM + FC network architecture
- **`lstm_memory_flow.puml`** - How LSTM maintains state across timesteps

### PPO Training Concepts
- **`ppo_training_diagram.puml`** - Detailed training flow
- **`ppo_concepts_simple.puml`** - Simple batch/epoch/minibatch visualization
- **`ppo_data_flow.puml`** - Data flow from episode to iteration

## How to View

### Option 1: VS Code Extension
1. Install "PlantUML" extension
2. Open any `.puml` file
3. Press `Alt+D` to preview

### Option 2: Online
1. Go to [plantuml.com](http://www.plantuml.com/plantuml/uml/)
2. Paste the content of any `.puml` file
3. View the diagram

### Option 3: Command Line
```bash
# Install PlantUML
sudo apt install plantuml

# Generate all PNGs
plantuml docs/*.puml

# Or generate specific file
plantuml docs/architecture.puml
```

## Quick Reference

### Project Flow
```
main.py
  ├── config_info()        → Print paths
  ├── data_info()          → Process CSV → NPY
  ├── envs_info()          → Test environment
  ├── training_info()      → Train PPO+LSTM (100 iterations)
  ├── evaluation_info()    → Test trained policy
  └── visualization_info() → Generate plots
```

### Key Parameters
| Parameter | Value | Description |
|-----------|-------|-------------|
| Episode length | 48 steps | 48 hours of simulation |
| Training window | First 15 days | 360 hours of data |
| Batch size | 480 steps | 10 episodes per iteration |
| Minibatch | 48 steps | 1 episode per gradient update |
| Epochs | 10 | Times to reuse batch |
| Iterations | 100 | Total training cycles |
| LSTM cell | 128 units | Memory capacity |
| FC Network | [256,256,128] | Hidden layer sizes |

### Neural Network Architecture
```
Observation (6)
      ↓
   LSTM (128) ←── maintains memory across steps
      ↓
  Dense (256)
      ↓
  Dense (256)
      ↓
  Dense (128)
      ↓
  Action (3): [charge, idle, discharge]
```

### Environment
- **State**: [hour, demand, solar, wind, soc, net_demand]
- **Actions**: 0=Charge, 1=Idle, 2=Discharge
- **Battery**: 500 kWh capacity, 200 kW max power
- **Reward**: Negative of grid import + bonuses for smart battery use
