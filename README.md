# 2D Gust-Aware Drone Battery Planner

An interactive 2D drone trajectory planning and flight control application combining **wind-aware weighted A\***, **spatiotemporal wind field prediction (PyTorch 1D-CNN + 2D-CNN)**, and **Reinforcement Learning (PPO via Stable-Baselines3)** inside a `1280x800` dark-mode Pygame + `pygame-gui` dashboard.

## Project Structure

```text
drone-battery-planner/
├── main.py                      # GUI entry point
├── train_rl.py                  # CLI PPO training script (--timesteps 200000)
├── requirements.txt
├── weights/
│   ├── wind_predictor.pt        # Pretrained spatiotemporal wind predictor
│   └── ppo_drone.zip            # Optional trained PPO policy
└── src/
    ├── env/
    │   ├── physics.py           # Shared aerodynamic drag & battery energy equations
    │   ├── wind_sim.py          # 20x20 spatiotemporal wind (laminar + vortices + gusts)
    │   └── drone_env.py         # Gymnasium DroneEnv (Pygame-free)
    ├── models/
    │   └── wind_predictor.py    # Past-5 -> Next-3 PyTorch wind predictor + trainer
    ├── planners/
    │   └── astar.py             # 8-connected energy-weighted A* (+ pure_astar mode)
    ├── rl/
    │   └── controller.py        # SB3 PPO wrapper + PD wind-compensation fallback
    └── ui/
        ├── dashboard.py         # 1280x800 split-screen simulation & telemetry UI
        └── theme.json           # Dark-mode pygame-gui theme
```

## Quick Start

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

2. Train or refresh the spatiotemporal wind predictor (< 15s on CPU):
   ```bash
   python -m src.models.wind_predictor
   ```

3. Launch the interactive dashboard:
   ```bash
   python main.py
   ```

4. (Optional) Train the PPO RL controller (`weights/ppo_drone.zip`):
   ```bash
   python train_rl.py --timesteps 200000
   ```
   Then click **Load RL Weights** in the dashboard sidebar (or restart `main.py`).

## Interactive Controls

- **Move Pins**: Left-click to move the **Goal Pin**, Right-click to move the **Launch Pad** (instant A\* replan).
- **Inject Gust**: Click-and-drag anywhere on the map to spawn a swirling storm gust mid-flight and watch A\* + RL reroute live.
- **Draw Wall**: Click-and-drag to toggle No-Fly obstacle cells.
- **Controller Modes**: Switch live between `Pure A* (No Wind)`, `Predictive A* Only`, and `Predictive A* + RL`.
