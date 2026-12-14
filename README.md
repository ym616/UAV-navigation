# 2D Gust-Aware Drone Battery Planner

AI policy: I used Google Antigravity (Hydrogen 4) to help me with ALL of the Pygame codebase and background with the physics.
I modified RL (deep learning) from a youtube video I found online: https://www.youtube.com/watch?v=Aut32pR5PQA
I modified A* from another YT video: https://www.youtube.com/watch?v=m8u533opxpM



A 2D drone trajectory planner and flight simulator that combines **energy-weighted A\***, a **PyTorch spatiotemporal wind predictor**, and **PPO reinforcement learning** inside an interactive Pygame dashboard.

The idea is simple: instead of flying the shortest geometric line straight into a headwind or storm gust, the drone forecasts where the wind is moving, plans a route that minimizes battery burn, and uses a local controller to ride tailwinds and cancel crosswind drag.

## Project Layout

```text
drone-battery-planner/
├── main.py                      # Launches the Pygame dashboard
├── train_rl.py                  # CLI script to train the PPO policy
├── requirements.txt
├── weights/
│   ├── wind_predictor.pt        # Pretrained wind CNN weights
│   └── ppo_drone.zip            # Trained PPO policy weights
├── tests/
│   └── test_planner.py          # Unit & integration tests
└── src/
    ├── env/
    │   ├── physics.py           # Drag, thrust, and battery power equations
    │   ├── wind_sim.py          # 20x20 wind field (laminar flow + vortices + gusts)
    │   └── drone_env.py         # Gymnasium environment (no Pygame dependency)
    ├── models/
    │   └── wind_predictor.py    # Past-5 -> Next-3 wind CNN + fast CPU trainer
    ├── planners/
    │   └── astar.py             # 8-connected energy-weighted A* + path smoothing
    ├── rl/
    │   └── controller.py        # PPO + PD/wind-compensation controller
    └── ui/
        ├── dashboard.py         # 1280x800 split-screen simulation & telemetry UI
        └── theme.json           # Dark-mode pygame-gui styling
```

## Setup & Running

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Launch the app:**
   ```bash
   python main.py
   ```
   Pre-trained weights (`weights/wind_predictor.pt` and `weights/ppo_drone.zip`) are already included, so all three controller modes work out of the box.

3. **Optional — Re-train the wind predictor (< 5s on CPU):**
   ```bash
   python -m src.models.wind_predictor
   ```

4. **Optional — Re-train the PPO controller:**
   ```bash
   python train_rl.py --timesteps 200000
   ```

5. **Run the test suite:**
   ```bash
   python -m unittest discover -s tests -v
   ```

## How It Works

- **Wind Simulation & Prediction**: `WindField` models a `20x20` grid over an `880x800` world with baseline laminar flow, three moving sinusoidal vortices, and user-injected circular storm gusts. `WindPredictor` takes the last 5 wind snapshots (warm-started at `t = 0` and refreshed immediately when you inject a gust) and predicts the next 3 steps.
- **Energy-Weighted A\***: Rather than minimizing distance, `AStarPlanner` estimates the battery energy (`power * time`) along each edge using quadratic aerodynamic drag $\propto \|\vec{v}_{\text{drone}} - \vec{v}_{\text{wind}}\|^2$. Path smoothing prunes redundant grid zig-zags without cutting through obstacles or high-energy gusts, and a `4%` hysteresis threshold prevents route flip-flopping mid-flight.
- **Local Control (`DroneController`)**:
  - `Pure A* (No Wind)`: Ignores wind forecasts and drag feedforward.
  - `Predictive A* Only`: Uses a physics-based PD + quadratic drag/wind feedforward controller with tailwind coasting, thrust slew-rate limiting, and terminal braking near the goal.
  - `Predictive A* + RL`: Blends the trained `stable-baselines3` PPO policy with `PD+Wind` during cruise and switches to `PD+Wind` terminal braking near the target.

## Dashboard Controls

- **Mouse Tools**:
  - **Move Pins (`1`)**: Left-click to move the **Goal**, right-click to move the **Launch Pad** (triggers instant replan).
  - **Inject Gust (`2`)**: Click and drag anywhere to spawn a swirling storm gust mid-flight and watch the path reroute live.
  - **Draw Wall (`3`)**: Click and drag to toggle No-Fly obstacle cells.
  - **Clear Map**: Removes all walls and storm gusts.
- **Keyboard Shortcuts**: `Space` (Play/Pause), `R` (Reset), `S` (Step), `1` / `2` / `3` (switch mouse tools).
- **Live Sliders & Telemetry**: Adjust `Wind Multiplier (0.0x–2.5x)`, `Start Battery (20%–100%)`, and `Sim Speed (0.5x–3.0x)` while monitoring `Battery %`, `Power Draw (W)`, `Predictor MSE`, `Energy Used`, and a 150-frame rolling power sparkline. In predictive modes, a faint dashed gray line shows the `Pure A*` shortest path for comparison.
