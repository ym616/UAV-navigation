"""Gymnasium environment for 2D gust-aware drone flight and battery planning (Pygame-free)."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from src.env.physics import (
    BATTERY_CAPACITY_J,
    DRAG_COEFF,
    DRONE_MASS,
    GOAL_RADIUS,
    MAX_THRUST,
    SIM_DT,
    compute_power_watts,
)
from src.env.wind_sim import (
    CELL_HEIGHT,
    CELL_WIDTH,
    GRID_COLS,
    GRID_ROWS,
    WORLD_HEIGHT,
    WORLD_WIDTH,
    WindField,
)
from src.models.wind_predictor import HISTORY_STEPS, SNAPSHOT_DT, WindPredictor
from src.planners.astar import AStarPlanner, WorldPoint, world_to_cell

# Observation normalization constants shared between DroneEnv and controllers
OBS_WAYPOINT_SCALE: float = 200.0
OBS_VEL_SCALE: float = 250.0
OBS_BATTERY_SCALE: float = 100.0
OBS_WIND_SCALE: float = 150.0


class DroneEnv(gym.Env):
    """
    2D point-mass drone environment with spatiotemporal wind, quadratic drag,
    static no-fly obstacle cells, battery SoC dynamics, and A* waypoint guidance.

    Observation space (9-dim float32, normalized):
        [rel_waypoint_x, rel_waypoint_y, vx, vy, battery_soc,
         local_wind_x, local_wind_y, pred_wind_x, pred_wind_y]

    Action space (2-dim float32):
        Continuous 2D thrust command in [-1, 1]^2.
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        wind_field: Optional[WindField] = None,
        wind_predictor: Optional[WindPredictor] = None,
        planner: Optional[AStarPlanner] = None,
        start_battery: float = 100.0,
        max_steps: int = 500,
        randomize_on_reset: bool = False,
        pure_astar: bool = False,
        auto_replan_interval: int = 8,
    ) -> None:
        super().__init__()
        self.wind_field = wind_field if wind_field is not None else WindField()
        self.wind_predictor = wind_predictor if wind_predictor is not None else WindPredictor()
        self.planner = planner if planner is not None else AStarPlanner()

        self.start_battery = float(np.clip(start_battery, 20.0, 100.0))
        self.max_steps = int(max_steps)
        self.randomize_on_reset = bool(randomize_on_reset)
        self.pure_astar = bool(pure_astar)
        self.auto_replan_interval = int(max(1, auto_replan_interval))
        self.snapshot_interval = max(1, int(round(SNAPSHOT_DT / SIM_DT)))

        self.observation_space = spaces.Box(
            low=-10.0,
            high=10.0,
            shape=(9,),
            dtype=np.float32,
        )
        self.action_space = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(2,),
            dtype=np.float32,
        )

        self.obstacles = np.zeros((GRID_ROWS, GRID_COLS), dtype=bool)
        self.start_pos: WorldPoint = (88.0, 400.0)
        self.goal_pos: WorldPoint = (792.0, 400.0)

        # Dynamic state
        self.x: float = self.start_pos[0]
        self.y: float = self.start_pos[1]
        self.vx: float = 0.0
        self.vy: float = 0.0
        self.battery_soc: float = self.start_battery
        self.energy_used_j: float = 0.0
        self.last_power_w: float = 0.0
        self.last_thrust: np.ndarray = np.zeros(2, dtype=np.float32)

        self.step_count: int = 0
        self.status: str = "running"  # running | goal_reached | battery_empty | collision | timeout
        self.waypoints: List[WorldPoint] = [self.goal_pos]
        self.waypoint_idx: int = 0
        self.predicted_winds: Optional[np.ndarray] = None
        self.trail: List[WorldPoint] = []

        self._init_default_obstacles()
        self.reset()

    def _init_default_obstacles(self) -> None:
        """Place a clean initial obstacle layout that showcases wind-aware routing."""
        self.obstacles.fill(False)
        # Two staggered vertical no-fly barriers leaving top, middle, and bottom corridors
        for r in range(5, 11):
            self.obstacles[r, 7] = True
        for r in range(9, 15):
            self.obstacles[r, 12] = True

    def set_start_battery(self, battery_pct: float) -> None:
        self.start_battery = float(np.clip(battery_pct, 20.0, 100.0))

    def set_pure_astar(self, pure_astar: bool) -> None:
        if self.pure_astar != bool(pure_astar):
            self.pure_astar = bool(pure_astar)
            self.replan()

    def set_start_pos(self, x: float, y: float, reset_drone_to_start: bool = False) -> bool:
        col, row = world_to_cell(x, y)
        if self.obstacles[row, col]:
            return False
        self.start_pos = (float(np.clip(x, 12.0, WORLD_WIDTH - 12.0)), float(np.clip(y, 12.0, WORLD_HEIGHT - 12.0)))
        if reset_drone_to_start:
            self.x, self.y = self.start_pos
            self.vx, self.vy = 0.0, 0.0
            self.trail = [self.start_pos]
        self.replan()
        return True

    def set_goal_pos(self, x: float, y: float) -> bool:
        col, row = world_to_cell(x, y)
        if self.obstacles[row, col]:
            return False
        self.goal_pos = (float(np.clip(x, 12.0, WORLD_WIDTH - 12.0)), float(np.clip(y, 12.0, WORLD_HEIGHT - 12.0)))
        if self.status == "goal_reached":
            self.status = "running"
        self.replan()
        return True

    def set_obstacle_cell(self, col: int, row: int, blocked: bool) -> None:
        if not (0 <= col < GRID_COLS and 0 <= row < GRID_ROWS):
            return
        # Protect start, goal, and current drone cell
        sc, sr = world_to_cell(*self.start_pos)
        gc, gr = world_to_cell(*self.goal_pos)
        dc, dr = world_to_cell(self.x, self.y)
        if blocked and ((col, row) == (sc, sr) or (col, row) == (gc, gr) or (col, row) == (dc, dr)):
            return
        self.obstacles[row, col] = bool(blocked)

    def clear_map(self) -> None:
        self.obstacles.fill(False)
        self.wind_field.clear_gusts()
        self._update_wind_prediction(force_reset=True)
        self.replan()

    def _update_wind_prediction(self, force_reset: bool = False) -> None:
        if force_reset:
            snapshots = [
                self.wind_field.get_grid_snapshot(
                    time_offset=-(HISTORY_STEPS - 1 - k) * SNAPSHOT_DT
                )
                for k in range(HISTORY_STEPS)
            ]
            self.predicted_winds = self.wind_predictor.warm_start_history(snapshots)
        else:
            snap = self.wind_field.get_grid_snapshot()
            self.predicted_winds = self.wind_predictor.push_snapshot(snap)

    def replan(self, force: bool = True) -> List[WorldPoint]:
        """Recompute A* waypoints from current drone position to goal_pos with optional hysteresis."""
        pred = None if self.pure_astar else self.predicted_winds
        cur_rem = self.waypoints[self.waypoint_idx :] if self.waypoints else []

        new_waypoints = self.planner.plan(
            start_pos=(self.x, self.y),
            goal_pos=self.goal_pos,
            obstacles=self.obstacles,
            predicted_winds=pred,
            pure_astar=self.pure_astar,
        )
        new_energy = self.planner.last_estimated_energy_j

        if not force and cur_rem:
            cur_energy = self.planner.estimate_remaining_energy(
                pos=(self.x, self.y),
                waypoints=cur_rem,
                obstacles=self.obstacles,
                predicted_winds=pred,
                pure_astar=self.pure_astar,
            )
            # Keep current obstacle-free path unless the new route saves >= 4% energy
            if cur_energy is not None and new_energy >= 0.96 * cur_energy:
                self.planner.last_estimated_energy_j = cur_energy
                self._advance_waypoint_if_reached()
                return self.waypoints

        self.waypoints = new_waypoints
        self.waypoint_idx = 0
        self._advance_waypoint_if_reached()
        return self.waypoints

    def _advance_waypoint_if_reached(self) -> bool:
        advanced = False
        while self.waypoint_idx < len(self.waypoints) - 1:
            wx, wy = self.waypoints[self.waypoint_idx]
            if np.hypot(wx - self.x, wy - self.y) < 36.0:
                self.waypoint_idx += 1
                advanced = True
            else:
                break
        return advanced

    def get_active_waypoint(self) -> WorldPoint:
        if not self.waypoints:
            return self.goal_pos
        idx = min(self.waypoint_idx, len(self.waypoints) - 1)
        return self.waypoints[idx]

    def sample_predicted_wind_at(self, x: float, y: float, step_idx: int = 0) -> np.ndarray:
        """Lookup predicted wind vector (wx, wy) at world position (x, y) for forecast step_idx."""
        if self.predicted_winds is None:
            return self.wind_field.sample_wind(x, y)
        col, row = world_to_cell(x, y)
        s = int(np.clip(step_idx, 0, self.predicted_winds.shape[0] - 1))
        return self.predicted_winds[s, row, col].astype(np.float32)

    def get_local_and_predicted_wind(self) -> Tuple[np.ndarray, np.ndarray]:
        local_w = self.wind_field.sample_wind(self.x, self.y)
        pred_w = self.sample_predicted_wind_at(self.x, self.y, step_idx=0)
        return local_w, pred_w

    def get_raw_state(self) -> Dict[str, Any]:
        """Return unnormalized state dictionary for controllers and UI."""
        wp_x, wp_y = self.get_active_waypoint()
        local_w, pred_w = self.get_local_and_predicted_wind()
        return {
            "x": self.x,
            "y": self.y,
            "vx": self.vx,
            "vy": self.vy,
            "waypoint_x": wp_x,
            "waypoint_y": wp_y,
            "rel_waypoint_x": wp_x - self.x,
            "rel_waypoint_y": wp_y - self.y,
            "goal_x": self.goal_pos[0],
            "goal_y": self.goal_pos[1],
            "battery_soc": self.battery_soc,
            "local_wind_x": float(local_w[0]),
            "local_wind_y": float(local_w[1]),
            "pred_wind_x": float(pred_w[0]),
            "pred_wind_y": float(pred_w[1]),
        }

    def _get_obs(self) -> np.ndarray:
        s = self.get_raw_state()
        obs = np.array(
            [
                s["rel_waypoint_x"] / OBS_WAYPOINT_SCALE,
                s["rel_waypoint_y"] / OBS_WAYPOINT_SCALE,
                s["vx"] / OBS_VEL_SCALE,
                s["vy"] / OBS_VEL_SCALE,
                s["battery_soc"] / OBS_BATTERY_SCALE,
                s["local_wind_x"] / OBS_WIND_SCALE,
                s["local_wind_y"] / OBS_WIND_SCALE,
                s["pred_wind_x"] / OBS_WIND_SCALE,
                s["pred_wind_y"] / OBS_WIND_SCALE,
            ],
            dtype=np.float32,
        )
        return obs

    def _randomize_scenario(self, rng: np.random.Generator) -> None:
        self.wind_field.set_multiplier(float(rng.uniform(0.5, 2.2)))
        self.wind_field.reset(seed=int(rng.integers(0, 100000)), keep_gusts=False, randomize_phase=True)

        self.obstacles.fill(False)
        num_bars = int(rng.integers(1, 5))
        for _ in range(num_bars):
            c = int(rng.integers(3, GRID_COLS - 3))
            r_start = int(rng.integers(1, GRID_ROWS - 6))
            length = int(rng.integers(3, 7))
            for r in range(r_start, min(GRID_ROWS - 1, r_start + length)):
                self.obstacles[r, c] = True

        # Randomize start and goal on opposite halves on free cells
        for _ in range(50):
            sx = float(rng.uniform(60.0, 260.0))
            sy = float(rng.uniform(80.0, WORLD_HEIGHT - 80.0))
            sc, sr = world_to_cell(sx, sy)
            if not self.obstacles[sr, sc]:
                self.start_pos = (sx, sy)
                break

        for _ in range(50):
            gx = float(rng.uniform(620.0, WORLD_WIDTH - 60.0))
            gy = float(rng.uniform(80.0, WORLD_HEIGHT - 80.0))
            gc, gr = world_to_cell(gx, gy)
            if not self.obstacles[gr, gc]:
                self.goal_pos = (gx, gy)
                break

        # Optional random storm gusts
        if rng.random() < 0.7:
            for _ in range(int(rng.integers(1, 3))):
                self.wind_field.add_gust(
                    x=float(rng.uniform(220.0, 660.0)),
                    y=float(rng.uniform(120.0, WORLD_HEIGHT - 120.0)),
                    radius=float(rng.uniform(70.0, 120.0)),
                    strength=float(rng.uniform(120.0, 185.0)),
                    dir_x=float(rng.uniform(-1.0, 1.0)),
                    dir_y=float(rng.uniform(-1.0, 1.0)),
                    spin=1.0 if rng.random() < 0.5 else -1.0,
                )

        self.start_battery = float(rng.uniform(55.0, 100.0))

    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        super().reset(seed=seed)

        if self.randomize_on_reset:
            self._randomize_scenario(self.np_random)
        else:
            # Keep current obstacles, start_pos, goal_pos, wind multiplier, and optionally gusts
            keep_gusts = bool(options.get("keep_gusts", True)) if options else True
            self.wind_field.reset(keep_gusts=keep_gusts, randomize_phase=False)

        self.x, self.y = self.start_pos
        self.vx = 0.0
        self.vy = 0.0
        self.battery_soc = self.start_battery
        self.energy_used_j = 0.0
        self.last_power_w = 0.0
        self.last_thrust = np.zeros(2, dtype=np.float32)
        self.step_count = 0
        self.status = "running"
        self.trail = [(self.x, self.y)]

        self._update_wind_prediction(force_reset=True)
        self.replan()

        return self._get_obs(), self.get_telemetry()

    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        if self.status != "running":
            return self._get_obs(), 0.0, True, False, self.get_telemetry()

        act = np.asarray(action, dtype=np.float32).reshape(2)
        # Clip each thrust component to [-1, 1]^2
        act = np.clip(act, -1.0, 1.0)
        # Also cap thrust vector magnitude at MAX_THRUST for circular thrust envelope
        act_norm = float(np.hypot(act[0], act[1]))
        if act_norm > 1.0:
            act = act / act_norm

        thrust_vec = act * MAX_THRUST
        thrust_mag = float(np.hypot(thrust_vec[0], thrust_vec[1]))
        self.last_thrust = thrust_vec.astype(np.float32)

        wp_x, wp_y = self.get_active_waypoint()
        prev_dist_wp = float(np.hypot(wp_x - self.x, wp_y - self.y))

        # Sample wind at drone position
        wind_vec = self.wind_field.sample_wind(self.x, self.y)
        v_rel_x = self.vx - float(wind_vec[0])
        v_rel_y = self.vy - float(wind_vec[1])
        v_rel_mag = float(np.hypot(v_rel_x, v_rel_y))

        # Quadratic aerodynamic drag proportional to ||v_drone - v_wind||^2
        drag_x = -DRAG_COEFF * v_rel_mag * v_rel_x
        drag_y = -DRAG_COEFF * v_rel_mag * v_rel_y

        ax = (float(thrust_vec[0]) + drag_x) / DRONE_MASS
        ay = (float(thrust_vec[1]) + drag_y) / DRONE_MASS

        self.vx += ax * SIM_DT
        self.vy += ay * SIM_DT
        self.x += self.vx * SIM_DT
        self.y += self.vy * SIM_DT

        # Soft world-boundary clamping so drone stays inside the 880x800 arena
        if self.x < 10.0:
            self.x = 10.0
            self.vx = max(0.0, self.vx)
        elif self.x > WORLD_WIDTH - 10.0:
            self.x = WORLD_WIDTH - 10.0
            self.vx = min(0.0, self.vx)

        if self.y < 10.0:
            self.y = 10.0
            self.vy = max(0.0, self.vy)
        elif self.y > WORLD_HEIGHT - 10.0:
            self.y = WORLD_HEIGHT - 10.0
            self.vy = min(0.0, self.vy)

        self.trail.append((self.x, self.y))
        if len(self.trail) > 400:
            self.trail.pop(0)

        # Electrical power & battery consumption
        power_w = compute_power_watts(thrust_mag)
        step_energy_j = power_w * SIM_DT
        step_soc_pct = 100.0 * (step_energy_j / BATTERY_CAPACITY_J)
        self.last_power_w = power_w
        self.energy_used_j += step_energy_j
        self.battery_soc = max(0.0, self.battery_soc - step_soc_pct)

        # Advance wind simulation and update predictor / A* periodically
        self.wind_field.step(SIM_DT)
        self.step_count += 1

        if self.step_count % self.snapshot_interval == 0:
            self._update_wind_prediction(force_reset=False)
        if self.step_count % self.auto_replan_interval == 0:
            self.replan(force=False)

        # Progress toward the active waypoint (measured before advancing index)
        new_dist_wp = float(np.hypot(wp_x - self.x, wp_y - self.y))
        progress = prev_dist_wp - new_dist_wp
        reward = 0.08 * progress - 0.25 * step_soc_pct - 0.02

        if self._advance_waypoint_if_reached():
            reward += 0.5

        # Check terminal conditions
        terminated = False
        truncated = False

        col, row = world_to_cell(self.x, self.y)
        dist_goal = float(np.hypot(self.goal_pos[0] - self.x, self.goal_pos[1] - self.y))

        if dist_goal <= GOAL_RADIUS:
            self.status = "goal_reached"
            reward += 100.0
            terminated = True
        elif self.obstacles[row, col]:
            self.status = "collision"
            reward -= 100.0
            terminated = True
        elif self.battery_soc <= 0.0:
            self.status = "battery_empty"
            reward -= 100.0
            terminated = True
        elif self.step_count >= self.max_steps:
            self.status = "timeout"
            truncated = True

        return self._get_obs(), float(reward), terminated, truncated, self.get_telemetry()

    def get_telemetry(self) -> Dict[str, Any]:
        wind_here = self.wind_field.sample_wind(self.x, self.y)
        return {
            "battery_soc": self.battery_soc,
            "power_w": self.last_power_w,
            "energy_used_j": self.energy_used_j,
            "energy_used_pct": max(0.0, self.start_battery - self.battery_soc),
            "predictor_mse": self.wind_predictor.last_mse,
            "status": self.status,
            "step_count": self.step_count,
            "speed": float(np.hypot(self.vx, self.vy)),
            "wind_speed": float(np.hypot(wind_here[0], wind_here[1])),
            "planned_energy_j": self.planner.last_estimated_energy_j,
        }
