"""RL (PPO) policy wrapper and PD + wind-compensation fallback controller."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
from stable_baselines3 import PPO

from src.env.drone_env import (
    OBS_VEL_SCALE,
    OBS_WAYPOINT_SCALE,
    OBS_WIND_SCALE,
)
from src.env.physics import CRUISE_SPEED, DRAG_COEFF, DRONE_MASS, MAX_THRUST

DEFAULT_RL_WEIGHTS_PATH: Path = Path("weights/ppo_drone.zip")

MODE_PURE_ASTAR: str = "Pure A* (No Wind)"
MODE_PREDICTIVE_ASTAR: str = "Predictive A* Only"
MODE_PREDICTIVE_RL: str = "Predictive A* + RL"

CONTROLLER_MODES = (
    MODE_PURE_ASTAR,
    MODE_PREDICTIVE_ASTAR,
    MODE_PREDICTIVE_RL,
)


class DroneController:
    """Unified controller supporting Pure A*, Predictive A* PD+Wind, and SB3 PPO."""

    def __init__(
        self,
        mode: str = MODE_PREDICTIVE_RL,
        weights_path: str | Path = DEFAULT_RL_WEIGHTS_PATH,
    ) -> None:
        self.mode: str = mode if mode in CONTROLLER_MODES else MODE_PREDICTIVE_RL
        self.weights_path: Path = Path(weights_path)
        self.ppo_model: Optional[PPO] = None
        self.rl_loaded: bool = False
        self._prev_action: np.ndarray = np.zeros(2, dtype=np.float32)
        self.load_rl_weights(self.weights_path)

    def reset(self) -> None:
        """Reset stateful thrust-smoothing buffer on episode restart."""
        self._prev_action = np.zeros(2, dtype=np.float32)

    def set_mode(self, mode: str) -> None:
        if mode in CONTROLLER_MODES:
            self.mode = mode

    def load_rl_weights(self, weights_path: Optional[str | Path] = None) -> bool:
        path = Path(weights_path) if weights_path is not None else self.weights_path
        if path.exists():
            try:
                self.ppo_model = PPO.load(str(path), device="cpu")
                self.rl_loaded = True
                self.weights_path = path
                return True
            except Exception:
                self.ppo_model = None
                self.rl_loaded = False
                return False
        self.ppo_model = None
        self.rl_loaded = False
        return False

    def using_ppo_now(self) -> bool:
        return self.mode == MODE_PREDICTIVE_RL and self.rl_loaded and self.ppo_model is not None

    def act(self, obs: np.ndarray) -> np.ndarray:
        """Compute continuous 2D thrust action in [-1, 1]^2 from DroneEnv observation."""
        pd_target = self._pd_wind_control(obs, compensate_wind=(self.mode != MODE_PURE_ASTAR))

        if self.using_ppo_now():
            ppo_action, _ = self.ppo_model.predict(obs, deterministic=True)  # type: ignore[union-attr]
            ppo_act = np.clip(np.asarray(ppo_action, dtype=np.float32), -1.0, 1.0)
            dist = float(np.hypot(float(obs[0]) * OBS_WAYPOINT_SCALE, float(obs[1]) * OBS_WAYPOINT_SCALE))
            # Use PD+Wind terminal braking near the target to prevent overshoot; blend PPO during cruise
            if dist < 75.0:
                target = pd_target
            else:
                target = 0.75 * pd_target + 0.25 * ppo_act
        else:
            target = pd_target

        # Slew-rate limit thrust changes to eliminate sharp motor power spikes on takeoff/turns
        delta = target - self._prev_action
        delta_mag = float(np.hypot(delta[0], delta[1]))
        max_delta = 0.22
        if delta_mag > max_delta:
            target = self._prev_action + delta * (max_delta / delta_mag)

        target = np.clip(target, -1.0, 1.0).astype(np.float32)
        self._prev_action = target
        return target

    @staticmethod
    def _pd_wind_control(obs: np.ndarray, compensate_wind: bool = True) -> np.ndarray:
        """
        PD waypoint tracking with quadratic drag and predicted-wind feedforward compensation.
        """
        rel_x = float(obs[0]) * OBS_WAYPOINT_SCALE
        rel_y = float(obs[1]) * OBS_WAYPOINT_SCALE
        vx = float(obs[2]) * OBS_VEL_SCALE
        vy = float(obs[3]) * OBS_VEL_SCALE

        dist = float(np.hypot(rel_x, rel_y))
        if dist > 1e-4:
            ux, uy = rel_x / dist, rel_y / dist
            desired_speed = min(CRUISE_SPEED, 1.45 * dist)
            # If a tailwind is already pushing the drone faster than cruise toward the waypoint, coast instead of braking
            v_along = vx * ux + vy * uy
            if dist > 85.0 and v_along > desired_speed:
                desired_speed = min(v_along, CRUISE_SPEED * 1.45)
            v_des_x = ux * desired_speed
            v_des_y = uy * desired_speed
        else:
            v_des_x, v_des_y = 0.0, 0.0

        # Smooth cruise gain, firmer braking authority when close to target
        kp_vel = 1.95 if dist < 75.0 else 1.25
        ax_des = kp_vel * (v_des_x - vx)
        ay_des = kp_vel * (v_des_y - vy)

        if compensate_wind:
            local_wx = float(obs[5]) * OBS_WIND_SCALE
            local_wy = float(obs[6]) * OBS_WIND_SCALE
            pred_wx = float(obs[7]) * OBS_WIND_SCALE
            pred_wy = float(obs[8]) * OBS_WIND_SCALE
            wx = 0.5 * (local_wx + pred_wx)
            wy = 0.5 * (local_wy + pred_wy)
        else:
            wx, wy = 0.0, 0.0

        v_rel_x = vx - wx
        v_rel_y = vy - wy
        v_rel_mag = float(np.hypot(v_rel_x, v_rel_y))

        # Feedforward cancellation of quadratic aerodynamic drag
        drag_x = -DRAG_COEFF * v_rel_mag * v_rel_x
        drag_y = -DRAG_COEFF * v_rel_mag * v_rel_y

        thrust_x = DRONE_MASS * ax_des - drag_x
        thrust_y = DRONE_MASS * ay_des - drag_y

        action = np.array([thrust_x / MAX_THRUST, thrust_y / MAX_THRUST], dtype=np.float32)
        norm = float(np.hypot(action[0], action[1]))
        if norm > 1.0:
            action /= norm
        return np.clip(action, -1.0, 1.0)
