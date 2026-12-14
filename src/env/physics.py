"""Shared physics constants and aerodynamic/battery energy helpers (Pygame-free)."""

from __future__ import annotations

from typing import Tuple

import numpy as np

# Tuned to the redesigned Duke CPSL Holybro X500 V2 X4:
# 3112 motors, 60A AIO ESCs, internal Pixhawk 6X, top-mounted Intel NUC, TI mm-wave radar
DRONE_MASS: float = 2.2
MAX_THRUST: float = 340.0
DRAG_COEFF: float = 0.0062

P_HOVER: float = 180.0
K_THRUST_POWER: float = 1.10
K_QUAD_POWER: float = 0.0038

BATTERY_CAPACITY_J: float = 9500.0
CRUISE_SPEED: float = 125.0
SIM_DT: float = 0.1
GOAL_RADIUS: float = 22.0


def compute_power_watts(thrust_magnitude: float) -> float:
    """Instantaneous electrical power draw (Watts) from thrust magnitude."""
    t = float(max(0.0, thrust_magnitude))
    return P_HOVER + K_THRUST_POWER * t + K_QUAD_POWER * (t * t)


def estimate_edge_energy(
    dx: float,
    dy: float,
    wind_x: float,
    wind_y: float,
    cruise_speed: float = CRUISE_SPEED,
) -> Tuple[float, float]:
    """
    Estimate battery energy burn (Joules) and traversal time (s) for a segment (dx, dy)
    under wind vector (wind_x, wind_y), accounting for quadratic aerodynamic drag.
    """
    dist = float(np.hypot(dx, dy))
    if dist < 1e-6:
        return 0.0, 0.0

    ux = dx / dist
    uy = dy / dist
    v_gx = cruise_speed * ux
    v_gy = cruise_speed * uy

    # Relative airspeed v_air = v_ground - v_wind
    v_ax = v_gx - wind_x
    v_ay = v_gy - wind_y
    v_air_mag = float(np.hypot(v_ax, v_ay))

    # Required thrust to balance quadratic drag: F_thrust = k_drag * ||v_air|| * v_air
    thrust_mag = DRAG_COEFF * (v_air_mag * v_air_mag)

    # Check thrust saturation under severe headwinds/gusts
    usable_thrust = MAX_THRUST * 0.92
    if thrust_mag > usable_thrust:
        scale = float(np.sqrt(usable_thrust / max(thrust_mag, 1e-6)))
        effective_speed = max(25.0, cruise_speed * scale)
        thrust_mag = MAX_THRUST
    else:
        # Slight tailwind groundspeed boost capped cleanly
        tailwind_dot = wind_x * ux + wind_y * uy
        effective_speed = float(np.clip(cruise_speed + 0.15 * max(0.0, tailwind_dot), cruise_speed, cruise_speed * 1.25))

    edge_time = dist / effective_speed
    power_w = compute_power_watts(thrust_mag)
    return power_w * edge_time, edge_time
