"""2D spatiotemporal wind field simulation over an 880x800 world with a 20x20 grid."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np

WORLD_WIDTH: float = 880.0
WORLD_HEIGHT: float = 800.0
GRID_COLS: int = 20
GRID_ROWS: int = 20
CELL_WIDTH: float = WORLD_WIDTH / GRID_COLS  # 44.0
CELL_HEIGHT: float = WORLD_HEIGHT / GRID_ROWS  # 40.0


@dataclass
class Vortex:
    """Moving sinusoidal vortex in the 2D wind field."""

    base_x: float
    base_y: float
    amp_x: float
    amp_y: float
    freq_x: float
    freq_y: float
    phase_x: float
    phase_y: float
    strength: float
    sigma: float
    spin: float  # +1.0 for CCW, -1.0 for CW

    def center_at(self, t: float) -> Tuple[float, float]:
        cx = self.base_x + self.amp_x * np.sin(self.freq_x * t + self.phase_x)
        cy = self.base_y + self.amp_y * np.cos(self.freq_y * t + self.phase_y)
        return float(cx), float(cy)


@dataclass
class StormGust:
    """User-injected circular storm gust with swirl and optional directional jet."""

    x: float
    y: float
    radius: float = 85.0
    strength: float = 155.0
    dir_x: float = 0.0
    dir_y: float = 0.0
    spin: float = 1.0
    age: float = 0.0
    ttl: Optional[float] = None  # None means persistent until cleared


class WindField:
    """2D spatiotemporal wind field combining laminar flow, sinusoidal vortices, and storm gusts."""

    def __init__(
        self,
        wind_multiplier: float = 1.0,
        seed: Optional[int] = None,
    ) -> None:
        self.wind_multiplier: float = float(wind_multiplier)
        self.time: float = 0.0
        self.rng = np.random.default_rng(seed)

        # Precompute 20x20 grid cell center coordinates: shape (20, 20)
        xs = (np.arange(GRID_COLS, dtype=np.float32) + 0.5) * CELL_WIDTH
        ys = (np.arange(GRID_ROWS, dtype=np.float32) + 0.5) * CELL_HEIGHT
        self._grid_x, self._grid_y = np.meshgrid(xs, ys)  # (rows=20, cols=20)

        self.base_flow = np.array([28.0, -6.0], dtype=np.float32)
        self.vortices: List[Vortex] = []
        self.gusts: List[StormGust] = []
        self._init_default_vortices()

    def _init_default_vortices(self, randomize_phase: bool = False) -> None:
        p = (
            self.rng.uniform(0.0, 2.0 * np.pi, size=6)
            if randomize_phase
            else np.array([0.2, 1.1, 2.3, 0.7, 3.8, 1.9], dtype=np.float64)
        )
        self.vortices = [
            Vortex(
                base_x=290.0,
                base_y=260.0,
                amp_x=130.0,
                amp_y=110.0,
                freq_x=0.32,
                freq_y=0.25,
                phase_x=float(p[0]),
                phase_y=float(p[1]),
                strength=92.0,
                sigma=115.0,
                spin=1.0,
            ),
            Vortex(
                base_x=560.0,
                base_y=490.0,
                amp_x=150.0,
                amp_y=125.0,
                freq_x=0.27,
                freq_y=0.35,
                phase_x=float(p[2]),
                phase_y=float(p[3]),
                strength=105.0,
                sigma=125.0,
                spin=-1.0,
            ),
            Vortex(
                base_x=440.0,
                base_y=210.0,
                amp_x=180.0,
                amp_y=90.0,
                freq_x=0.21,
                freq_y=0.31,
                phase_x=float(p[4]),
                phase_y=float(p[5]),
                strength=80.0,
                sigma=105.0,
                spin=1.0,
            ),
        ]

    def reset(self, seed: Optional[int] = None, keep_gusts: bool = False, randomize_phase: bool = False) -> None:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.time = 0.0
        self._init_default_vortices(randomize_phase=randomize_phase)
        if not keep_gusts:
            self.gusts.clear()

    def set_multiplier(self, multiplier: float) -> None:
        self.wind_multiplier = float(np.clip(multiplier, 0.0, 2.5))

    def step(self, dt: float) -> None:
        self.time += float(dt)
        if self.gusts:
            remaining: List[StormGust] = []
            for gust in self.gusts:
                gust.age += float(dt)
                if gust.ttl is None or gust.age < gust.ttl:
                    remaining.append(gust)
            self.gusts = remaining

    def add_gust(
        self,
        x: float,
        y: float,
        radius: float = 85.0,
        strength: float = 155.0,
        dir_x: float = 0.0,
        dir_y: float = 0.0,
        spin: float = 1.0,
        ttl: Optional[float] = None,
    ) -> StormGust:
        """Spawn a user-injected circular storm gust."""
        norm = float(np.hypot(dir_x, dir_y))
        if norm > 1e-6:
            ux, uy = dir_x / norm, dir_y / norm
        else:
            ux, uy = 0.0, 0.0
        gust = StormGust(
            x=float(np.clip(x, 0.0, WORLD_WIDTH)),
            y=float(np.clip(y, 0.0, WORLD_HEIGHT)),
            radius=float(np.clip(radius, 45.0, 220.0)),
            strength=float(strength),
            dir_x=float(ux),
            dir_y=float(uy),
            spin=float(spin),
            age=0.0,
            ttl=ttl,
        )
        self.gusts.append(gust)
        return gust

    def clear_gusts(self) -> None:
        self.gusts.clear()

    def _evaluate_field(
        self,
        x: np.ndarray | float,
        y: np.ndarray | float,
        t: float,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Evaluate (wx, wy) at arbitrary scalar or array coordinates (x, y) at time t."""
        x_arr = np.asarray(x, dtype=np.float32)
        y_arr = np.asarray(y, dtype=np.float32)

        # Baseline laminar flow + gentle large-scale wave
        wx = np.full_like(x_arr, self.base_flow[0], dtype=np.float32)
        wy = np.full_like(y_arr, self.base_flow[1], dtype=np.float32)
        wx = wx + 10.0 * np.sin(y_arr / 170.0 + 0.35 * t)
        wy = wy + 7.0 * np.cos(x_arr / 210.0 - 0.25 * t)

        # Moving sinusoidal vortices
        for v in self.vortices:
            cx, cy = v.center_at(t)
            dx = x_arr - cx
            dy = y_arr - cy
            r2 = dx * dx + dy * dy
            sigma2 = v.sigma * v.sigma
            # Smooth Lamb-Oseen-like radial envelope peaking away from center
            envelope = np.exp(-r2 / (2.0 * sigma2))
            scale = v.strength * v.spin * envelope / (v.sigma * 0.55)
            # Tangential vector (-dy, dx)
            wx = wx - scale * dy
            wy = wy + scale * dx

        # User-injected circular storm gusts
        for g in self.gusts:
            # Skip if future time_offset exceeds ttl
            if g.ttl is not None and (g.age + (t - self.time)) > g.ttl:
                continue
            dx = x_arr - g.x
            dy = y_arr - g.y
            r2 = dx * dx + dy * dy
            rad = max(g.radius, 1.0)
            # Gaussian core inside gust radius
            sigma = rad * 0.52
            env = np.exp(-r2 / (2.0 * sigma * sigma))
            # Pulsing modulation for dynamic storm feel
            pulse = 1.0 + 0.12 * np.sin(3.5 * t + g.age)
            swirl_scale = (g.strength * 0.85) * g.spin * pulse * env / max(sigma, 1.0)
            wx = wx - swirl_scale * dy + (g.strength * 0.65) * g.dir_x * env * pulse
            wy = wy + swirl_scale * dx + (g.strength * 0.65) * g.dir_y * env * pulse

        wx = wx * self.wind_multiplier
        wy = wy * self.wind_multiplier
        return wx, wy

    def sample_wind(self, x: float, y: float, time_offset: float = 0.0) -> np.ndarray:
        """Sample wind vector (wx, wy) in px/s at world coordinate (x, y)."""
        wx, wy = self._evaluate_field(float(x), float(y), self.time + float(time_offset))
        return np.array([float(wx), float(wy)], dtype=np.float32)

    def get_grid_snapshot(self, time_offset: float = 0.0) -> np.ndarray:
        """Return (20, 20, 2) float32 wind grid at cell centers."""
        wx, wy = self._evaluate_field(self._grid_x, self._grid_y, self.time + float(time_offset))
        return np.stack([wx, wy], axis=-1).astype(np.float32)

    def get_grid_centers(self) -> Tuple[np.ndarray, np.ndarray]:
        """Return (grid_x, grid_y) arrays of shape (20, 20) in world coordinates."""
        return self._grid_x, self._grid_y
