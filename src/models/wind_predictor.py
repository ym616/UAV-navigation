"""Lightweight PyTorch spatiotemporal wind predictor (1D-CNN + 2D-CNN)."""

from __future__ import annotations

import os
import time
from collections import deque
from pathlib import Path
from typing import Deque, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

from src.env.wind_sim import GRID_COLS, GRID_ROWS, WindField

HISTORY_STEPS: int = 5
PRED_STEPS: int = 3
SNAPSHOT_DT: float = 0.4  # seconds between consecutive wind grid snapshots
WIND_NORM_SCALE: float = 150.0
DEFAULT_WEIGHTS_PATH: Path = Path("weights/wind_predictor.pt")


class WindPredictorNet(nn.Module):
    """Lightweight spatiotemporal CNN predicting next 3 wind grids from past 5."""

    def __init__(
        self,
        history_steps: int = HISTORY_STEPS,
        pred_steps: int = PRED_STEPS,
        hidden_channels: int = 16,
    ) -> None:
        super().__init__()
        self.history_steps = history_steps
        self.pred_steps = pred_steps

        in_channels = history_steps * 2
        out_channels = pred_steps * 2
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, hidden_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_channels, hidden_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_channels, out_channels, kernel_size=3, padding=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Tensor of shape (B, 5, 20, 20, 2), normalized wind grids.
        Returns:
            Tensor of shape (B, 3, 20, 20, 2), predicted future wind grids.
        """
        b, t, h, w, c = x.shape
        last_frame = x[:, -1:, :, :, :]  # (B, 1, H, W, 2)

        # Stack (T, C) -> (T*C) channels for fast spatiotemporal 2D convolution
        x_flat = x.permute(0, 1, 4, 2, 3).contiguous().view(b, t * c, h, w)
        delta = self.net(x_flat)  # (B, 3*2, H, W)
        delta = delta.view(b, self.pred_steps, 2, h, w).permute(0, 1, 3, 4, 2).contiguous()

        # Residual forecast relative to most recent observed snapshot
        return last_frame + delta


def generate_synthetic_wind_dataset(
    num_sequences: int = 24,
    frames_per_seq: int = 45,
    dt: float = SNAPSHOT_DT,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """Generate (X, Y) training arrays from randomized WindField rollouts."""
    rng = np.random.default_rng(seed)
    x_list = []
    y_list = []

    total_needed = HISTORY_STEPS + PRED_STEPS
    for seq_idx in range(num_sequences):
        mult = float(rng.uniform(0.5, 2.0))
        wf = WindField(wind_multiplier=mult, seed=int(seed + seq_idx * 17))
        wf.reset(seed=int(seed + seq_idx * 17), randomize_phase=True)

        # Add 0 to 2 random storm gusts in half the sequences
        if rng.random() < 0.6:
            n_gusts = int(rng.integers(1, 3))
            for _ in range(n_gusts):
                wf.add_gust(
                    x=float(rng.uniform(100.0, 780.0)),
                    y=float(rng.uniform(100.0, 700.0)),
                    radius=float(rng.uniform(65.0, 130.0)),
                    strength=float(rng.uniform(110.0, 180.0)),
                    dir_x=float(rng.uniform(-1.0, 1.0)),
                    dir_y=float(rng.uniform(-1.0, 1.0)),
                    spin=1.0 if rng.random() < 0.5 else -1.0,
                )

        frames = np.empty((frames_per_seq, GRID_ROWS, GRID_COLS, 2), dtype=np.float32)
        for f in range(frames_per_seq):
            frames[f] = wf.get_grid_snapshot()
            wf.step(dt)

        for start in range(frames_per_seq - total_needed + 1):
            x_list.append(frames[start : start + HISTORY_STEPS])
            y_list.append(frames[start + HISTORY_STEPS : start + total_needed])

    x_arr = np.asarray(x_list, dtype=np.float32) / WIND_NORM_SCALE
    y_arr = np.asarray(y_list, dtype=np.float32) / WIND_NORM_SCALE
    return x_arr, y_arr


def train_predictor(
    steps: int = 3000,
    save_path: str | Path = DEFAULT_WEIGHTS_PATH,
    batch_size: int = 8,
    lr: float = 1.5e-3,
    seed: int = 42,
    verbose: bool = True,
) -> float:
    """
    Fast synthetic data generation + CPU training of WindPredictorNet.
    Completes in under 15 seconds on CPU and saves weights to save_path.
    Returns final training MSE in (px/s)^2.
    """
    t0 = time.perf_counter()
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    x_np, y_np = generate_synthetic_wind_dataset(
        num_sequences=24,
        frames_per_seq=45,
        dt=SNAPSHOT_DT,
        seed=seed,
    )
    x_tensor = torch.from_numpy(x_np)
    y_tensor = torch.from_numpy(y_np)
    num_samples = x_tensor.shape[0]

    device = torch.device("cpu")
    model = WindPredictorNet().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()

    model.train()
    ema_loss = 0.0
    for step_idx in range(1, steps + 1):
        idx = rng.integers(0, num_samples, size=batch_size)
        xb = x_tensor[idx]
        yb = y_tensor[idx]

        optimizer.zero_grad(set_to_none=True)
        pred = model(xb)
        loss = loss_fn(pred, yb)
        loss.backward()
        optimizer.step()

        loss_val = float(loss.item())
        ema_loss = loss_val if step_idx == 1 else 0.95 * ema_loss + 0.05 * loss_val

    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "history_steps": HISTORY_STEPS,
            "pred_steps": PRED_STEPS,
            "snapshot_dt": SNAPSHOT_DT,
            "wind_norm_scale": WIND_NORM_SCALE,
            "final_norm_mse": ema_loss,
        },
        save_path,
    )

    final_mse_world = ema_loss * (WIND_NORM_SCALE ** 2)
    elapsed = time.perf_counter() - t0
    if verbose:
        print(
            f"[WindPredictor] Trained {steps} steps in {elapsed:.2f}s | "
            f"Final MSE: {final_mse_world:.2f} (px/s)^2 | Saved -> {save_path}"
        )
    return float(final_mse_world)


class WindPredictor:
    """Inference wrapper managing rolling 5-step wind grid history and live MSE tracking."""

    def __init__(self, weights_path: str | Path = DEFAULT_WEIGHTS_PATH) -> None:
        self.weights_path = Path(weights_path)
        self.device = torch.device("cpu")
        self.model = WindPredictorNet().to(self.device)
        self.weights_loaded: bool = False
        self.history: Deque[np.ndarray] = deque(maxlen=HISTORY_STEPS)
        self.last_pred: Optional[np.ndarray] = None
        self.last_mse: float = 0.0

        self.load_weights(self.weights_path)

    def load_weights(self, weights_path: Optional[str | Path] = None) -> bool:
        path = Path(weights_path) if weights_path is not None else self.weights_path
        if path.exists():
            ckpt = torch.load(path, map_location=self.device, weights_only=True)
            state_dict = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt
            self.model.load_state_dict(state_dict)
            self.model.eval()
            self.weights_loaded = True
            self.weights_path = path
            return True
        self.model.eval()
        self.weights_loaded = False
        return False

    def reset_history(self, initial_snapshot: Optional[np.ndarray] = None) -> None:
        self.history.clear()
        self.last_pred = None
        self.last_mse = 0.0
        if initial_snapshot is not None:
            snap = np.asarray(initial_snapshot, dtype=np.float32)
            for _ in range(HISTORY_STEPS):
                self.history.append(snap.copy())

    def warm_start_history(self, snapshots: list[np.ndarray]) -> np.ndarray:
        """Seed the 5-frame history buffer with chronological snapshots and return initial forecast."""
        self.history.clear()
        self.last_pred = None
        self.last_mse = 0.0
        for snap in snapshots[-HISTORY_STEPS:]:
            self.history.append(np.asarray(snap, dtype=np.float32).copy())
        while len(self.history) < HISTORY_STEPS and len(self.history) > 0:
            self.history.appendleft(self.history[0].copy())
        pred = self.predict(np.stack(list(self.history), axis=0))
        self.last_pred = pred
        return pred

    def push_snapshot(self, snapshot: np.ndarray) -> np.ndarray:
        """Push a new (20, 20, 2) snapshot, update live 1-step MSE, and return (3, 20, 20, 2) forecast."""
        snap = np.asarray(snapshot, dtype=np.float32)
        if self.last_pred is not None:
            diff = self.last_pred[0] - snap
            self.last_mse = float(np.mean(diff * diff))

        if len(self.history) == 0:
            for _ in range(HISTORY_STEPS):
                self.history.append(snap.copy())
        else:
            self.history.append(snap.copy())

        pred = self.predict(np.stack(list(self.history), axis=0))
        self.last_pred = pred
        return pred

    def predict(self, history_5: np.ndarray) -> np.ndarray:
        """Predict next 3 wind grids (3, 20, 20, 2) given past 5 grids (5, 20, 20, 2)."""
        hist = np.asarray(history_5, dtype=np.float32)
        if not self.weights_loaded:
            # Persistence fallback when no weights file exists
            return np.repeat(hist[-1:, :, :, :], PRED_STEPS, axis=0)

        x_norm = hist / WIND_NORM_SCALE
        x_t = torch.from_numpy(x_norm).unsqueeze(0).to(self.device)
        with torch.no_grad():
            pred_norm = self.model(x_t).squeeze(0).cpu().numpy()
        return (pred_norm * WIND_NORM_SCALE).astype(np.float32)


if __name__ == "__main__":
    train_predictor(steps=3000)
