"""CLI script to train a PPO policy on DroneEnv and save weights/ppo_drone.zip."""

from __future__ import annotations

import argparse
from pathlib import Path

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv

from src.env.drone_env import DroneEnv


def make_env() -> Monitor:
    env = DroneEnv(randomize_on_reset=True, max_steps=450)
    return Monitor(env)


def train_ppo(
    timesteps: int = 200_000,
    save_path: str | Path = "weights/ppo_drone.zip",
    seed: int = 42,
    device: str = "cpu",
) -> Path:
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    vec_env = DummyVecEnv([make_env for _ in range(4)])
    eval_env = DummyVecEnv([make_env])
    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path=str(save_path.parent),
        eval_freq=max(5000, timesteps // 10),
        n_eval_episodes=5,
        deterministic=True,
        verbose=1,
    )

    model = PPO(
        policy="MlpPolicy",
        env=vec_env,
        learning_rate=3e-4,
        n_steps=1024,
        batch_size=128,
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.005,
        policy_kwargs={"net_arch": [128, 128]},
        verbose=1,
        seed=seed,
        device=device,
    )

    print(f"[TrainRL] Training PPO for {timesteps:,} timesteps on DroneEnv...")
    model.learn(total_timesteps=timesteps, callback=eval_callback, progress_bar=False)
    model.save(str(save_path))
    print(f"[TrainRL] Saved PPO weights -> {save_path}")
    eval_env.close()
    vec_env.close()
    return save_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Train PPO controller on DroneEnv")
    parser.add_argument(
        "--timesteps",
        type=int,
        default=200_000,
        help="Total PPO training timesteps (default: 200000)",
    )
    parser.add_argument(
        "--save-path",
        type=str,
        default="weights/ppo_drone.zip",
        help="Output path for trained PPO model (default: weights/ppo_drone.zip)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cpu",
        help="PyTorch device (default: cpu)",
    )
    args = parser.parse_args()
    train_ppo(
        timesteps=args.timesteps,
        save_path=args.save_path,
        seed=args.seed,
        device=args.device,
    )


if __name__ == "__main__":
    main()
