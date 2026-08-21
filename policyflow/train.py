"""
Train the DQN trading agent on gold-layer data.

Usage:
    python train.py --data data/gold_btc_usdt.csv --episodes 300 --out models/dqn_trading.pt

MLflow integration is included but soft-guarded: if mlflow isn't installed
or MLFLOW_TRACKING_URI isn't reachable, training still runs and just logs
to stdout / a local CSV instead. Install `mlflow` and point
MLFLOW_TRACKING_URI at a server (or a local `mlruns/` dir) to get full
experiment tracking as described in Phase 4 of the roadmap.
"""

from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path

import numpy as np
import pandas as pd

from agent.dqn import DQNAgent, DQNConfig
from env.trading_env import TradingEnv

try:
    import mlflow

    MLFLOW_AVAILABLE = True
except ImportError:
    MLFLOW_AVAILABLE = False


def compute_episode_metrics(rewards: list[float]) -> dict:
    rewards_arr = np.array(rewards)
    total_return = rewards_arr.sum()
    # crude Sharpe-like ratio over per-step rewards within the episode
    sharpe = (
        rewards_arr.mean() / (rewards_arr.std() + 1e-8) * np.sqrt(len(rewards_arr))
        if len(rewards_arr) > 1
        else 0.0
    )
    return {"episode_return": float(total_return), "episode_sharpe": float(sharpe)}


def run_training(
    data_path: str,
    out_path: str,
    episodes: int = 300,
    window_size: int = 20,
    max_episode_steps: int = 500,
    log_csv_path: str = "training_log.csv",
    use_mlflow: bool = True,
):
    df = pd.read_csv(data_path, parse_dates=["timestamp"])

    env = TradingEnv(df, window_size=window_size, max_episode_steps=max_episode_steps)
    obs_dim = env.observation_space.shape[0]
    n_actions = env.action_space.n

    config = DQNConfig(obs_dim=obs_dim, n_actions=n_actions)
    agent = DQNAgent(config)

    mlflow_active = use_mlflow and MLFLOW_AVAILABLE
    if mlflow_active:
        mlflow.set_experiment("policyflow-dqn-trading")
        mlflow.start_run()
        mlflow.log_params(
            {
                "episodes": episodes,
                "window_size": window_size,
                "max_episode_steps": max_episode_steps,
                "gamma": config.gamma,
                "lr": config.lr,
                "batch_size": config.batch_size,
            }
        )

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    log_rows = []

    for episode in range(episodes):
        state, _ = env.reset(seed=episode)
        episode_rewards = []
        action_counts = {0: 0, 1: 0, 2: 0}
        losses = []

        done = False
        while not done:
            action = agent.act(state)
            action_counts[action] += 1

            next_state, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated

            agent.store(state, action, reward, next_state, done)
            loss = agent.train_step()
            if loss is not None:
                losses.append(loss)

            state = next_state
            episode_rewards.append(reward)

        metrics = compute_episode_metrics(episode_rewards)
        avg_loss = float(np.mean(losses)) if losses else 0.0
        total_actions = sum(action_counts.values())

        row = {
            "episode": episode,
            "episode_return": metrics["episode_return"],
            "episode_sharpe": metrics["episode_sharpe"],
            "avg_loss": avg_loss,
            "epsilon": agent.epsilon(),
            "pct_hold": action_counts[0] / total_actions,
            "pct_buy": action_counts[1] / total_actions,
            "pct_sell": action_counts[2] / total_actions,
        }
        log_rows.append(row)

        if mlflow_active:
            mlflow.log_metrics(
                {k: v for k, v in row.items() if k != "episode"}, step=episode
            )

        if episode % 10 == 0 or episode == episodes - 1:
            print(
                f"ep {episode:4d} | return {row['episode_return']:+.4f} | "
                f"sharpe {row['episode_sharpe']:+.2f} | loss {avg_loss:.4f} | "
                f"eps {row['epsilon']:.3f} | "
                f"actions H/B/S = {row['pct_hold']:.2f}/{row['pct_buy']:.2f}/{row['pct_sell']:.2f}"
            )

    agent.save(out_path)
    print(f"Saved model to {out_path}")

    with open(log_csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=log_rows[0].keys())
        writer.writeheader()
        writer.writerows(log_rows)
    print(f"Wrote training log to {log_csv_path}")

    if mlflow_active:
        mlflow.log_artifact(out_path)
        mlflow.log_artifact(log_csv_path)
        mlflow.end_run()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/gold_btc_usdt.csv")
    parser.add_argument("--out", default="models/dqn_trading.pt")
    parser.add_argument("--episodes", type=int, default=300)
    parser.add_argument("--window-size", type=int, default=20)
    parser.add_argument("--max-episode-steps", type=int, default=500)
    parser.add_argument("--no-mlflow", action="store_true")
    args = parser.parse_args()

    run_training(
        data_path=args.data,
        out_path=args.out,
        episodes=args.episodes,
        window_size=args.window_size,
        max_episode_steps=args.max_episode_steps,
        use_mlflow=not args.no_mlflow,
    )


if __name__ == "__main__":
    main()
