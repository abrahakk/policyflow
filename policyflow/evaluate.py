"""
Evaluate a trained model on a held-out window, and optionally compare it
against the currently-served model to decide whether to promote it.

This is the "CT" (continuous training) gate from Phase 9 of the roadmap:
new data -> retrain -> evaluate against production model -> promote if
better. Deliberately simple (mean episode return + Sharpe over N eval
episodes) -- swap in whatever risk-adjusted metric matters for your use
case (max drawdown, Sortino, etc.) before trusting this for real capital.

Usage:
    python evaluate.py --data data/gold_btc_usdt.csv --model models/dqn_trading.pt \
        --compare-to models/dqn_trading_prod.pt --episodes 50
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from agent.dqn import DQNAgent
from env.trading_env import TradingEnv


def evaluate_model(agent: DQNAgent, df: pd.DataFrame, episodes: int, window_size: int, max_episode_steps: int, seed_offset: int = 10_000):
    env = TradingEnv(df, window_size=window_size, max_episode_steps=max_episode_steps)
    episode_returns = []

    for ep in range(episodes):
        state, _ = env.reset(seed=seed_offset + ep)  # fixed, non-training seeds -> comparable across models
        done = False
        total_reward = 0.0
        while not done:
            action = agent.act(state, greedy=True)  # no exploration at eval time
            state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            total_reward += reward
        episode_returns.append(total_reward)

    returns = np.array(episode_returns)
    return {
        "mean_return": float(returns.mean()),
        "std_return": float(returns.std()),
        "sharpe": float(returns.mean() / (returns.std() + 1e-8) * np.sqrt(episodes)),
        "win_rate": float((returns > 0).mean()),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/gold_btc_usdt.csv")
    parser.add_argument("--model", required=True, help="candidate model to evaluate")
    parser.add_argument("--compare-to", default=None, help="currently-served model, for promotion decision")
    parser.add_argument("--episodes", type=int, default=50)
    parser.add_argument("--window-size", type=int, default=20)
    parser.add_argument("--max-episode-steps", type=int, default=500)
    args = parser.parse_args()

    df = pd.read_csv(args.data, parse_dates=["timestamp"])

    candidate = DQNAgent.load(args.model)
    candidate_metrics = evaluate_model(
        candidate, df, args.episodes, args.window_size, args.max_episode_steps
    )
    print(f"Candidate ({args.model}):")
    for k, v in candidate_metrics.items():
        print(f"  {k}: {v:.4f}")

    if args.compare_to:
        incumbent = DQNAgent.load(args.compare_to)
        incumbent_metrics = evaluate_model(
            incumbent, df, args.episodes, args.window_size, args.max_episode_steps
        )
        print(f"\nIncumbent ({args.compare_to}):")
        for k, v in incumbent_metrics.items():
            print(f"  {k}: {v:.4f}")

        promote = candidate_metrics["sharpe"] > incumbent_metrics["sharpe"]
        print(f"\nDecision: {'PROMOTE candidate' if promote else 'KEEP incumbent'}")
        print(
            f"(candidate sharpe {candidate_metrics['sharpe']:.4f} "
            f"vs incumbent sharpe {incumbent_metrics['sharpe']:.4f})"
        )


if __name__ == "__main__":
    main()
