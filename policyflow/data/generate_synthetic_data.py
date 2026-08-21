"""
Generates synthetic gold-layer market data with the same shape your real
Kafka -> PySpark pipeline will eventually produce:

    timestamp, open, high, low, close, volume,
    return_1, volatility_10, rsi_14, volume_zscore_20

This lets the RL environment and training loop be built and tested end-to-end
before the real ingestion pipeline is wired in. Swap this file's output for
your PySpark gold-layer parquet/CSV once that pipeline is producing data.

Usage:
    python generate_synthetic_data.py --out gold_btc_usdt.csv --rows 20000
"""

import argparse

import numpy as np
import pandas as pd


def generate_price_series(n_rows: int, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    # Random walk with mild drift and regime-switching volatility, to avoid
    # a trivially learnable series (pure geometric brownian motion is too easy
    # for a DQN to "solve" by memorizing drift direction).
    dt = 1.0
    mu = 0.0000
    vol_regimes = rng.choice([0.0008, 0.002, 0.004], size=n_rows, p=[0.6, 0.3, 0.1])

    log_returns = rng.normal(mu, 1.0, size=n_rows) * vol_regimes
    log_price = np.cumsum(log_returns) + np.log(30000.0)
    close = np.exp(log_price)

    # Synthesize open/high/low around close with small intrabar noise
    intrabar_noise = rng.normal(0, vol_regimes * close, size=n_rows)
    open_ = close - intrabar_noise
    high = np.maximum(open_, close) + np.abs(rng.normal(0, vol_regimes * close))
    low = np.minimum(open_, close) - np.abs(rng.normal(0, vol_regimes * close))

    volume = rng.lognormal(mean=3.0, sigma=0.5, size=n_rows) * (1 + 5 * (vol_regimes > 0.001))

    timestamps = pd.date_range("2024-01-01", periods=n_rows, freq="1min")

    df = pd.DataFrame(
        {
            "timestamp": timestamps,
            "open": open_,
            "high": high,
            "low": low,
            "close": close,
            "volume": volume,
        }
    )
    return df


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # return_1: 1-bar log return
    df["return_1"] = np.log(df["close"] / df["close"].shift(1))

    # volatility_10: rolling std of returns
    df["volatility_10"] = df["return_1"].rolling(10).std()

    # rsi_14: classic RSI
    delta = df["close"].diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.rolling(14).mean()
    avg_loss = loss.rolling(14).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    df["rsi_14"] = 100 - (100 / (1 + rs))
    df["rsi_14"] = df["rsi_14"].fillna(50.0)

    # volume_zscore_20: rolling z-score of volume
    roll_mean = df["volume"].rolling(20).mean()
    roll_std = df["volume"].rolling(20).std()
    df["volume_zscore_20"] = (df["volume"] - roll_mean) / roll_std.replace(0, np.nan)

    df = df.dropna().reset_index(drop=True)
    return df


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="gold_btc_usdt.csv")
    parser.add_argument("--rows", type=int, default=20000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    df = generate_price_series(args.rows, seed=args.seed)
    df = add_features(df)
    df.to_csv(args.out, index=False)
    print(f"Wrote {len(df)} rows to {args.out}")


if __name__ == "__main__":
    main()
