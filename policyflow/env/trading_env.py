"""
TradingEnv: a gymnasium.Env wrapping gold-layer market features.

State  : window of engineered features (return_1, volatility_10, rsi_14,
         volume_zscore_20) over the last `window_size` bars, plus current
         position (flat/long) and unrealized PnL.
Action : Discrete(3) -> 0 = hold, 1 = buy/go long, 2 = sell/close position
Reward : realized PnL on position close, minus a transaction cost penalty
         on every trade, minus a small per-step holding penalty to
         discourage the agent from just sitting flat forever.

Design notes for the trading-specific pitfalls vs. your Webots maze env:
- Reward here is sparse-ish and delayed (PnL only realizes on close), so
  reward shaping via the per-step penalty matters more than in a dense
  navigation reward.
- Transaction costs are critical: without them, DQN will overtrade
  (flip position every bar to chase micro-moves) because in the absence
  of cost, more trades = more chances at noise-driven upside.
"""

from __future__ import annotations

import numpy as np
import gymnasium as gym
from gymnasium import spaces
import pandas as pd


FEATURE_COLUMNS = ["return_1", "volatility_10", "rsi_14", "volume_zscore_20"]

HOLD = 0
BUY = 1
SELL = 2


class TradingEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(
        self,
        df: pd.DataFrame,
        window_size: int = 20,
        transaction_cost: float = 0.0005,  # 5 bps per trade, e.g. taker fee
        holding_penalty: float = 0.00001,
        max_episode_steps: int = 500,
    ):
        super().__init__()

        missing = set(FEATURE_COLUMNS) - set(df.columns)
        if missing:
            raise ValueError(f"df missing required feature columns: {missing}")

        self.df = df.reset_index(drop=True)
        self.window_size = window_size
        self.transaction_cost = transaction_cost
        self.holding_penalty = holding_penalty
        self.max_episode_steps = max_episode_steps

        n_features = len(FEATURE_COLUMNS)
        # observation = flattened feature window + [position, unrealized_pnl]
        obs_dim = n_features * window_size + 2

        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float32
        )
        self.action_space = spaces.Discrete(3)  # hold, buy, sell

        self._feature_matrix = self.df[FEATURE_COLUMNS].to_numpy(dtype=np.float32)
        self._close = self.df["close"].to_numpy(dtype=np.float32)

        self._reset_episode_state()

    def _reset_episode_state(self):
        self.position = 0  # 0 = flat, 1 = long
        self.entry_price = 0.0
        self.step_count = 0
        self.current_idx = None

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self._reset_episode_state()

        max_start = len(self._feature_matrix) - self.window_size - self.max_episode_steps - 1
        if max_start <= self.window_size:
            raise ValueError("Not enough data for an episode of this length")

        rng = np.random.default_rng(seed)
        self.current_idx = rng.integers(self.window_size, max_start)

        obs = self._get_obs()
        info = {}
        return obs, info

    def _get_obs(self) -> np.ndarray:
        window = self._feature_matrix[
            self.current_idx - self.window_size : self.current_idx
        ]
        flat = window.flatten()

        current_price = self._close[self.current_idx]
        unrealized_pnl = 0.0
        if self.position == 1:
            unrealized_pnl = (current_price - self.entry_price) / self.entry_price

        extra = np.array([self.position, unrealized_pnl], dtype=np.float32)
        return np.concatenate([flat, extra]).astype(np.float32)

    def step(self, action: int):
        assert self.action_space.contains(action)

        current_price = self._close[self.current_idx]
        reward = 0.0
        traded = False

        if action == BUY and self.position == 0:
            self.position = 1
            self.entry_price = current_price
            reward -= self.transaction_cost
            traded = True

        elif action == SELL and self.position == 1:
            realized_pnl = (current_price - self.entry_price) / self.entry_price
            reward += realized_pnl
            reward -= self.transaction_cost
            self.position = 0
            self.entry_price = 0.0
            traded = True

        # small penalty for sitting idle so the agent doesn't learn "never trade"
        # as a degenerate local optimum during early training
        if not traded:
            reward -= self.holding_penalty

        self.current_idx += 1
        self.step_count += 1

        terminated = False
        truncated = self.step_count >= self.max_episode_steps

        # force-close any open position at episode end so PnL is always realized
        if truncated and self.position == 1:
            final_price = self._close[self.current_idx]
            realized_pnl = (final_price - self.entry_price) / self.entry_price
            reward += realized_pnl - self.transaction_cost
            self.position = 0

        obs = self._get_obs()
        info = {"price": float(current_price), "position": self.position}

        return obs, float(reward), terminated, truncated, info
