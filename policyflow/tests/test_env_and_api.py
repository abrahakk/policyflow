import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from env.trading_env import TradingEnv, FEATURE_COLUMNS
from agent.dqn import DQNAgent, DQNConfig


def _make_fake_df(n=300):
    rng = np.random.default_rng(0)
    close = np.cumsum(rng.normal(0, 1, n)) + 100
    df = pd.DataFrame(
        {
            "timestamp": pd.date_range("2024-01-01", periods=n, freq="1min"),
            "open": close,
            "high": close + 1,
            "low": close - 1,
            "close": close,
            "volume": rng.lognormal(3, 0.5, n),
        }
    )
    for col in FEATURE_COLUMNS:
        df[col] = rng.normal(0, 1, n)
    return df


def test_env_reset_and_step_shapes():
    df = _make_fake_df()
    env = TradingEnv(df, window_size=10, max_episode_steps=20)
    obs, info = env.reset(seed=0)
    assert obs.shape == env.observation_space.shape

    obs2, reward, terminated, truncated, info = env.step(1)  # buy
    assert obs2.shape == env.observation_space.shape
    assert isinstance(reward, float)


def test_env_episode_terminates():
    df = _make_fake_df()
    env = TradingEnv(df, window_size=10, max_episode_steps=15)
    env.reset(seed=1)
    done = False
    steps = 0
    while not done:
        _, _, terminated, truncated, _ = env.step(0)
        done = terminated or truncated
        steps += 1
        assert steps <= 15
    assert done


def test_dqn_agent_act_and_train_step():
    df = _make_fake_df()
    env = TradingEnv(df, window_size=10, max_episode_steps=20)
    obs, _ = env.reset(seed=2)

    config = DQNConfig(
        obs_dim=env.observation_space.shape[0],
        n_actions=env.action_space.n,
        min_buffer_before_train=5,
        batch_size=4,
    )
    agent = DQNAgent(config)

    action = agent.act(obs)
    assert action in {0, 1, 2}

    for _ in range(10):
        next_obs, reward, terminated, truncated, _ = env.step(agent.act(obs))
        agent.store(obs, action, reward, next_obs, terminated or truncated)
        obs = next_obs

    loss = agent.train_step()
    assert loss is None or isinstance(loss, float)


def test_api_health_without_model(tmp_path, monkeypatch):
    monkeypatch.setenv("MODEL_PATH", str(tmp_path / "nonexistent.pt"))
    from serving.app import app  # import after env var set so lifespan sees it

    with TestClient(app) as client:
        resp = client.get("/health")
        assert resp.status_code == 200
        assert resp.json()["model_loaded"] is False
