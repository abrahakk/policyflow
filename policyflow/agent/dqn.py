"""
DQN agent: Q-network, replay buffer, target network, epsilon-greedy policy.

Structurally the same components as a maze-navigation DQN (replay buffer,
target network updated every N steps, epsilon decay) -- what changes here
is the reward signal characteristics: trading rewards are noisier and more
delayed than dense navigation rewards, so expect:
  - Slower, noisier convergence than a maze task.
  - Higher sensitivity to reward shaping (see holding_penalty in the env).
  - A real risk of the agent collapsing to a degenerate policy (always
    hold, or always flip) if hyperparameters are off -- watch the action
    distribution during training, not just the reward curve.
"""

from __future__ import annotations

import random
from collections import deque, namedtuple
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

Transition = namedtuple(
    "Transition", ["state", "action", "reward", "next_state", "done"]
)


class ReplayBuffer:
    def __init__(self, capacity: int = 50_000):
        self.buffer: deque = deque(maxlen=capacity)

    def push(self, *args):
        self.buffer.append(Transition(*args))

    def sample(self, batch_size: int) -> Transition:
        batch = random.sample(self.buffer, batch_size)
        return Transition(*zip(*batch))

    def __len__(self):
        return len(self.buffer)


class QNetwork(nn.Module):
    def __init__(self, obs_dim: int, n_actions: int, hidden_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, n_actions),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


@dataclass
class DQNConfig:
    obs_dim: int
    n_actions: int
    hidden_dim: int = 128
    lr: float = 1e-4
    gamma: float = 0.99
    batch_size: int = 64
    buffer_capacity: int = 50_000
    min_buffer_before_train: int = 1_000
    target_update_every: int = 500
    epsilon_start: float = 1.0
    epsilon_end: float = 0.05
    epsilon_decay_steps: int = 20_000
    grad_clip_norm: float = 10.0
    device: str = "cpu"


class DQNAgent:
    def __init__(self, config: DQNConfig):
        self.cfg = config
        self.device = torch.device(config.device)

        self.q_net = QNetwork(config.obs_dim, config.n_actions, config.hidden_dim).to(
            self.device
        )
        self.target_net = QNetwork(
            config.obs_dim, config.n_actions, config.hidden_dim
        ).to(self.device)
        self.target_net.load_state_dict(self.q_net.state_dict())
        self.target_net.eval()

        self.optimizer = optim.Adam(self.q_net.parameters(), lr=config.lr)
        self.replay_buffer = ReplayBuffer(config.buffer_capacity)

        self.total_steps = 0

    def epsilon(self) -> float:
        cfg = self.cfg
        frac = min(1.0, self.total_steps / cfg.epsilon_decay_steps)
        return cfg.epsilon_start + frac * (cfg.epsilon_end - cfg.epsilon_start)

    def act(self, state: np.ndarray, greedy: bool = False) -> int:
        if not greedy and random.random() < self.epsilon():
            return random.randrange(self.cfg.n_actions)

        with torch.no_grad():
            state_t = torch.as_tensor(state, dtype=torch.float32, device=self.device)
            state_t = state_t.unsqueeze(0)
            q_values = self.q_net(state_t)
            return int(torch.argmax(q_values, dim=1).item())

    def store(self, state, action, reward, next_state, done):
        self.replay_buffer.push(state, action, reward, next_state, done)

    def train_step(self) -> float | None:
        cfg = self.cfg
        if len(self.replay_buffer) < max(cfg.min_buffer_before_train, cfg.batch_size):
            return None

        batch = self.replay_buffer.sample(cfg.batch_size)

        states = torch.as_tensor(
            np.array(batch.state), dtype=torch.float32, device=self.device
        )
        actions = torch.as_tensor(batch.action, dtype=torch.int64, device=self.device)
        rewards = torch.as_tensor(
            batch.reward, dtype=torch.float32, device=self.device
        )
        next_states = torch.as_tensor(
            np.array(batch.next_state), dtype=torch.float32, device=self.device
        )
        dones = torch.as_tensor(batch.done, dtype=torch.float32, device=self.device)

        q_values = self.q_net(states).gather(1, actions.unsqueeze(1)).squeeze(1)

        with torch.no_grad():
            next_q_values = self.target_net(next_states).max(dim=1)[0]
            targets = rewards + cfg.gamma * next_q_values * (1 - dones)

        loss = nn.functional.smooth_l1_loss(q_values, targets)

        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.q_net.parameters(), cfg.grad_clip_norm)
        self.optimizer.step()

        self.total_steps += 1
        if self.total_steps % cfg.target_update_every == 0:
            self.target_net.load_state_dict(self.q_net.state_dict())

        return float(loss.item())

    def save(self, path: str):
        torch.save(
            {
                "q_net_state_dict": self.q_net.state_dict(),
                "config": self.cfg,
            },
            path,
        )

    @classmethod
    def load(cls, path: str, device: str = "cpu") -> "DQNAgent":
        checkpoint = torch.load(path, map_location=device, weights_only=False)
        cfg = checkpoint["config"]
        cfg.device = device
        agent = cls(cfg)
        agent.q_net.load_state_dict(checkpoint["q_net_state_dict"])
        agent.target_net.load_state_dict(checkpoint["q_net_state_dict"])
        agent.q_net.eval()
        return agent
