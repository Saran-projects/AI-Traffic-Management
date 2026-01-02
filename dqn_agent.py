# dqn_agent.py
import random
import collections
from typing import Tuple, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim


class MLP(nn.Module):
    """Simple fully-connected network returning Q-values for discrete actions."""
    def __init__(self, input_dim: int, output_dim: int, hidden_sizes=(128, 128)):
        super().__init__()
        layers = []
        last = input_dim
        for h in hidden_sizes:
            layers.append(nn.Linear(last, h))
            layers.append(nn.ReLU(inplace=True))
            last = h
        layers.append(nn.Linear(last, output_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class ReplayBuffer:
    """Ring buffer with random sampling."""
    def __init__(self, capacity: int):
        self.capacity = capacity
        self.buffer = collections.deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, done):
        # store raw numpy arrays or scalars
        self.buffer.append((state, action, reward, next_state, done))

    def sample(self, batch_size: int):
        batch = random.sample(self.buffer, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)
        return (
            np.asarray(states, dtype=np.float32),
            np.asarray(actions, dtype=np.int64),
            np.asarray(rewards, dtype=np.float32),
            np.asarray(next_states, dtype=np.float32),
            np.asarray(dones, dtype=np.uint8),
        )

    def __len__(self):
        return len(self.buffer)


class DQNAgent:
    """DQN agent with policy+target nets, replay buffer and update logic."""

    def __init__(
        self,
        obs_size: int,
        action_size: int,
        device: Optional[torch.device] = None,
        hidden_sizes=(128, 128),
        lr=1e-3,
        gamma=0.99,
        buffer_size=100000,
        batch_size=64,
        target_update_freq=1000,   # update target every N env steps
        min_buffer_size=1000,
    ):
        self.obs_size = obs_size
        self.action_size = action_size
        self.device = device or (torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu"))

        self.policy_net = MLP(obs_size, action_size, hidden_sizes).to(self.device)
        self.target_net = MLP(obs_size, action_size, hidden_sizes).to(self.device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()

        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=lr)
        self.replay = ReplayBuffer(buffer_size)

        self.gamma = gamma
        self.batch_size = batch_size
        self.target_update_freq = target_update_freq
        self.min_buffer_size = min_buffer_size

        self.total_env_steps = 0

    def act(self, state: np.ndarray, epsilon: float) -> int:
        """Epsilon-greedy. `state` is a flat numpy array."""
        if random.random() < epsilon:
            return random.randrange(self.action_size)
        st = torch.from_numpy(state).float().unsqueeze(0).to(self.device)  # shape (1,obs)
        with torch.no_grad():
            q = self.policy_net(st)  # (1, action_size)
            action = int(q.argmax(dim=1).item())
        return action

    def store(self, state, action, reward, next_state, done):
        """Store transition and increment global step count (for target updates)."""
        self.replay.push(state, int(action), float(reward), next_state, bool(done))
        self.total_env_steps += 1

    def update(self) -> Optional[float]:
        """
        Sample a batch and perform a gradient step.
        Returns loss float if an update was performed, otherwise None.
        """
        if len(self.replay) < self.min_buffer_size:
            return None

        states, actions, rewards, next_states, dones = self.replay.sample(self.batch_size)

        states_v = torch.from_numpy(states).float().to(self.device)            # (B, obs)
        actions_v = torch.from_numpy(actions).long().to(self.device).unsqueeze(1)  # (B,1)
        rewards_v = torch.from_numpy(rewards).float().to(self.device).unsqueeze(1) # (B,1)
        next_states_v = torch.from_numpy(next_states).float().to(self.device)  # (B, obs)
        dones_v = torch.from_numpy(dones).float().to(self.device).unsqueeze(1)     # (B,1)

        # Current Q(s,a)
        q_vals = self.policy_net(states_v).gather(1, actions_v)  # (B,1)

        # Target: r + gamma * max_a' Q_target(next_s, a') * (1 - done)
        with torch.no_grad():
            next_q = self.target_net(next_states_v).max(dim=1, keepdim=True)[0]
            target_q = rewards_v + (1.0 - dones_v) * (self.gamma * next_q)

        loss = F.mse_loss(q_vals, target_q)

        self.optimizer.zero_grad()
        loss.backward()
        # stabilize with grad clipping
        nn.utils.clip_grad_norm_(self.policy_net.parameters(), 10.0)
        self.optimizer.step()

        # periodic hard update of target network
        if self.total_env_steps % self.target_update_freq == 0:
            self.target_net.load_state_dict(self.policy_net.state_dict())

        return float(loss.item())

    def save(self, path: str):
        torch.save(self.policy_net.state_dict(), path)

    def load(self, path: str):
        self.policy_net.load_state_dict(torch.load(path, map_location=self.device))
        self.target_net.load_state_dict(self.policy_net.state_dict())
