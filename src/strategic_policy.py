"""
Strategic Policy — Dueling DQN that decides every 30 days.

Outputs one of 3 modes:
  0 = Conservative  (minimise holding costs)
  1 = Balanced      (standard trade-off)
  2 = Aggressive    (maximise service level)

Input: 7-dim state from SupplyChainEnv.get_strategic_state()
  [mean_demand, mean_inventory, mean_revenue, mean_cost,
   service_level, demand_trend, cost_trend]
"""
import os
import json
import random
from collections import deque

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F


STRATEGIC_MODES = {0: "Conservative", 1: "Balanced", 2: "Aggressive"}


# ─────────────────────────────────────────────────────────────────────────────
# Network
# ─────────────────────────────────────────────────────────────────────────────

class DuelingDQNStrategic(nn.Module):
    """Dueling DQN for the strategic layer."""

    def __init__(self, state_dim: int, action_dim: int, hidden_dims: list):
        super().__init__()

        layers = []
        in_dim = state_dim
        for h in hidden_dims:
            layers += [nn.Linear(in_dim, h), nn.LayerNorm(h), nn.ReLU()]
            in_dim = h
        self.shared = nn.Sequential(*layers)

        # Value stream
        self.value_stream = nn.Sequential(
            nn.Linear(in_dim, in_dim // 2),
            nn.ReLU(),
            nn.Linear(in_dim // 2, 1),
        )

        # Advantage stream
        self.advantage_stream = nn.Sequential(
            nn.Linear(in_dim, in_dim // 2),
            nn.ReLU(),
            nn.Linear(in_dim // 2, action_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shared = self.shared(x)
        value     = self.value_stream(shared)
        advantage = self.advantage_stream(shared)
        # Dueling combination: Q = V + (A - mean(A))
        q = value + advantage - advantage.mean(dim=-1, keepdim=True)
        return q


# ─────────────────────────────────────────────────────────────────────────────
# Replay buffer
# ─────────────────────────────────────────────────────────────────────────────

class ReplayBuffer:
    def __init__(self, capacity: int = 10_000):
        self.buf = deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, done):
        self.buf.append((
            np.array(state,      dtype=np.float32),
            int(action),
            float(reward),
            np.array(next_state, dtype=np.float32),
            float(done),
        ))

    def sample(self, batch_size: int):
        batch = random.sample(self.buf, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)
        return (
            np.stack(states),
            np.array(actions),
            np.array(rewards,     dtype=np.float32),
            np.stack(next_states),
            np.array(dones,       dtype=np.float32),
        )

    def __len__(self):
        return len(self.buf)


# ─────────────────────────────────────────────────────────────────────────────
# Agent
# ─────────────────────────────────────────────────────────────────────────────

class StrategicPolicy:
    """
    Double DQN agent for the executive (strategic) layer.

    Parameters
    ----------
    state_dim    : 7
    action_dim   : 3 (Conservative / Balanced / Aggressive)
    hidden_dims  : [128, 64]
    """

    def __init__(
        self,
        state_dim:   int  = 7,
        action_dim:  int  = 3,
        hidden_dims: list = None,
        lr:          float = 1e-4,
        gamma:       float = 0.95,
        tau:         float = 0.01,
        epsilon:     float = 1.0,
        epsilon_min: float = 0.15,      # raised from 0.05 — strategic needs more exploration
        epsilon_decay: float = 0.998,   # slowed from 0.995 — strategic decides only every 30 days
        batch_size:  int  = 32,
        buffer_capacity: int = 10_000,
        entropy_coef: float = 0.05,     # entropy bonus weight to prevent Q-value collapse
        device:      str  = None,
    ):
        if hidden_dims is None:
            hidden_dims = [128, 64]

        self.state_dim   = state_dim
        self.action_dim  = action_dim
        self.gamma        = gamma
        self.tau          = tau
        self.epsilon      = epsilon
        self.epsilon_min  = epsilon_min
        self.epsilon_decay = epsilon_decay
        self.batch_size   = batch_size
        self.entropy_coef = entropy_coef

        self.device = torch.device(
            device if device else ("cuda" if torch.cuda.is_available() else "cpu")
        )

        self.online_net = DuelingDQNStrategic(state_dim, action_dim, hidden_dims).to(self.device)
        self.target_net = DuelingDQNStrategic(state_dim, action_dim, hidden_dims).to(self.device)
        self.target_net.load_state_dict(self.online_net.state_dict())
        self.target_net.eval()

        self.optimizer = optim.Adam(self.online_net.parameters(), lr=lr)
        self.buffer    = ReplayBuffer(buffer_capacity)

        self.steps_done    = 0
        self.current_mode  = 1          # start Balanced
        self.mode_history  = []

    # ── Action selection ──────────────────────────────────────────────────────

    def select_mode(self, state: np.ndarray, eval_mode: bool = False) -> int:
        """Epsilon-greedy mode selection."""
        if not eval_mode and random.random() < self.epsilon:
            mode = random.randrange(self.action_dim)
        else:
            with torch.no_grad():
                s = torch.FloatTensor(state).unsqueeze(0).to(self.device)
                q = self.online_net(s)
                mode = int(q.argmax(dim=1).item())

        self.current_mode = mode
        self.mode_history.append(mode)
        return mode

    # ── Learning ──────────────────────────────────────────────────────────────

    def store(self, state, action, reward, next_state, done):
        self.buffer.push(state, action, reward, next_state, done)

    def update(self) -> float | None:
        if len(self.buffer) < self.batch_size:
            return None

        states, actions, rewards, next_states, dones = self.buffer.sample(self.batch_size)

        states      = torch.FloatTensor(states).to(self.device)
        actions     = torch.LongTensor(actions).unsqueeze(1).to(self.device)
        rewards     = torch.FloatTensor(rewards).unsqueeze(1).to(self.device)
        next_states = torch.FloatTensor(next_states).to(self.device)
        dones       = torch.FloatTensor(dones).unsqueeze(1).to(self.device)

        # Current Q
        current_q = self.online_net(states).gather(1, actions)

        # Double DQN target
        with torch.no_grad():
            next_actions = self.online_net(next_states).argmax(dim=1, keepdim=True)
            target_q_val = self.target_net(next_states).gather(1, next_actions)
            target_q     = rewards + self.gamma * target_q_val * (1.0 - dones)

        # Entropy bonus: encourages the network to keep Q-values spread across modes
        # rather than collapsing to a single dominant action.
        probs   = F.softmax(self.online_net(states), dim=-1)
        entropy = -(probs * probs.log()).sum(dim=-1).mean()
        loss    = F.huber_loss(current_q, target_q) - self.entropy_coef * entropy
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.online_net.parameters(), 1.0)
        self.optimizer.step()

        # Soft target update
        for p_online, p_target in zip(
            self.online_net.parameters(), self.target_net.parameters()
        ):
            p_target.data.copy_(self.tau * p_online.data + (1.0 - self.tau) * p_target.data)

        # Decay epsilon
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)
        self.steps_done += 1
        return float(loss.item())

    # ── Persistence ───────────────────────────────────────────────────────────

    def save(self, path: str):
        os.makedirs(path, exist_ok=True)
        torch.save(self.online_net.state_dict(), os.path.join(path, "strategic_online.pt"))
        torch.save(self.target_net.state_dict(), os.path.join(path, "strategic_target.pt"))
        meta = {
            "epsilon":      self.epsilon,
            "steps_done":   self.steps_done,
            "current_mode": self.current_mode,
            "state_dim":    self.state_dim,
            "action_dim":   self.action_dim,
        }
        with open(os.path.join(path, "strategic_meta.json"), "w") as f:
            json.dump(meta, f, indent=2)

    def load(self, path: str):
        self.online_net.load_state_dict(
            torch.load(os.path.join(path, "strategic_online.pt"), map_location=self.device, weights_only=True)
        )
        self.target_net.load_state_dict(
            torch.load(os.path.join(path, "strategic_target.pt"), map_location=self.device, weights_only=True)
        )
        meta_path = os.path.join(path, "strategic_meta.json")
        if os.path.exists(meta_path):
            with open(meta_path) as f:
                meta = json.load(f)
            self.epsilon      = meta.get("epsilon",      self.epsilon)
            self.steps_done   = meta.get("steps_done",   0)
            self.current_mode = meta.get("current_mode", 1)

    def mode_distribution(self) -> dict:
        """Return fraction of time spent in each mode."""
        if not self.mode_history:
            return {0: 0.0, 1: 1.0, 2: 0.0}
        total = len(self.mode_history)
        return {m: self.mode_history.count(m) / total for m in range(self.action_dim)}
