"""
Tactical Policy — Dueling DQN with LSTM temporal encoder that acts every day.

Outputs one of 8 discrete order quantities:
  [0, 50, 150, 300, 500, 750, 1000, 1500] units

Input: 14-dim daily state (from SupplyChainEnv.get_tactical_state())
  conditioned by the current strategic mode (embedded and concatenated).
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


ACTION_QUANTITIES = [0, 50, 150, 300, 500, 750, 1000, 1500]


# ─────────────────────────────────────────────────────────────────────────────
# Network
# ─────────────────────────────────────────────────────────────────────────────

class DuelingDQNTactical(nn.Module):
    """
    LSTM encoder → Dueling DQN head.

    The LSTM processes a short sequence of past states for temporal context.
    For single-step inference (online), the hidden state is carried forward.
    """

    def __init__(
        self,
        tactical_state_dim:  int,
        strategic_mode_dim:  int,
        action_dim:          int,
        hidden_dims:         list,
        lstm_hidden:         int = 64,
        lstm_layers:         int = 1,
    ):
        super().__init__()
        self.tactical_state_dim = tactical_state_dim
        self.strategic_mode_dim = strategic_mode_dim
        self.lstm_hidden        = lstm_hidden

        # Strategic mode embedding
        self.mode_embed = nn.Embedding(strategic_mode_dim, 8)

        # Input dimension to LSTM: tactical state + mode embedding
        lstm_input_dim = tactical_state_dim + 8

        self.lstm = nn.LSTM(
            input_size  = lstm_input_dim,
            hidden_size = lstm_hidden,
            num_layers  = lstm_layers,
            batch_first = True,
        )

        # Dense trunk after LSTM
        in_dim = lstm_hidden
        trunk_layers = []
        for h in hidden_dims:
            trunk_layers += [nn.Linear(in_dim, h), nn.LayerNorm(h), nn.ReLU()]
            in_dim = h
        self.trunk = nn.Sequential(*trunk_layers)

        # Dueling heads
        self.value_head = nn.Sequential(
            nn.Linear(in_dim, in_dim // 2), nn.ReLU(),
            nn.Linear(in_dim // 2, 1),
        )
        self.advantage_head = nn.Sequential(
            nn.Linear(in_dim, in_dim // 2), nn.ReLU(),
            nn.Linear(in_dim // 2, action_dim),
        )

        self._hidden = None   # LSTM hidden state (used during rollout)

    def reset_hidden(self, batch_size: int = 1):
        device = next(self.parameters()).device
        self._hidden = (
            torch.zeros(1, batch_size, self.lstm_hidden, device=device),
            torch.zeros(1, batch_size, self.lstm_hidden, device=device),
        )

    def forward(
        self,
        tactical_state: torch.Tensor,   # (B, tactical_state_dim)
        strategic_mode: torch.Tensor,   # (B,) long
        hidden=None,
    ):
        mode_emb = self.mode_embed(strategic_mode)            # (B, 8)
        x = torch.cat([tactical_state, mode_emb], dim=-1)     # (B, lstm_input)
        x = x.unsqueeze(1)                                     # (B, 1, lstm_input)

        if hidden is None:
            lstm_out, new_hidden = self.lstm(x)
        else:
            lstm_out, new_hidden = self.lstm(x, hidden)

        x = lstm_out.squeeze(1)                                # (B, lstm_hidden)
        x = self.trunk(x)

        value     = self.value_head(x)
        advantage = self.advantage_head(x)
        q = value + advantage - advantage.mean(dim=-1, keepdim=True)
        return q, new_hidden


# ─────────────────────────────────────────────────────────────────────────────
# Replay buffer (stores LSTM-compatible transitions)
# ─────────────────────────────────────────────────────────────────────────────

class TacticalReplayBuffer:
    def __init__(self, capacity: int = 50_000):
        self.buf = deque(maxlen=capacity)

    def push(self, state, mode, action, reward, next_state, next_mode, done):
        self.buf.append((
            np.array(state,      dtype=np.float32),
            int(mode),
            int(action),
            float(reward),
            np.array(next_state, dtype=np.float32),
            int(next_mode),
            float(done),
        ))

    def sample(self, batch_size: int):
        batch = random.sample(self.buf, batch_size)
        states, modes, actions, rewards, next_states, next_modes, dones = zip(*batch)
        return (
            np.stack(states),
            np.array(modes),
            np.array(actions),
            np.array(rewards,     dtype=np.float32),
            np.stack(next_states),
            np.array(next_modes),
            np.array(dones,       dtype=np.float32),
        )

    def __len__(self):
        return len(self.buf)


# ─────────────────────────────────────────────────────────────────────────────
# Agent
# ─────────────────────────────────────────────────────────────────────────────

class TacticalPolicy:
    """
    Double DQN agent for the managerial (tactical) layer.

    Parameters
    ----------
    tactical_state_dim  : 14
    strategic_mode_dim  : 3
    action_dim          : 8
    hidden_dims         : [256, 128, 64]
    """

    def __init__(
        self,
        tactical_state_dim:  int   = 14,
        strategic_mode_dim:  int   = 3,
        action_dim:          int   = 8,
        hidden_dims:         list  = None,
        lr:                  float = 3e-4,
        gamma:               float = 0.99,
        tau:                 float = 0.005,
        epsilon:             float = 1.0,
        epsilon_min:         float = 0.05,
        epsilon_decay:       float = 0.998,
        batch_size:          int   = 64,
        buffer_capacity:     int   = 50_000,
        lstm_hidden:         int   = 64,
        device:              str   = None,
    ):
        if hidden_dims is None:
            hidden_dims = [256, 128, 64]

        self.tactical_state_dim = tactical_state_dim
        self.strategic_mode_dim = strategic_mode_dim
        self.action_dim         = action_dim
        self.gamma              = gamma
        self.tau                = tau
        self.epsilon            = epsilon
        self.epsilon_min        = epsilon_min
        self.epsilon_decay      = epsilon_decay
        self.batch_size         = batch_size

        self.device = torch.device(
            device if device else ("cuda" if torch.cuda.is_available() else "cpu")
        )

        self.online_net = DuelingDQNTactical(
            tactical_state_dim, strategic_mode_dim, action_dim,
            hidden_dims, lstm_hidden
        ).to(self.device)

        self.target_net = DuelingDQNTactical(
            tactical_state_dim, strategic_mode_dim, action_dim,
            hidden_dims, lstm_hidden
        ).to(self.device)
        self.target_net.load_state_dict(self.online_net.state_dict())
        self.target_net.eval()

        self.optimizer = optim.Adam(self.online_net.parameters(), lr=lr)
        self.buffer    = TacticalReplayBuffer(buffer_capacity)

        self.steps_done     = 0
        self._hidden        = None   # LSTM hidden state for rollout

    # ── Action selection ──────────────────────────────────────────────────────

    def reset_episode(self):
        """Reset LSTM hidden state at episode start."""
        device = self.device
        self._hidden = (
            torch.zeros(1, 1, self.online_net.lstm_hidden, device=device),
            torch.zeros(1, 1, self.online_net.lstm_hidden, device=device),
        )

    def _detach_hidden(self, hidden):
        """Detach LSTM hidden state to prevent unbounded computation graph growth."""
        if hidden is None:
            return None
        return (hidden[0].detach(), hidden[1].detach())

    def select_action(
        self,
        state:          np.ndarray,
        strategic_mode: int,
        eval_mode:      bool = False,
    ) -> int:
        """Epsilon-greedy action selection (carries LSTM hidden state)."""
        with torch.no_grad():
            s = torch.FloatTensor(state).unsqueeze(0).to(self.device)
            m = torch.LongTensor([strategic_mode]).to(self.device)
            q, new_hidden = self.online_net(s, m, self._hidden)
            # Always detach to prevent memory leak across episode steps
            self._hidden = self._detach_hidden(new_hidden)

        if not eval_mode and random.random() < self.epsilon:
            return random.randrange(self.action_dim)
        return int(q.argmax(dim=1).item())

    # ── Learning ──────────────────────────────────────────────────────────────

    def store(self, state, mode, action, reward, next_state, next_mode, done):
        self.buffer.push(state, mode, action, reward, next_state, next_mode, done)

    def update(self) -> float | None:
        if len(self.buffer) < self.batch_size:
            return None

        states, modes, actions, rewards, next_states, next_modes, dones = \
            self.buffer.sample(self.batch_size)

        states      = torch.FloatTensor(states).to(self.device)
        modes       = torch.LongTensor(modes).to(self.device)
        actions     = torch.LongTensor(actions).unsqueeze(1).to(self.device)
        rewards     = torch.FloatTensor(rewards).unsqueeze(1).to(self.device)
        next_states = torch.FloatTensor(next_states).to(self.device)
        next_modes  = torch.LongTensor(next_modes).to(self.device)
        dones       = torch.FloatTensor(dones).unsqueeze(1).to(self.device)

        # Current Q (no hidden state — batch training ignores temporal context)
        current_q, _ = self.online_net(states, modes)
        current_q = current_q.gather(1, actions)

        # Double DQN target
        with torch.no_grad():
            next_q_online, _ = self.online_net(next_states, next_modes)
            next_actions      = next_q_online.argmax(dim=1, keepdim=True)
            next_q_target, _  = self.target_net(next_states, next_modes)
            target_q_val      = next_q_target.gather(1, next_actions)
            target_q          = rewards + self.gamma * target_q_val * (1.0 - dones)

        loss = F.huber_loss(current_q, target_q)
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.online_net.parameters(), 1.0)
        self.optimizer.step()

        # Soft target update
        for p_online, p_target in zip(
            self.online_net.parameters(), self.target_net.parameters()
        ):
            p_target.data.copy_(self.tau * p_online.data + (1.0 - self.tau) * p_target.data)

        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)
        self.steps_done += 1
        return float(loss.item())

    # ── Persistence ───────────────────────────────────────────────────────────

    def save(self, path: str):
        os.makedirs(path, exist_ok=True)
        torch.save(self.online_net.state_dict(), os.path.join(path, "tactical_online.pt"))
        torch.save(self.target_net.state_dict(), os.path.join(path, "tactical_target.pt"))
        meta = {
            "epsilon":    self.epsilon,
            "steps_done": self.steps_done,
            "tactical_state_dim": self.tactical_state_dim,
            "strategic_mode_dim": self.strategic_mode_dim,
            "action_dim": self.action_dim,
        }
        with open(os.path.join(path, "tactical_meta.json"), "w") as f:
            json.dump(meta, f, indent=2)

    def load(self, path: str):
        self.online_net.load_state_dict(
            torch.load(os.path.join(path, "tactical_online.pt"), map_location=self.device, weights_only=True)
        )
        self.target_net.load_state_dict(
            torch.load(os.path.join(path, "tactical_target.pt"), map_location=self.device, weights_only=True)
        )
        meta_path = os.path.join(path, "tactical_meta.json")
        if os.path.exists(meta_path):
            with open(meta_path) as f:
                meta = json.load(f)
            self.epsilon    = meta.get("epsilon", self.epsilon)
            self.steps_done = meta.get("steps_done", 0)
