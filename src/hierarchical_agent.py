"""
HierarchicalAgent — the "two-brain" coordinator.

  Every 30 days  → asks StrategicPolicy for a mode (Conservative/Balanced/Aggressive)
  Every day      → asks TacticalPolicy for an order quantity

The agent also accumulates strategic-level rewards (sum of daily rewards over
the 30-day window) and trains the strategic policy at each mode-switch.
"""
import os
import json

import numpy as np

from strategic_policy import StrategicPolicy
from tactical_policy import TacticalPolicy


class HierarchicalAgent:
    """
    Two-layer hierarchical DQN for supply chain inventory optimisation.

    Parameters
    ----------
    strategic_policy          : StrategicPolicy instance
    tactical_policy           : TacticalPolicy instance
    strategic_decision_interval : days between strategic updates (default 30)
    """

    def __init__(
        self,
        strategic_policy:            StrategicPolicy,
        tactical_policy:             TacticalPolicy,
        strategic_decision_interval: int = 30,
    ):
        self.strategic_policy            = strategic_policy
        self.tactical_policy             = tactical_policy
        self.strategic_decision_interval = strategic_decision_interval

        self.timestep           = 0
        self.current_mode       = 1     # Balanced at start
        self.mode_changes       = 0

        # Accumulators for the strategic layer's 30-day reward
        self._strategic_reward_acc  = 0.0
        self._strategic_state_start = None   # state at the start of the window
        self._prev_mode             = 1

        # Episode statistics
        self.episode_rewards    = []
        self.episode_modes      = []

    # ─────────────────────────────────────────────────────────────────────────
    # Core interface
    # ─────────────────────────────────────────────────────────────────────────

    def begin_episode(self, env):
        """Call at the start of each episode."""
        self.timestep               = 0
        self._strategic_reward_acc  = 0.0
        self._strategic_state_start = env.get_strategic_state()
        self._prev_mode             = self.current_mode
        self.tactical_policy.reset_episode()

        # Pick initial strategic mode
        self.current_mode = self.strategic_policy.select_mode(
            self._strategic_state_start, eval_mode=False
        )
        env.set_strategic_mode(self.current_mode)

    def select_action(
        self,
        tactical_state: np.ndarray,
        timestep:       int  = None,
        eval_mode:      bool = False,
    ) -> int:
        """
        Select a daily order-quantity action index.
        Also triggers strategic updates every 30 steps.

        Note: This simplified signature is kept for compatibility with main.py.
        During training use step() instead.
        """
        return self.tactical_policy.select_action(
            tactical_state, self.current_mode, eval_mode=eval_mode
        )

    def step(self, env, eval_mode: bool = False):
        """
        Perform one full day:
          1. Select tactical action
          2. Apply to environment
          3. Store tactical transition
          4. Every 30 days: store strategic transition & pick new mode
          5. Train both networks

        Returns
        -------
        obs, reward, done, info
        """
        tac_state = env.get_tactical_state()

        # Tactical action
        action = self.tactical_policy.select_action(
            tac_state, self.current_mode, eval_mode=eval_mode
        )

        next_obs, reward, done, truncated, info = env.step(action)

        next_tac_state  = env.get_tactical_state()
        next_mode       = self.current_mode

        # Store tactical transition
        self.tactical_policy.store(
            tac_state, self.current_mode,
            action, reward,
            next_tac_state, next_mode,
            float(done or truncated),
        )

        # Accumulate strategic reward
        self._strategic_reward_acc += reward
        self.timestep              += 1

        # ── Strategic update every 30 days ───────────────────────────────────
        strategic_trained = False
        if self.timestep % self.strategic_decision_interval == 0 or done:
            strategic_state_end = env.get_strategic_state()

            # Store strategic transition
            self.strategic_policy.store(
                self._strategic_state_start,
                self._prev_mode,
                self._strategic_reward_acc,
                strategic_state_end,
                float(done),
            )

            # Pick next mode (unless terminal)
            if not done:
                new_mode = self.strategic_policy.select_mode(
                    strategic_state_end, eval_mode=eval_mode
                )
                if new_mode != self.current_mode:
                    self.mode_changes += 1
                self.current_mode = new_mode
                env.set_strategic_mode(self.current_mode)

            # Reset accumulators
            self._strategic_state_start = strategic_state_end
            self._prev_mode             = self.current_mode
            self._strategic_reward_acc  = 0.0
            strategic_trained           = True

        # Train
        tac_loss      = None
        strategic_loss = None
        if not eval_mode:
            tac_loss       = self.tactical_policy.update()
            if strategic_trained:
                strategic_loss = self.strategic_policy.update()

        info["tac_loss"]       = tac_loss
        info["strategic_loss"] = strategic_loss
        info["strategic_mode"] = self.current_mode
        info["mode_changes"]   = self.mode_changes

        return next_obs, reward, done or truncated, info

    # ─────────────────────────────────────────────────────────────────────────
    # Persistence
    # ─────────────────────────────────────────────────────────────────────────

    def save_checkpoint(self, path: str):
        os.makedirs(path, exist_ok=True)
        self.strategic_policy.save(path)
        self.tactical_policy.save(path)
        meta = {
            "timestep":     self.timestep,
            "current_mode": self.current_mode,
            "mode_changes": self.mode_changes,
        }
        with open(os.path.join(path, "agent_meta.json"), "w") as f:
            json.dump(meta, f, indent=2)

    def load_checkpoint(self, path: str):
        self.strategic_policy.load(path)
        self.tactical_policy.load(path)
        meta_path = os.path.join(path, "agent_meta.json")
        if os.path.exists(meta_path):
            with open(meta_path) as f:
                meta = json.load(f)
            self.timestep     = meta.get("timestep",     0)
            self.current_mode = meta.get("current_mode", 1)
            self.mode_changes = meta.get("mode_changes", 0)
