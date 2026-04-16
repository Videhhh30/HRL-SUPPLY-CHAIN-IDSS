"""
ServiceLevelGuard — monitors service level and triggers alerts/mode changes.

Used by HierarchicalAgent to enforce the 75% service level constraint
through the Lagrangian penalty mechanism in the environment.
"""
from collections import deque
import numpy as np


SERVICE_LEVEL_TARGET = 0.75


class ServiceLevelGuard:
    """
    Tracks rolling service level and provides signals for the strategic layer.

    Parameters
    ----------
    window      : rolling window in days (default 30)
    target      : minimum acceptable service level (default 0.75)
    """

    def __init__(self, window: int = 30, target: float = SERVICE_LEVEL_TARGET):
        self.window  = window
        self.target  = target
        self._demand = deque(maxlen=window)
        self._sales  = deque(maxlen=window)

    def update(self, demand: float, sales: float):
        self._demand.append(max(demand, 1e-6))
        self._sales.append(sales)

    def service_level(self) -> float:
        if not self._demand:
            return 1.0
        return float(sum(self._sales) / sum(self._demand))

    def gap(self) -> float:
        return max(0.0, self.target - self.service_level())

    def is_violated(self) -> bool:
        return self.service_level() < self.target

    def suggested_mode(self) -> int:
        """
        Return a suggested strategic mode based on SL status.
          SL >= target + 0.10  → Conservative (0)
          SL >= target - 0.05  → Balanced     (1)
          SL <  target - 0.05  → Aggressive   (2)
        """
        sl = self.service_level()
        if sl >= self.target + 0.10:
            return 0
        elif sl >= self.target - 0.05:
            return 1
        else:
            return 2

    def summary(self) -> dict:
        sl = self.service_level()
        return {
            "service_level": sl,
            "gap":           self.gap(),
            "violated":      sl < self.target,
            "suggested_mode": self.suggested_mode(),
        }

    def reset(self):
        self._demand.clear()
        self._sales.clear()
