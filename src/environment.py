"""
SupplyChainEnv — Gymnasium-based environment for HRL IDSS.

State space (14-dim):
  0  price               (normalised)
  1  demand              (normalised)
  2  stock_level         (normalised)
  3  lead_time           (normalised)
  4  shipping_cost       (normalised)
  5  manufacturing_cost  (normalised)
  6  defect_rate         (normalised)
  7  total_costs         (normalised)
  8  order_qty_prev      (normalised)
  9  holiday_signal      (0/1)
  10 safety_buffer       (inventory / recent_demand_mean)
  11 demand_volatility   (CV over rolling window)
  12 stockout_rate       (recent stockout fraction)
  13 strategic_mode      (0=Conservative, 1=Balanced, 2=Aggressive, /2 normalised)

Actions (8 discrete):
  0→0, 1→50, 2→150, 3→300, 4→500, 5→750, 6→1000, 7→1500 units

Reward:
  R = Profit - (lambda * service_level_gap) - warehouse_penalty

  Profit            = revenue - holding_cost - procurement_cost - stockout_cost
  service_level_gap = max(0, TARGET_SL - current_sl)
  lambda            = adaptive Lagrangian multiplier (increases when SL<target)
  warehouse_penalty = excess inventory charge
"""
import numpy as np
import pandas as pd
import gymnasium as gym
from gymnasium import spaces
import os


ACTION_QUANTITIES = [0, 50, 150, 300, 500, 750, 1000, 1500]

# Reward / cost constants
PRICE_PER_UNIT     = 12.0   # selling price
HOLDING_COST_RATE  = 0.02   # per unit per day
STOCKOUT_PENALTY   = 8.0    # per unit of unmet demand
PROCUREMENT_BASE   = 5.0    # base procurement cost per unit ordered
WAREHOUSE_CAPACITY = 3000   # units; excess triggers penalty
WAREHOUSE_OVERAGE  = 0.05   # per unit per day above capacity

SERVICE_LEVEL_TARGET = 0.75
LAMBDA_INIT          = 0.5
LAMBDA_ALPHA         = 0.01  # Lagrangian update rate
LAMBDA_MAX           = 10.0

BROWNIAN_SIGMA = 0.05  # demand noise scale
VOLATILITY_WINDOW = 7
STOCKOUT_WINDOW   = 14


class SupplyChainEnv(gym.Env):
    """Single-product supply chain environment backed by Walmart M5 data."""

    metadata = {"render_modes": []}

    def __init__(
        self,
        data_path: str = "data/processed/processed_data_m5.csv",
        scaler_path: str = None,
        enable_hierarchical: bool = True,
        seed: int = 42,
    ):
        super().__init__()
        self.enable_hierarchical = enable_hierarchical
        self.rng = np.random.default_rng(seed)

        # ── Load data ────────────────────────────────────────────────────────
        if not os.path.isabs(data_path):
            base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            data_path = os.path.join(base, data_path)

        self.df = pd.read_csv(data_path)
        self._preprocess()
        self.n_rows = len(self.df)

        # ── Spaces ───────────────────────────────────────────────────────────
        self.action_space      = spaces.Discrete(len(ACTION_QUANTITIES))
        self.observation_space = spaces.Box(
            low=-5.0, high=5.0, shape=(14,), dtype=np.float32
        )

        # ── Internal state ───────────────────────────────────────────────────
        self.current_step    = 0
        self.inventory       = 500.0
        self.strategic_mode  = 1          # default: Balanced
        self.lambda_val      = LAMBDA_INIT

        self.demand_history  = []
        self.sales_history   = []
        self.revenue_history = []
        self.cost_history    = []
        self.inventory_history = []

        # Service level tracking
        self._sl_numerator   = 0.0
        self._sl_denominator = 0.0

    # ─────────────────────────────────────────────────────────────────────────
    # Preprocessing helpers
    # ─────────────────────────────────────────────────────────────────────────

    def _preprocess(self):
        df = self.df
        # Rename for consistency
        rename_map = {
            "Number of products sold": "demand",
            "Stock levels":            "stock",
            "Lead times":              "lead_time",
            "Order quantities":        "order_qty",
            "Shipping costs":          "shipping_cost",
            "Manufacturing costs":     "manufacturing_cost",
            "Defect rates":            "defect_rate",
            "Costs":                   "total_costs",
        }
        df = df.rename(columns=rename_map)

        # Holiday signal: 1 if an event is happening (Event_None == False)
        if "Event_None" in df.columns:
            df["holiday"] = (~df["Event_None"].astype(bool)).astype(float)
        else:
            df["holiday"] = 0.0

        self.df = df.reset_index(drop=True)

    def _row(self, idx: int) -> dict:
        r = self.df.iloc[idx]
        return {
            "price":              float(r.get("Price", 0.0)),
            "demand":             float(r.get("demand", 0.0)),
            "stock":              float(r.get("stock", 0.0)),
            "lead_time":          float(r.get("lead_time", 0.0)),
            "shipping_cost":      float(r.get("shipping_cost", 0.0)),
            "manufacturing_cost": float(r.get("manufacturing_cost", 0.0)),
            "defect_rate":        float(r.get("defect_rate", 0.0)),
            "total_costs":        float(r.get("total_costs", 0.0)),
            "order_qty":          float(r.get("order_qty", 0.0)),
            "holiday":            float(r.get("holiday", 0.0)),
        }

    # ─────────────────────────────────────────────────────────────────────────
    # Demand simulation
    # ─────────────────────────────────────────────────────────────────────────

    def _realised_demand(self, base_demand_norm: float, holiday: float) -> float:
        """Convert normalised demand signal to real units with stochastics."""
        # Inverse-transform from z-score to raw units (approximate scale)
        raw = base_demand_norm * 50.0 + 80.0     # ~N(80, 50)
        raw = max(0.0, raw)

        # Holiday multiplier (up to +40% spike)
        if holiday > 0.5:
            raw *= (1.0 + 0.4 * holiday)

        # Brownian motion noise
        noise = self.rng.normal(0.0, BROWNIAN_SIGMA * raw)
        raw = max(0.0, raw + noise)
        return raw

    # ─────────────────────────────────────────────────────────────────────────
    # State construction
    # ─────────────────────────────────────────────────────────────────────────

    def get_tactical_state(self) -> np.ndarray:
        """Return the 14-dimensional observation vector."""
        idx = min(self.current_step, self.n_rows - 1)
        row = self._row(idx)

        # Derived signals
        recent_demand = (
            np.mean(self.demand_history[-VOLATILITY_WINDOW:])
            if self.demand_history else 80.0
        )
        safety_buffer = self.inventory / max(1.0, recent_demand)
        safety_buffer = np.clip(safety_buffer, 0.0, 5.0)

        if len(self.demand_history) >= 2:
            dh = np.array(self.demand_history[-VOLATILITY_WINDOW:])
            demand_vol = float(np.std(dh) / (np.mean(dh) + 1e-8))
        else:
            demand_vol = 0.0
        demand_vol = np.clip(demand_vol, 0.0, 3.0)

        if self.demand_history:
            stockout_hist = np.array(self.sales_history[-STOCKOUT_WINDOW:])
            demand_hist   = np.array(self.demand_history[-STOCKOUT_WINDOW:])
            mask = demand_hist > 1e-6
            if mask.any():
                stockout_rate = float(
                    np.mean(stockout_hist[mask] < demand_hist[mask])
                )
            else:
                stockout_rate = 0.0
        else:
            stockout_rate = 0.0

        state = np.array([
            row["price"],
            row["demand"],
            row["stock"],
            row["lead_time"],
            row["shipping_cost"],
            row["manufacturing_cost"],
            row["defect_rate"],
            row["total_costs"],
            row["order_qty"],
            row["holiday"],
            safety_buffer,
            demand_vol,
            stockout_rate,
            self.strategic_mode / 2.0,   # normalise to [0, 1]
        ], dtype=np.float32)

        return np.clip(state, -5.0, 5.0)

    def get_strategic_state(self) -> np.ndarray:
        """Return a 7-dim summary of the last 30 days for the strategic brain."""
        window = 30
        if not self.demand_history:
            return np.zeros(7, dtype=np.float32)

        dh = np.array(self.demand_history[-window:])
        rh = np.array(self.revenue_history[-window:]) if self.revenue_history else np.zeros(1)
        ch = np.array(self.cost_history[-window:])    if self.cost_history    else np.zeros(1)
        ih = np.array(self.inventory_history[-window:]) if self.inventory_history else np.array([self.inventory])

        mean_demand    = float(np.mean(dh)) / 200.0        # normalise
        mean_inventory = float(np.mean(ih)) / WAREHOUSE_CAPACITY
        mean_revenue   = float(np.mean(rh)) / 1000.0
        mean_cost      = float(np.mean(ch)) / 1000.0
        service_level  = self._current_service_level()

        # Trend: slope of linear fit over window
        if len(dh) >= 2:
            x = np.arange(len(dh))
            demand_trend = float(np.polyfit(x, dh, 1)[0]) / 10.0
        else:
            demand_trend = 0.0

        if len(ch) >= 2:
            x = np.arange(len(ch))
            cost_trend = float(np.polyfit(x, ch, 1)[0]) / 10.0
        else:
            cost_trend = 0.0

        state = np.array([
            mean_demand,
            mean_inventory,
            mean_revenue,
            mean_cost,
            service_level,
            demand_trend,
            cost_trend,
        ], dtype=np.float32)
        return np.clip(state, -5.0, 5.0)

    # ─────────────────────────────────────────────────────────────────────────
    # Service level
    # ─────────────────────────────────────────────────────────────────────────

    def _current_service_level(self) -> float:
        if self._sl_denominator < 1e-6:
            return 1.0
        return float(self._sl_numerator / self._sl_denominator)

    # ─────────────────────────────────────────────────────────────────────────
    # Gym API
    # ─────────────────────────────────────────────────────────────────────────

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self.rng = np.random.default_rng(seed)

        # Randomise start within first 70% of data (leave hold-out)
        max_start = int(self.n_rows * 0.7)
        self.current_step = int(self.rng.integers(0, max(1, max_start - 60)))

        self.inventory        = float(self.rng.integers(200, 800))
        self.strategic_mode   = 1
        self.lambda_val       = LAMBDA_INIT

        self.demand_history   = []
        self.sales_history    = []
        self.revenue_history  = []
        self.cost_history     = []
        self.inventory_history = []

        self._sl_numerator    = 0.0
        self._sl_denominator  = 0.0

        return self.get_tactical_state(), {}

    def step(self, action: int):
        assert self.action_space.contains(action), f"Invalid action {action}"

        order_qty = ACTION_QUANTITIES[action]
        idx       = min(self.current_step, self.n_rows - 1)
        row       = self._row(idx)

        # ── Demand realisation ──────────────────────────────────────────────
        demand = self._realised_demand(row["demand"], row["holiday"])

        # ── Inventory update ────────────────────────────────────────────────
        self.inventory += order_qty
        units_sold      = min(self.inventory, demand)
        stockout        = max(0.0, demand - units_sold)
        self.inventory  = max(0.0, self.inventory - units_sold)

        # ── Revenue & costs ─────────────────────────────────────────────────
        revenue          = units_sold * PRICE_PER_UNIT
        holding_cost     = self.inventory * HOLDING_COST_RATE
        procurement_cost = order_qty * (PROCUREMENT_BASE
                           + abs(row["manufacturing_cost"])
                           + abs(row["shipping_cost"])) * 0.1
        stockout_cost    = stockout * STOCKOUT_PENALTY

        # Strategic mode adjusts cost weights.
        # Each mode has exactly ONE benefit and ONE matching cost so that a
        # demand-state-dependent crossover makes each mode optimal in specific conditions:
        #
        #   Conservative  → cheap to hold less stock, expensive if you stockout
        #                   optimal when: demand is LOW or predictable
        #   Balanced      → no adjustment (neutral baseline)
        #   Aggressive    → cheap to miss a few units, expensive to hold a large buffer
        #                   optimal when: demand is HIGH or volatile
        #
        # No procurement multipliers — they create universal bias regardless of demand.
        if self.strategic_mode == 0:    # Conservative
            holding_cost  *= 0.7        # benefit : lean inventory is cheap
            stockout_cost *= 1.5        # cost    : under-stocking is penalised
        elif self.strategic_mode == 2:  # Aggressive
            stockout_cost *= 0.7        # benefit : a missed unit is cheap
            holding_cost  *= 1.5        # cost    : carrying a large buffer is penalised

        profit = revenue - holding_cost - procurement_cost - stockout_cost

        # Mode-aware Lagrangian scaling: Conservative explicitly tolerates SL < target,
        # Aggressive feels the SL constraint more strongly.
        lambda_scale = [0.4, 1.0, 1.6][self.strategic_mode]

        # ── Service level ───────────────────────────────────────────────────
        self._sl_numerator   += units_sold
        self._sl_denominator += max(demand, 1e-6)
        sl = self._current_service_level()

        # ── Lagrangian update ───────────────────────────────────────────────
        sl_gap = max(0.0, SERVICE_LEVEL_TARGET - sl)
        self.lambda_val = np.clip(
            self.lambda_val + LAMBDA_ALPHA * sl_gap,
            0.0, LAMBDA_MAX
        )

        # ── Warehouse penalty ───────────────────────────────────────────────
        excess            = max(0.0, self.inventory - WAREHOUSE_CAPACITY)
        warehouse_penalty = excess * WAREHOUSE_OVERAGE

        # ── Reward ──────────────────────────────────────────────────────────
        reward = (profit - lambda_scale * self.lambda_val * sl_gap - warehouse_penalty) / 1000.0

        # ── History ─────────────────────────────────────────────────────────
        self.demand_history.append(demand)
        self.sales_history.append(units_sold)
        self.revenue_history.append(revenue)
        self.cost_history.append(holding_cost + procurement_cost + stockout_cost)
        self.inventory_history.append(self.inventory)

        # ── Advance ─────────────────────────────────────────────────────────
        self.current_step += 1
        done = self.current_step >= self.n_rows

        info = {
            "demand":          demand,
            "units_sold":      units_sold,
            "stockout":        stockout,
            "inventory":       self.inventory,
            "revenue":         revenue,
            "profit":          profit,
            "service_level":   sl,
            "lambda":          self.lambda_val,
            "strategic_mode":  self.strategic_mode,
        }

        obs = self.get_tactical_state()
        return obs, float(reward), done, False, info

    def set_strategic_mode(self, mode: int):
        """Called by HierarchicalAgent every 30 days."""
        assert mode in (0, 1, 2), f"Strategic mode must be 0/1/2, got {mode}"
        self.strategic_mode = mode

    def render(self):
        sl = self._current_service_level()
        print(
            f"Step {self.current_step:4d} | Inv {self.inventory:7.1f} "
            f"| SL {sl:.2%} | λ {self.lambda_val:.3f} "
            f"| Mode {['CON','BAL','AGG'][self.strategic_mode]}"
        )
