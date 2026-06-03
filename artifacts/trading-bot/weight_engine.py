"""
Dynamic Strategy Weight Engine
───────────────────────────────
Manages per-strategy-type (A/B/C/D) weights that evolve based on backtest performance.
Weights are persisted to JSON so they survive restarts.

Weight update rules:
  - Update only after ≥30 trades per type
  - Rolling window: last 50–100 trades
  - Max change per cycle: ±10%
  - Hard bounds: [0.7, 1.3]
  - Expectancy = win_rate × avg_rr − loss_rate

Regime multipliers adjust final scoring:
  TREND_UP / TREND_DOWN → boost Type B (+20%), Type C (+20%)
  RANGE                 → boost Type D (+20%)
  TRANSITION            → boost Type A (+20%)
"""

import json
import os
import threading
from datetime import datetime

WEIGHT_FILE = os.path.join(os.path.dirname(__file__), "strategy_weights.json")

DEFAULT_WEIGHTS = {"A": 1.0, "B": 1.0, "C": 1.0, "D": 1.0}

REGIME_MULTIPLIERS = {
    "TREND_UP":   {"A": 0.90, "B": 1.20, "C": 1.20, "D": 0.80},
    "TREND_DOWN": {"A": 0.90, "B": 1.20, "C": 1.20, "D": 0.80},
    "RANGE":      {"A": 1.00, "B": 0.80, "C": 0.90, "D": 1.20},
    "TRANSITION": {"A": 1.20, "B": 1.00, "C": 1.00, "D": 1.00},
    "NEUTRAL":    {"A": 1.00, "B": 1.00, "C": 1.00, "D": 1.00},
}

WEIGHT_MIN   = 0.70
WEIGHT_MAX   = 1.30
MAX_CHANGE   = 0.10
MIN_SAMPLE   = 30
WINDOW_SIZE  = 100

_lock = threading.Lock()


def _load() -> dict:
    try:
        if os.path.exists(WEIGHT_FILE):
            with open(WEIGHT_FILE) as f:
                data = json.load(f)
                # Ensure all keys exist
                for k in "ABCD":
                    data.setdefault(k, 1.0)
                return data
    except Exception:
        pass
    return dict(DEFAULT_WEIGHTS)


def _save(weights: dict):
    try:
        weights["_updated"] = datetime.utcnow().isoformat()
        with open(WEIGHT_FILE, "w") as f:
            json.dump(weights, f, indent=2)
    except Exception:
        pass


class WeightEngine:
    def __init__(self):
        with _lock:
            self._w = _load()

    def get_strategy_weight(self, strategy_type: str) -> float:
        with _lock:
            return float(self._w.get(strategy_type, 1.0))

    def get_regime_multiplier(self, strategy_type: str, regime: str) -> float:
        rm = REGIME_MULTIPLIERS.get(regime, REGIME_MULTIPLIERS["NEUTRAL"])
        return rm.get(strategy_type, 1.0)

    def get_all_weights(self) -> dict:
        with _lock:
            return {k: round(self._w.get(k, 1.0), 4) for k in "ABCD"}

    def update_from_stats(self, perf_stats: dict):
        """
        Update weights based on rolling performance statistics from journal.
        perf_stats = {"by_type": {"A": {"winrate", "avg_rr", "expectancy", "trades"}, ...}}
        """
        by_type = perf_stats.get("by_type", {})
        with _lock:
            weights = dict(self._w)
            changed = False
            for st in "ABCD":
                info = by_type.get(st, {})
                n = info.get("trades", 0)
                if n < MIN_SAMPLE:
                    continue

                exp_now  = info.get("expectancy", 0)
                w_cur    = weights.get(st, 1.0)

                # Expectancy-based adjustment
                if exp_now > 0.2:
                    delta = min(MAX_CHANGE, exp_now * 0.05)
                    w_new = min(WEIGHT_MAX, w_cur + delta)
                elif exp_now < -0.1:
                    delta = min(MAX_CHANGE, abs(exp_now) * 0.05)
                    w_new = max(WEIGHT_MIN, w_cur - delta)
                else:
                    continue   # near-zero expectancy → no change

                if abs(w_new - w_cur) > 0.001:
                    weights[st] = round(w_new, 4)
                    changed = True

            if changed:
                self._w = weights
                _save(weights)

    def get_dynamic_threshold(self, overall_winrate: float) -> float:
        """
        Adaptive scoring threshold.
        Base = 8. Lowers if win rate > 60%, raises if < 50%.
        """
        if overall_winrate > 60:
            return max(6.5, 8.0 - (overall_winrate - 60) * 0.05)
        elif overall_winrate < 50:
            return min(10.0, 8.0 + (50 - overall_winrate) * 0.10)
        return 8.0


# Singleton
weight_engine = WeightEngine()
