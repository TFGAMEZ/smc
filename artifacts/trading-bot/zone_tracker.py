"""
Zone Freshness Tracker
───────────────────────
Tracks how many times a specific price zone has been tested.
Zones decay in strength with each retest:
  0 tests (fresh):   multiplier = 1.0
  1 test:            multiplier = 0.80
  2 tests:           multiplier = 0.50
  3+ tests:          multiplier = 0.0  (zone invalid)
  EXCEPTION: if last candle closes ABOVE zone (for demand) or BELOW (for supply)
             → zone resets to fresh (mitigated zone now becomes new zone).

Persistence: JSON file so zone state survives server restarts.
"""

import json
import os
import threading
from datetime import datetime, timedelta
import pytz

NAIROBI_TZ  = pytz.timezone("Africa/Nairobi")
TRACKER_FILE = os.path.join(os.path.dirname(__file__), "zone_state.json")
ZONE_EXPIRY_DAYS = 30   # Forget zones older than this

_lock  = threading.Lock()
_state: dict = {}    # {zone_key: {tests, last_tested, first_seen}}


def _zone_key(symbol: str, zone_type: str, level: float) -> str:
    """Stable zone identifier."""
    return f"{symbol}:{zone_type}:{round(level, -1):.0f}"


def _load():
    global _state
    try:
        if os.path.exists(TRACKER_FILE):
            with open(TRACKER_FILE) as f:
                data = json.load(f)
            # Purge expired zones
            cutoff = (datetime.now(NAIROBI_TZ) - timedelta(days=ZONE_EXPIRY_DAYS)).isoformat()
            _state = {k: v for k, v in data.items()
                      if v.get("first_seen", "0") >= cutoff}
            return
    except Exception:
        pass
    _state = {}


def _save():
    try:
        with open(TRACKER_FILE, "w") as f:
            json.dump(_state, f, indent=2)
    except Exception:
        pass


_load()


def record_test(symbol: str, zone_type: str, level: float, closed_through: bool = False):
    """
    Record a price test of this zone.
    closed_through=True means candle body closed through the zone (zone consumed/reset).
    """
    key = _zone_key(symbol, zone_type, level)
    now = datetime.now(NAIROBI_TZ).isoformat()
    with _lock:
        if key not in _state:
            _state[key] = {"tests": 0, "first_seen": now, "last_tested": now}
        if closed_through:
            _state[key]["tests"] = 0   # Zone resets
        else:
            _state[key]["tests"] += 1
        _state[key]["last_tested"] = now
        _save()


def get_freshness(symbol: str, zone_type: str, level: float) -> dict:
    """
    Returns:
        tests       : int
        multiplier  : float (1.0 = fresh, 0.8 = once tested, 0.5 = twice, 0.0 = stale)
        is_fresh    : bool
        label       : 'FRESH' | 'ONCE_TESTED' | 'TWICE_TESTED' | 'STALE'
    """
    key = _zone_key(symbol, zone_type, level)
    with _lock:
        info = _state.get(key, {"tests": 0})
    n = info.get("tests", 0)

    if n == 0:
        return {"tests": 0, "multiplier": 1.00, "is_fresh": True,  "label": "FRESH"}
    elif n == 1:
        return {"tests": 1, "multiplier": 0.80, "is_fresh": True,  "label": "ONCE_TESTED"}
    elif n == 2:
        return {"tests": 2, "multiplier": 0.50, "is_fresh": False, "label": "TWICE_TESTED"}
    else:
        return {"tests": n, "multiplier": 0.00, "is_fresh": False, "label": "STALE"}


def get_all_zones() -> dict:
    with _lock:
        return dict(_state)
