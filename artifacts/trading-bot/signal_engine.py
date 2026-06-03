"""
Multi-Timeframe SMC Signal Engine (XAUUSD Primary)
────────────────────────────────────────────────────
Hierarchy: 4H (authority) → 1H (refinement) → 15M (confirmation)

Strategy Types:
  A — Liquidity Sweep Reversal    (sweep HTF high/low → ChoCH → HTF zone)
  B — Trend Continuation Pullback (4H trend → 1H zone pullback → 15M confirm)
  C — Break & Retest Continuation (BOS on 4H/1H → retest → continuation)
  D — Range Extremes Reversal     (HTF range → price at extreme → reversal)

Scoring (max ~17 base):
  4H zone alignment / BOS/ChoCH         = 3 pts
  1H S/D zone alignment                 = 2 pts
  15M confirmation (BOS/rejection/sweep)= 2 pts
  Liquidity sweep confirmation          = 3 pts
  Trend alignment with HTF bias         = 1 pt
  Displacement candle after BOS         = 2 pts
  Session: London +2 / NY +1 / Asia -2  = variable
  Market condition match                = 2 pts

Final score = base × strategy_weight × regime_weight × zone_freshness
Min threshold = 8 (dynamic)
"""

import hashlib
import numpy as np
import pandas as pd
from datetime import datetime
import pytz

from smc_engine   import fetch_ohlcv, resample_to_4h, NAIROBI_TZ
from zone_tracker import get_freshness, record_test
from weight_engine import weight_engine

# ─── SESSIONS ────────────────────────────────────────────────────────────────
SESSIONS = {
    "London":   (8.0,  11.0),
    "New York": (15.0, 18.0),
    "Asia":     (2.0,   5.0),
}

SESSION_SCORES = {"London": 2, "New York": 1, "Asia": -2, "Off-Session": 0}


def _current_session() -> tuple[str, int]:
    now = datetime.now(NAIROBI_TZ)
    h   = now.hour + now.minute / 60.0
    for name, (s, e) in SESSIONS.items():
        if s <= h < e:
            return name, SESSION_SCORES[name]
    return "Off-Session", 0


# ─── SWING DETECTION ─────────────────────────────────────────────────────────

def _swings(df: pd.DataFrame, left: int = 3) -> tuple[list, list]:
    """Return list of (index, price) for swing highs and swing lows."""
    sh, sl = [], []
    n = len(df)
    for i in range(left, n - left):
        h = df["high"].iloc
        l = df["low"].iloc
        if h[i] == df["high"].iloc[i-left:i+left+1].max():
            sh.append((i, float(h[i])))
        if l[i] == df["low"].iloc[i-left:i+left+1].min():
            sl.append((i, float(l[i])))
    return sh, sl


def _atr(df: pd.DataFrame, period: int = 14) -> float:
    hi, lo, cl = df["high"], df["low"], df["close"].shift(1)
    tr = pd.concat([hi-lo, (hi-cl).abs(), (lo-cl).abs()], axis=1).max(axis=1)
    series = tr.rolling(period).mean()
    val = series.iloc[-1]
    return float(val) if not pd.isna(val) else float(df["high"].iloc[-1] - df["low"].iloc[-1])


# ─── 4H BIAS & REGIME ────────────────────────────────────────────────────────

def detect_4h_bias_and_regime(df_4h: pd.DataFrame) -> dict:
    """
    Returns bias (BULLISH/BEARISH/NEUTRAL) and regime (TREND_UP/TREND_DOWN/RANGE/TRANSITION).
    Uses last 2 swing highs and lows.
    """
    result = {"bias": "NEUTRAL", "regime": "TRANSITION",
              "last_sh": None, "last_sl": None}
    if len(df_4h) < 20:
        return result

    sh, sl = _swings(df_4h, left=4)
    if len(sh) < 2 or len(sl) < 2:
        return result

    last_sh, prev_sh = sh[-1][1], sh[-2][1]
    last_sl, prev_sl = sl[-1][1], sl[-2][1]
    result["last_sh"] = last_sh
    result["last_sl"] = last_sl

    hh = last_sh > prev_sh
    hl = last_sl > prev_sl
    lh = last_sh < prev_sh
    ll = last_sl < prev_sl

    if hh and hl:
        result["bias"]   = "BULLISH"
        result["regime"] = "TREND_UP"
    elif lh and ll:
        result["bias"]   = "BEARISH"
        result["regime"] = "TREND_DOWN"
    elif hh and ll or lh and hl:
        result["bias"]   = "NEUTRAL"
        result["regime"] = "TRANSITION"
    else:
        # Check for range: ATR vs price range
        last20   = df_4h.tail(20)
        rng_pct  = (last20["high"].max() - last20["low"].min()) / last20["close"].mean() * 100
        atr_pct  = _atr(last20) / last20["close"].mean() * 100
        if rng_pct < 4.5 and atr_pct < 0.8:
            result["bias"]   = "NEUTRAL"
            result["regime"] = "RANGE"
        else:
            result["bias"]   = "NEUTRAL"
            result["regime"] = "TRANSITION"

    return result


# ─── S/D ZONE DETECTION ──────────────────────────────────────────────────────

def _find_sd_zones(df: pd.DataFrame, current_price: float, max_zones: int = 6) -> list[dict]:
    """
    Detect Supply & Demand zones from impulse-base-impulse patterns.
    Returns list of zones sorted by distance to current_price.
    """
    if len(df) < 15:
        return []

    bodies    = (df["close"] - df["open"]).abs()
    avg_body  = bodies.rolling(10, min_periods=5).mean()
    zones     = []

    for i in range(6, len(df) - 3):
        body = float(bodies.iloc[i])
        avg  = float(avg_body.iloc[i])
        if avg < 1e-6 or body / avg < 1.7:
            continue

        # Find base candles preceding the impulse
        base_end   = i
        base_start = i - 1
        while base_start > 0 and float(bodies.iloc[base_start]) < avg * 0.6:
            base_start -= 1
            if base_end - base_start > 6:
                break
        if base_end - base_start < 1:
            continue

        bullish = float(df["close"].iloc[i]) > float(df["open"].iloc[i])
        base_df = df.iloc[base_start:base_end]
        z_top   = float(base_df["high"].max())
        z_bot   = float(base_df["low"].min())
        z_type  = "demand" if bullish else "supply"
        z_mid   = (z_top + z_bot) / 2

        # Skip if price already far past the zone
        if bullish and current_price < z_bot * 0.98:
            continue
        if not bullish and current_price > z_top * 1.02:
            continue

        # Count how many times price has returned to zone
        future_tests = 0
        for j in range(i + 1, len(df)):
            lo = float(df["low"].iloc[j])
            hi = float(df["high"].iloc[j])
            if bullish and lo <= z_top and hi >= z_bot:
                future_tests += 1
            elif not bullish and lo <= z_top and hi >= z_bot:
                future_tests += 1

        zones.append({
            "type":      z_type,
            "top":       round(z_top, 4),
            "bottom":    round(z_bot, 4),
            "mid":       round(z_mid, 4),
            "formed_idx":i,
            "test_count": future_tests,
        })

    # Deduplicate nearby zones (within 0.5%)
    deduped = []
    for z in zones:
        dup = False
        for d in deduped:
            if d["type"] == z["type"] and abs(d["mid"] - z["mid"]) / max(z["mid"], 1) < 0.005:
                dup = True
                break
        if not dup:
            deduped.append(z)

    # Sort by distance to current price
    deduped.sort(key=lambda z: abs(z["mid"] - current_price))
    return deduped[:max_zones]


# ─── 15M CONFIRMATION ────────────────────────────────────────────────────────

def _check_15m_confirmation(df_15m: pd.DataFrame, direction: str) -> dict:
    """
    Returns:
        confirmed   : bool
        type        : 'BOS' | 'rejection' | 'sweep' | None
        score_pts   : 0 or 2
        details     : str
    """
    result = {"confirmed": False, "type": None, "score_pts": 0, "details": "No 15M confirmation"}
    if len(df_15m) < 15:
        return result

    last   = df_15m.iloc[-1]
    prev5h = df_15m["high"].iloc[-6:-1]
    prev5l = df_15m["low"].iloc[-6:-1]
    body   = abs(float(last["close"]) - float(last["open"]))
    wick_up   = float(last["high"])  - max(float(last["close"]), float(last["open"]))
    wick_down = min(float(last["close"]), float(last["open"])) - float(last["low"])

    # BOS: close breaks beyond the 5-candle swing
    if direction == "BUY" and float(last["close"]) > float(prev5h.max()):
        result.update({"confirmed": True, "type": "BOS", "score_pts": 2,
                        "details": f"15M BOS above {prev5h.max():.2f}"})
        return result
    if direction == "SELL" and float(last["close"]) < float(prev5l.min()):
        result.update({"confirmed": True, "type": "BOS", "score_pts": 2,
                        "details": f"15M BOS below {prev5l.min():.2f}"})
        return result

    # Rejection candle: wick ≥ 2× body and pointing away from zone
    if body > 0:
        if direction == "BUY" and wick_down >= 2 * body and float(last["close"]) > float(last["open"]):
            result.update({"confirmed": True, "type": "rejection", "score_pts": 2,
                            "details": "15M bullish rejection (lower wick ≥ 2× body)"})
            return result
        if direction == "SELL" and wick_up >= 2 * body and float(last["close"]) < float(last["open"]):
            result.update({"confirmed": True, "type": "rejection", "score_pts": 2,
                            "details": "15M bearish rejection (upper wick ≥ 2× body)"})
            return result

    # Liquidity sweep: wick beyond last swing + closes back
    sweep_thresh = float(df_15m["close"].iloc[-1]) * 0.002   # 0.2%
    if direction == "BUY":
        last_sl = float(prev5l.min())
        if float(last["low"]) < last_sl - sweep_thresh and float(last["close"]) > last_sl:
            result.update({"confirmed": True, "type": "sweep", "score_pts": 2,
                            "details": f"15M sweep below {last_sl:.2f} + close inside"})
            return result
    if direction == "SELL":
        last_sh = float(prev5h.max())
        if float(last["high"]) > last_sh + sweep_thresh and float(last["close"]) < last_sh:
            result.update({"confirmed": True, "type": "sweep", "score_pts": 2,
                            "details": f"15M sweep above {last_sh:.2f} + close inside"})
            return result

    return result


# ─── DISPLACEMENT CANDLE ─────────────────────────────────────────────────────

def _check_displacement(df: pd.DataFrame, direction: str) -> bool:
    """
    Strong displacement candle: body ≥ 1.5× avg body, strong close.
    Check last 5 candles.
    """
    if len(df) < 12:
        return False
    bodies   = (df["close"] - df["open"]).abs()
    avg_body = float(bodies.iloc[-12:-1].mean())
    if avg_body < 1e-6:
        return False

    for i in range(-5, 0):
        body  = float(bodies.iloc[i])
        rng   = float(df["high"].iloc[i]) - float(df["low"].iloc[i])
        close = float(df["close"].iloc[i])
        opn   = float(df["open"].iloc[i])
        if rng < 1e-6:
            continue
        bullish = close > opn
        if direction == "BUY" and bullish and body >= 1.5 * avg_body:
            # Close in top 30% of candle range
            if (close - df["low"].iloc[i]) / rng >= 0.70:
                return True
        if direction == "SELL" and not bullish and body >= 1.5 * avg_body:
            if (df["high"].iloc[i] - close) / rng >= 0.70:
                return True
    return False


# ─── LIQUIDITY SWEEP (HTF) ───────────────────────────────────────────────────

def _check_htf_liquidity_sweep(df_4h: pd.DataFrame, df_1h: pd.DataFrame) -> dict:
    """
    Detect if recent price action swept a major swing high/low:
      - Wick extends > 0.3% beyond last swing
      - Candle body closes back inside structure
    Returns: {swept, direction, swept_level, candles_ago, score_pts}
    """
    result = {"swept": False, "direction": None, "swept_level": None,
              "candles_ago": None, "score_pts": 0}

    for df, label in [(df_1h, "1H"), (df_4h, "4H")]:
        if len(df) < 20:
            continue
        sh, sl = _swings(df, left=3)
        if not sh or not sl:
            continue

        last_sh = sh[-2][1] if len(sh) >= 2 else sh[-1][1]  # Use penultimate
        last_sl = sl[-2][1] if len(sl) >= 2 else sl[-1][1]

        thresh = float(df["close"].iloc[-1]) * 0.003  # 0.3%

        # Check last 5 candles for sweep
        for i in range(-1, -6, -1):
            try:
                candle = df.iloc[i]
                hi, lo, cl = float(candle["high"]), float(candle["low"]), float(candle["close"])

                # Bearish sweep (bull trap): wick above SH + close below
                if hi > last_sh + thresh and cl < last_sh:
                    result.update({
                        "swept": True, "direction": "SELL",
                        "swept_level": round(last_sh, 4),
                        "candles_ago": abs(i), "score_pts": 3,
                        "label": f"{label} bull-trap sweep @ {last_sh:.2f}"
                    })
                    return result

                # Bullish sweep (bear trap): wick below SL + close above
                if lo < last_sl - thresh and cl > last_sl:
                    result.update({
                        "swept": True, "direction": "BUY",
                        "swept_level": round(last_sl, 4),
                        "candles_ago": abs(i), "score_pts": 3,
                        "label": f"{label} bear-trap sweep @ {last_sl:.2f}"
                    })
                    return result
            except Exception:
                continue

    return result


# ─── BOS / CHOCH DETECTION ───────────────────────────────────────────────────

def _detect_bos_choch(df: pd.DataFrame) -> dict:
    """Detect recent Break of Structure or Change of Character."""
    res = {"bos": False, "choch": False, "direction": None, "level": None}
    if len(df) < 20:
        return res
    sh, sl = _swings(df, left=3)
    if len(sh) < 2 or len(sl) < 2:
        return res

    close = float(df["close"].iloc[-1])
    prev_sh, prev_sl = sh[-2][1], sl[-2][1]
    last_sh,  last_sl = sh[-1][1], sl[-1][1]

    # Determine previous trend
    prev_bull = prev_sh > sh[-3][1] if len(sh) >= 3 else True

    # Bullish BOS: closes above last SH
    if close > last_sh:
        res["bos"]       = True
        res["direction"] = "BUY"
        res["level"]     = round(last_sh, 4)
        if not prev_bull:
            res["choch"] = True
    # Bearish BOS: closes below last SL
    elif close < last_sl:
        res["bos"]       = True
        res["direction"] = "SELL"
        res["level"]     = round(last_sl, 4)
        if prev_bull:
            res["choch"] = True

    return res


# ─── LIQUIDITY FILL VALIDATION ───────────────────────────────────────────────

def _validate_fill(df_15m: pd.DataFrame, zone_top: float, zone_bot: float,
                   direction: str) -> dict:
    """
    Check if price entered zone with body interaction (not just wick).
    Returns: {valid, reason, confidence_adj}
    """
    if len(df_15m) < 5:
        return {"valid": True, "reason": "insufficient data", "confidence_adj": 0}

    recent = df_15m.tail(5)
    for _, candle in recent.iterrows():
        body_lo = min(float(candle["open"]), float(candle["close"]))
        body_hi = max(float(candle["open"]), float(candle["close"]))

        # Body overlaps with zone
        if body_lo <= zone_top and body_hi >= zone_bot:
            # Check for too-fast pass-through (no consolidation)
            body_size = body_hi - body_lo
            zone_size = zone_top - zone_bot
            if body_size > zone_size * 2.5:
                return {"valid": False, "reason": "price moved too fast through zone",
                        "confidence_adj": -2}
            return {"valid": True, "reason": "body interaction confirmed", "confidence_adj": 0}

    # Only wick interaction
    for _, candle in recent.iterrows():
        if float(candle["low"]) <= zone_top and float(candle["high"]) >= zone_bot:
            return {"valid": True, "reason": "wick-only entry, reduced confidence",
                    "confidence_adj": -1}

    return {"valid": False, "reason": "price not in zone", "confidence_adj": -3}


# ─── DYNAMIC TP / SL ─────────────────────────────────────────────────────────

def _calculate_sl_tp(direction: str, current_price: float,
                     zone_top: float, zone_bot: float,
                     df_4h: pd.DataFrame) -> dict:
    """
    SL: beyond 1H S/D zone invalidation point (+0.2% buffer).
    TP: next major 4H S/R level or liquidity pool.
    """
    buf = current_price * 0.002   # 0.2% buffer

    if direction == "BUY":
        sl = round(zone_bot - buf, 4)
        # TP = next 4H resistance (swing high above price)
        sh, _ = _swings(df_4h, left=4)
        tp_candidates = [s[1] for s in sh if s[1] > current_price * 1.005]
        tp = round(min(tp_candidates), 4) if tp_candidates else round(current_price + (current_price - sl) * 2, 4)
    else:
        sl = round(zone_top + buf, 4)
        _, sl_sw = _swings(df_4h, left=4)
        tp_candidates = [s[1] for s in sl_sw if s[1] < current_price * 0.995]
        tp = round(max(tp_candidates), 4) if tp_candidates else round(current_price - (sl - current_price) * 2, 4)

    rr = round(abs(tp - current_price) / max(abs(sl - current_price), 1e-6), 2) if sl != current_price else 0
    return {"stop_loss": sl, "take_profit": tp, "rr_ratio": rr}


# ─── EQUAL HIGHS/LOWS (LIQUIDITY TARGETS) ───────────────────────────────────

def _detect_equal_highs_lows(df: pd.DataFrame, tolerance_pct: float = 0.001) -> dict:
    """Flag equal highs/lows as likely liquidity targets."""
    result = {"equal_highs": False, "equal_lows": False,
              "eq_high_level": None, "eq_low_level": None}
    if len(df) < 20:
        return result
    highs = df["high"].tail(20).values
    lows  = df["low"].tail(20).values
    tol   = float(df["close"].iloc[-1]) * tolerance_pct
    for i in range(len(highs)-1):
        for j in range(i+1, len(highs)):
            if abs(highs[i] - highs[j]) < tol:
                result["equal_highs"]    = True
                result["eq_high_level"]  = round(float(highs[i]), 4)
    for i in range(len(lows)-1):
        for j in range(i+1, len(lows)):
            if abs(lows[i] - lows[j]) < tol:
                result["equal_lows"]    = True
                result["eq_low_level"]  = round(float(lows[i]), 4)
    return result


# ─── FALSE BOS FILTER ────────────────────────────────────────────────────────

def _bos_failure_risk(df: pd.DataFrame, direction: str) -> bool:
    """
    If a previous BOS in same direction reversed quickly → flag as risky.
    Simple heuristic: if price broke SH/SL but then returned inside within 3 candles.
    """
    if len(df) < 15:
        return False
    for i in range(-12, -3):
        c1 = df.iloc[i]
        c2 = df.iloc[i+1]
        c3 = df.iloc[i+2]
        if direction == "BUY":
            # Broke above then came back
            if float(c1["close"]) > float(df["high"].iloc[i-3:i].max()) * 1.001:
                if float(c3["close"]) < float(c1["close"]) * 0.998:
                    return True
        else:
            if float(c1["close"]) < float(df["low"].iloc[i-3:i].min()) * 0.999:
                if float(c3["close"]) > float(c1["close"]) * 1.002:
                    return True
    return False


# ─── STRATEGY TYPE CLASSIFICATION ────────────────────────────────────────────

def classify_strategy(
    df_4h: pd.DataFrame, df_1h: pd.DataFrame, df_15m: pd.DataFrame,
    current_price: float, bias_result: dict,
    zones_4h: list, zones_1h: list,
) -> dict:
    """
    Returns: {type, direction, zone, details, valid}
    type = 'A'|'B'|'C'|'D' or None
    """
    bias   = bias_result["bias"]    # BULLISH / BEARISH / NEUTRAL
    regime = bias_result["regime"]  # TREND_UP / TREND_DOWN / RANGE / TRANSITION

    bos_4h = _detect_bos_choch(df_4h)
    bos_1h = _detect_bos_choch(df_1h)
    sweep  = _check_htf_liquidity_sweep(df_4h, df_1h)

    # ── Type A: Liquidity Sweep Reversal ───────────────────────────────────
    if sweep["swept"]:
        sweep_dir = sweep["direction"]
        # Need HTF zone in direction of reversal
        zone_type = "demand" if sweep_dir == "BUY" else "supply"
        for z in zones_4h + zones_1h:
            if z["type"] == zone_type:
                dist = abs(current_price - z["mid"]) / current_price
                if dist < 0.012:   # within 1.2%
                    return {
                        "type": "A", "direction": sweep_dir, "zone": z,
                        "details": f"Type A: {sweep.get('label','')} → reversal from {zone_type}",
                        "valid": True, "bos_4h": bos_4h, "bos_1h": bos_1h, "sweep": sweep,
                    }

    # ── Type C: Break & Retest Continuation ────────────────────────────────
    if (bos_4h["bos"] or bos_1h["bos"]) and not bos_4h["choch"]:
        bos_dir = bos_4h["direction"] or bos_1h["direction"]
        bos_lvl = bos_4h["level"]     or bos_1h["level"]
        # Price should be retesting the broken level (within 0.8%)
        if bos_dir and bos_lvl:
            dist = abs(current_price - bos_lvl) / current_price
            if dist < 0.008 and bos_dir == (
                "BUY" if bias in ("BULLISH", "NEUTRAL") else "SELL"
            ):
                # Find matching zone near the BOS level
                closest_zone = None
                for z in zones_1h + zones_4h:
                    if abs(z["mid"] - bos_lvl) / max(bos_lvl, 1) < 0.008:
                        closest_zone = z
                        break
                zone = closest_zone or {
                    "type":   "demand" if bos_dir == "BUY" else "supply",
                    "top":    round(bos_lvl * 1.002, 4),
                    "bottom": round(bos_lvl * 0.998, 4),
                    "mid":    round(bos_lvl, 4),
                    "test_count": 0,
                }
                return {
                    "type": "C", "direction": bos_dir, "zone": zone,
                    "details": f"Type C: BOS @ {bos_lvl:.2f} → retest in progress",
                    "valid": True, "bos_4h": bos_4h, "bos_1h": bos_1h, "sweep": sweep,
                }

    # ── Type B: Trend Continuation Pullback ────────────────────────────────
    if bias in ("BULLISH", "BEARISH"):
        trade_dir = "BUY" if bias == "BULLISH" else "SELL"
        zone_type = "demand" if trade_dir == "BUY" else "supply"
        for z in zones_1h + zones_4h:
            if z["type"] != zone_type:
                continue
            inside = z["bottom"] <= current_price <= z["top"]
            near   = abs(current_price - z["mid"]) / max(current_price, 1) < 0.010
            if inside or near:
                return {
                    "type": "B", "direction": trade_dir, "zone": z,
                    "details": f"Type B: 4H {bias} trend pullback to {zone_type} @ {z['mid']:.2f}",
                    "valid": True, "bos_4h": bos_4h, "bos_1h": bos_1h, "sweep": sweep,
                }

    # ── Type D: Range Extremes Reversal ────────────────────────────────────
    if regime == "RANGE":
        last20   = df_4h.tail(20)
        range_hi = float(last20["high"].max())
        range_lo = float(last20["low"].min())
        hi_dist  = (range_hi - current_price) / max(current_price, 1)
        lo_dist  = (current_price - range_lo)  / max(current_price, 1)

        if hi_dist < 0.006:   # Near range top → SELL reversal
            zone = {"type": "supply", "top": round(range_hi, 4),
                    "bottom": round(range_hi * 0.997, 4), "mid": round(range_hi, 4),
                    "test_count": 0}
            return {
                "type": "D", "direction": "SELL", "zone": zone,
                "details": f"Type D: Range top reversal @ {range_hi:.2f}",
                "valid": True, "bos_4h": bos_4h, "bos_1h": bos_1h, "sweep": sweep,
            }
        if lo_dist < 0.006:   # Near range bottom → BUY reversal
            zone = {"type": "demand", "top": round(range_lo * 1.003, 4),
                    "bottom": round(range_lo, 4), "mid": round(range_lo, 4),
                    "test_count": 0}
            return {
                "type": "D", "direction": "BUY", "zone": zone,
                "details": f"Type D: Range bottom reversal @ {range_lo:.2f}",
                "valid": True, "bos_4h": bos_4h, "bos_1h": bos_1h, "sweep": sweep,
            }

    return {"type": None, "direction": None, "zone": None, "details": "No strategy match", "valid": False}


# ─── SCORE CALCULATION ───────────────────────────────────────────────────────

def calculate_score(
    strategy_result: dict,
    df_4h: pd.DataFrame, df_1h: pd.DataFrame, df_15m: pd.DataFrame,
    current_price: float, bias_result: dict, session: str,
) -> dict:
    """
    Returns base_score, breakdown dict, final_score (after weights).
    """
    st     = strategy_result["type"]
    direction = strategy_result["direction"]
    zone   = strategy_result.get("zone") or {}
    regime = bias_result["regime"]
    bias   = bias_result["bias"]
    bos_4h = strategy_result.get("bos_4h", {})
    sweep  = strategy_result.get("sweep", {})
    breakdown = {}

    # 1. 4H zone / BOS / ChoCH (3 pts)
    s1 = 0
    if bos_4h.get("bos"):
        s1 = 3
        breakdown["4h_bos_choch"] = {"pts": 3, "detail": f"4H BOS {bos_4h.get('direction')}"}
    elif abs(current_price - bias_result.get("last_sh", current_price)) / max(current_price, 1) < 0.015 or \
         abs(current_price - bias_result.get("last_sl", current_price)) / max(current_price, 1) < 0.015:
        s1 = 2
        breakdown["4h_bos_choch"] = {"pts": 2, "detail": "Near 4H S/R level"}
    else:
        breakdown["4h_bos_choch"] = {"pts": 0, "detail": "No 4H confluence"}

    # 2. 1H S/D zone (2 pts)
    s2 = 0
    bos_1h = strategy_result.get("bos_1h", {})
    if bos_1h.get("bos") or (zone and zone.get("type")):
        s2 = 2
        breakdown["1h_sd_zone"] = {"pts": 2, "detail": f"1H zone: {zone.get('type','?')} @ {zone.get('mid',0):.2f}"}
    else:
        breakdown["1h_sd_zone"] = {"pts": 0, "detail": "No 1H zone"}

    # 3. 15M confirmation (2 pts)
    c15 = _check_15m_confirmation(df_15m, direction or "BUY")
    s3  = c15["score_pts"]
    breakdown["15m_confirm"] = {"pts": s3, "detail": c15["details"]}

    # 4. Liquidity sweep (3 pts)
    s4 = sweep.get("score_pts", 0)
    breakdown["liq_sweep"] = {"pts": s4, "detail": sweep.get("label", "No sweep") if s4 else "No sweep"}

    # 5. Trend alignment (1 pt)
    s5 = 0
    aligned = (direction == "BUY"  and bias == "BULLISH") or \
              (direction == "SELL" and bias == "BEARISH")
    if aligned:
        s5 = 1
        breakdown["trend_align"] = {"pts": 1, "detail": f"Signal aligned with 4H {bias}"}
    else:
        breakdown["trend_align"] = {"pts": 0, "detail": f"Signal vs 4H {bias} (counter-trend)"}

    # 6. Displacement candle (2 pts)
    s6 = 0
    has_disp = _check_displacement(df_1h, direction or "BUY")
    if has_disp:
        s6 = 2
        breakdown["displacement"] = {"pts": 2, "detail": "1H displacement candle confirmed"}
    else:
        breakdown["displacement"] = {"pts": 0, "detail": "No displacement candle"}

    # 7. Session (variable)
    s7 = SESSION_SCORES.get(session, 0)
    breakdown["session"] = {"pts": s7, "detail": f"{session} session"}

    # 8. Market condition match (2 pts)
    s8 = 0
    if regime in ("TREND_UP", "TREND_DOWN") and st in ("B", "C"):
        s8 = 2
    elif regime == "RANGE" and st == "D":
        s8 = 2
    elif regime == "TRANSITION" and st == "A":
        s8 = 2
    elif regime in ("TREND_UP", "TREND_DOWN") and st == "A":
        s8 = 1  # Partial
    breakdown["market_cond"] = {"pts": s8, "detail": f"{regime} × Type {st}"}

    base_score = s1 + s2 + s3 + s4 + s5 + s6 + s7 + s8

    # Weights
    sw = weight_engine.get_strategy_weight(st)
    rw = weight_engine.get_regime_multiplier(st, regime)

    # Zone freshness
    z_top = zone.get("top", current_price)
    z_bot = zone.get("bottom", current_price)
    z_type = zone.get("type", "demand")
    freshness = get_freshness("XAUUSD", z_type, (z_top + z_bot) / 2)
    fw = freshness["multiplier"]

    # Apply BOS failure risk penalty
    if _bos_failure_risk(df_1h, direction or "BUY"):
        fw = max(0.0, fw - 0.2)
        breakdown["bos_fail_risk"] = {"pts": -0, "detail": "BOS failure pattern detected, confidence reduced"}

    final_score = round(base_score * sw * rw * max(fw, 0.01), 2)

    breakdown["_weights"] = {
        "strategy": round(sw, 3), "regime": round(rw, 3), "freshness": round(fw, 3)
    }

    return {
        "base_score":  round(base_score, 2),
        "final_score": final_score,
        "breakdown":   breakdown,
        "freshness":   freshness,
        "strategy_weight": round(sw, 3),
        "regime_weight":   round(rw, 3),
    }


# ─── DEDUP HASH ──────────────────────────────────────────────────────────────

def make_dedup_hash(symbol: str, direction: str, strategy_type: str,
                    zone_level: float) -> str:
    key = f"{symbol}:{direction}:{strategy_type}:{round(zone_level, -1):.0f}"
    return hashlib.sha256(key.encode()).hexdigest()[:16]


# ─── MAIN SIGNAL GENERATOR ───────────────────────────────────────────────────

def generate_signal(symbol: str = "XAUUSD") -> dict:
    """
    Full multi-TF signal analysis for the given symbol.
    Returns a signal dict or a rejection dict with reason.
    """
    # Fetch data
    df_1h_raw = fetch_ohlcv(symbol, "1h",  lookback_days=60)
    df_15m    = fetch_ohlcv(symbol, "15m", lookback_days=7)

    if df_1h_raw is None or len(df_1h_raw) < 40:
        return {"signal": False, "reason": "Insufficient 1H data"}
    if df_15m is None or len(df_15m) < 20:
        return {"signal": False, "reason": "Insufficient 15M data"}

    df_4h = resample_to_4h(df_1h_raw)
    if len(df_4h) < 20:
        return {"signal": False, "reason": "Insufficient 4H data"}

    current_price = float(df_15m["close"].iloc[-1])
    session, _    = _current_session()

    # 4H authority
    bias_result = detect_4h_bias_and_regime(df_4h)
    bias        = bias_result["bias"]
    regime      = bias_result["regime"]

    # Zones
    zones_4h = _find_sd_zones(df_4h, current_price)
    zones_1h = _find_sd_zones(df_1h_raw, current_price, max_zones=4)

    # Strategy classification
    strategy = classify_strategy(df_4h, df_1h_raw, df_15m,
                                 current_price, bias_result, zones_4h, zones_1h)

    if not strategy["valid"]:
        return {
            "signal": False, "reason": strategy["details"],
            "bias": bias, "regime": regime, "session": session,
            "current_price": current_price,
        }

    direction     = strategy["direction"]
    strategy_type = strategy["type"]
    zone          = strategy["zone"] or {}

    # Validate zone entry (15M must close inside zone)
    z_top = zone.get("top", current_price * 1.001)
    z_bot = zone.get("bottom", current_price * 0.999)
    fill  = _validate_fill(df_15m, z_top, z_bot, direction)
    if not fill["valid"]:
        return {
            "signal": False,
            "reason": f"Zone entry invalid: {fill['reason']}",
            "bias": bias, "regime": regime, "session": session,
            "current_price": current_price,
        }

    # 4H/1H timeframe alignment required
    bos_1h = strategy.get("bos_1h", {}) or _detect_bos_choch(df_1h_raw)
    tf_conflict = (direction == "BUY"  and bias == "BEARISH") or \
                  (direction == "SELL" and bias == "BULLISH")
    if tf_conflict and strategy_type not in ("A", "D"):
        return {
            "signal": False, "reason": f"TF conflict: signal {direction} vs 4H {bias}",
            "bias": bias, "regime": regime, "session": session,
            "current_price": current_price,
        }

    # Score
    score_data = calculate_score(
        strategy, df_4h, df_1h_raw, df_15m, current_price, bias_result, session
    )

    # Zone freshness check (stale zones → no signal)
    if score_data["freshness"]["multiplier"] == 0.0:
        return {
            "signal": False, "reason": "Zone is stale (3+ retests) — skipping",
            "bias": bias, "regime": regime, "session": session,
        }

    # Dynamic threshold
    from journal_db import get_performance_stats
    perf  = get_performance_stats()
    types = perf.get("by_type", {})
    all_wr = [v["winrate"] for v in types.values() if v.get("trades", 0) >= 10]
    overall_wr = sum(all_wr) / len(all_wr) if all_wr else 50.0
    threshold = weight_engine.get_dynamic_threshold(overall_wr)

    if score_data["final_score"] < threshold:
        return {
            "signal": False,
            "reason": f"Score {score_data['final_score']:.1f} < threshold {threshold:.1f}",
            "base_score":  score_data["base_score"],
            "final_score": score_data["final_score"],
            "bias": bias, "regime": regime, "session": session,
            "current_price": current_price,
            "strategy_type": strategy_type,
        }

    # SL / TP
    levels = _calculate_sl_tp(direction, current_price, z_top, z_bot, df_4h)

    # Equal highs/lows (liquidity targets)
    eq_levels = _detect_equal_highs_lows(df_1h_raw)

    # Dedup hash
    zone_mid   = (z_top + z_bot) / 2
    dedup_hash = make_dedup_hash(symbol, direction, strategy_type, zone_mid)

    # Record zone test
    record_test(symbol, zone.get("type", "demand"), zone_mid)

    return {
        "signal":          True,
        "symbol":          symbol,
        "direction":       direction,
        "strategy_type":   strategy_type,
        "strategy_label":  {
            "A": "Liquidity Sweep Reversal",
            "B": "Trend Continuation Pullback",
            "C": "Break & Retest Continuation",
            "D": "Range Extremes Reversal",
        }.get(strategy_type, "Unknown"),
        "regime":          regime,
        "bias_4h":         bias,
        "session":         session,
        "current_price":   round(current_price, 4),
        "base_score":      score_data["base_score"],
        "final_score":     score_data["final_score"],
        "threshold":       round(threshold, 1),
        "score_breakdown": score_data["breakdown"],
        "zone_top":        round(z_top, 4),
        "zone_bottom":     round(z_bot, 4),
        "zone_type":       zone.get("type", "demand"),
        "zone_freshness":  score_data["freshness"]["label"],
        "stop_loss":       levels["stop_loss"],
        "take_profit":     levels["take_profit"],
        "rr_ratio":        levels["rr_ratio"],
        "strategy_weight": score_data["strategy_weight"],
        "regime_weight":   score_data["regime_weight"],
        "details":         strategy["details"],
        "equal_highs":     eq_levels.get("eq_high_level"),
        "equal_lows":      eq_levels.get("eq_low_level"),
        "fill_valid":      fill["valid"],
        "fill_detail":     fill["reason"],
        "dedup_hash":      dedup_hash,
        "timestamp":       datetime.now(NAIROBI_TZ).strftime("%Y-%m-%d %H:%M:%S"),
    }
