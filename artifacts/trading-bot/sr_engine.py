"""
Strong / Weak Support & Resistance Engine
──────────────────────────────────────────
Detects key price levels from real OHLCV data, classifies their strength,
monitors for live breakouts, and returns range vs trend context.

Strength scoring per level:
  +30  — 3+ candle touches / bounces within band
  +25  — strong wick rejection (wick > 2× body)
  +20  — originated from a BOS / impulse move
  +15  — level held on retest
  +10  — round number confluence (e.g. 2300, 19000)

Breakout detection:
  CONFIRMED  — close beyond level + volume spike (> 1.5× avg) OR 2 consecutive closes beyond
  POTENTIAL  — 1 close beyond but no volume confirmation yet
  NONE       — price still respecting level

Range / Trend classification (1H):
  TREND_UP   — series of HH + HL
  TREND_DOWN — series of LH + LL
  RANGE      — price oscillating between defined support and resistance
"""

import pandas as pd
import numpy as np
from typing import Optional


# ── Helpers ──────────────────────────────────────────────────────────────────

def _round_level(price: float) -> float:
    """Snap to nearest round number for confluence check."""
    for magnitude in [5000, 1000, 500, 100, 50, 10, 5, 1]:
        if price > magnitude * 5:
            return round(price / magnitude) * magnitude
    return round(price, 2)


def _is_round_number(price: float, tolerance_pct: float = 0.002) -> bool:
    rounded = _round_level(price)
    return abs(price - rounded) / max(price, 1) < tolerance_pct


# ── Level clustering ─────────────────────────────────────────────────────────

def _cluster_levels(raw_levels: list[float], band_pct: float = 0.003) -> list[float]:
    """Merge nearby levels (within band_pct of each other) into one."""
    if not raw_levels:
        return []
    levels = sorted(set(raw_levels))
    clusters: list[list[float]] = []
    current = [levels[0]]
    for lv in levels[1:]:
        if (lv - current[-1]) / max(current[-1], 1) < band_pct:
            current.append(lv)
        else:
            clusters.append(current)
            current = [lv]
    clusters.append(current)
    return [round(sum(c) / len(c), 4) for c in clusters]


# ── Swing-based level detection ───────────────────────────────────────────────

def _swing_levels(df: pd.DataFrame, pivot: int = 5) -> tuple[list[float], list[float]]:
    """
    Identify significant swing highs and swing lows.
    Returns (resistance_levels, support_levels).
    """
    highs, lows = [], []
    n = len(df)
    for i in range(pivot, n - pivot):
        window_h = df["high"].iloc[i - pivot: i + pivot + 1]
        window_l = df["low"].iloc[i  - pivot: i + pivot + 1]
        if df["high"].iloc[i] == window_h.max():
            highs.append(float(df["high"].iloc[i]))
        if df["low"].iloc[i] == window_l.min():
            lows.append(float(df["low"].iloc[i]))
    return highs, lows


# ── Strength scorer ───────────────────────────────────────────────────────────

def _score_level(
    level: float,
    df: pd.DataFrame,
    level_type: str,   # 'resistance' | 'support'
    band_pct: float = 0.003,
) -> dict:
    """
    Score a single S/R level and return its full profile.
    """
    band  = level * band_pct
    score = 0
    touches         = 0
    wick_rejections = 0
    bos_origin      = False
    retest_held     = False

    atr = (df["high"] - df["low"]).rolling(14).mean().iloc[-1]
    avg_vol = df["volume"].rolling(20).mean().iloc[-1] if "volume" in df.columns else 0

    for i in range(len(df)):
        row  = df.iloc[i]
        body = abs(row["close"] - row["open"])
        wick = (row["high"] - row["low"]) - body

        near_high = abs(row["high"] - level) < band
        near_low  = abs(row["low"]  - level) < band

        if near_high or near_low:
            touches += 1
            if body > 0 and wick > 2 * body:
                wick_rejections += 1

        # BOS origin: strong impulse candle that started from near this level
        if level_type == "resistance" and near_low and row["close"] > row["open"] and body > atr:
            bos_origin = True
        if level_type == "support" and near_high and row["close"] < row["open"] and body > atr:
            bos_origin = True

    # Retest held: after first touch, price returned and bounced again
    if touches >= 2:
        retest_held = True

    # Score tally
    if touches >= 3:
        score += 30
    elif touches == 2:
        score += 18
    elif touches == 1:
        score += 8

    if wick_rejections >= 1:
        score += 25
    if bos_origin:
        score += 20
    if retest_held:
        score += 15
    if _is_round_number(level):
        score += 10

    # Cap at 100
    score = min(score, 100)

    strength = "STRONG" if score >= 60 else "MODERATE" if score >= 35 else "WEAK"

    return {
        "level":           round(level, 4),
        "type":            level_type,
        "score":           score,
        "strength":        strength,
        "touches":         touches,
        "wick_rejections": wick_rejections,
        "bos_origin":      bos_origin,
        "retest_held":     retest_held,
        "round_number":    _is_round_number(level),
    }


# ── Breakout detection ────────────────────────────────────────────────────────

def _detect_breakout(
    level: float,
    level_type: str,
    df: pd.DataFrame,
    lookback: int = 4,
    band_pct: float = 0.003,
) -> dict:
    """
    Check if the last `lookback` candles have broken the level.

    Returns:
        status   : 'CONFIRMED' | 'POTENTIAL' | 'NONE'
        direction: 'BULLISH' | 'BEARISH' | None
        closes_beyond: int
        volume_spike : bool
    """
    result = {"status": "NONE", "direction": None, "closes_beyond": 0, "volume_spike": False}

    recent  = df.iloc[-lookback:]
    band    = level * band_pct
    avg_vol = df["volume"].rolling(20).mean().iloc[-1] if "volume" in df.columns else 0

    closes_above = int((recent["close"] > level + band).sum())
    closes_below = int((recent["close"] < level - band).sum())

    # Volume spike on the most recent candle
    last_vol  = float(df["volume"].iloc[-1]) if "volume" in df.columns else 0
    vol_spike = avg_vol > 0 and last_vol > avg_vol * 1.5

    if level_type == "resistance" and closes_above >= 1:
        result["closes_beyond"] = closes_above
        result["direction"]     = "BULLISH"
        if closes_above >= 2 or vol_spike:
            result["status"] = "CONFIRMED"
        else:
            result["status"] = "POTENTIAL"
        result["volume_spike"] = vol_spike

    elif level_type == "support" and closes_below >= 1:
        result["closes_beyond"] = closes_below
        result["direction"]     = "BEARISH"
        if closes_below >= 2 or vol_spike:
            result["status"] = "CONFIRMED"
        else:
            result["status"] = "POTENTIAL"
        result["volume_spike"] = vol_spike

    return result


# ── Range / Trend classifier ──────────────────────────────────────────────────

def classify_market_context(df: pd.DataFrame, pivot: int = 4) -> dict:
    """
    Classify market as TREND_UP / TREND_DOWN / RANGE using swing structure.

    Returns:
        context     : 'TREND_UP' | 'TREND_DOWN' | 'RANGE'
        confidence  : 0-100
        range_top   : float | None  (for RANGE)
        range_bottom: float | None  (for RANGE)
        adr_pct     : float  (average daily range as % of price)
    """
    result = {"context": "RANGE", "confidence": 50, "range_top": None, "range_bottom": None, "adr_pct": 0.0}

    if len(df) < 20:
        return result

    sh_idx, sl_idx = [], []
    for i in range(pivot, len(df) - pivot):
        wh = df["high"].iloc[i - pivot: i + pivot + 1]
        wl = df["low"].iloc[i  - pivot: i + pivot + 1]
        if df["high"].iloc[i] == wh.max():
            sh_idx.append(i)
        if df["low"].iloc[i] == wl.min():
            sl_idx.append(i)

    sh_vals = [float(df["high"].iloc[i]) for i in sh_idx[-4:]]
    sl_vals = [float(df["low"].iloc[i])  for i in sl_idx[-4:]]

    hh = lh = hl = ll = 0
    for j in range(1, len(sh_vals)):
        if sh_vals[j] > sh_vals[j - 1]: hh += 1
        else: lh += 1
    for j in range(1, len(sl_vals)):
        if sl_vals[j] > sl_vals[j - 1]: hl += 1
        else: ll += 1

    total_sh = max(hh + lh, 1)
    total_sl = max(hl + ll, 1)

    up_conf   = int(((hh / total_sh) * 0.5 + (hl / total_sl) * 0.5) * 100)
    down_conf = int(((lh / total_sh) * 0.5 + (ll / total_sl) * 0.5) * 100)

    if up_conf >= 65:
        result.update({"context": "TREND_UP",   "confidence": up_conf})
    elif down_conf >= 65:
        result.update({"context": "TREND_DOWN", "confidence": down_conf})
    else:
        # Range: define boundaries from recent swings
        if sh_vals and sl_vals:
            result["range_top"]    = round(max(sh_vals[-2:]), 4) if len(sh_vals) >= 2 else round(sh_vals[-1], 4)
            result["range_bottom"] = round(min(sl_vals[-2:]), 4) if len(sl_vals) >= 2 else round(sl_vals[-1], 4)
        conf = 100 - max(up_conf, down_conf)
        result["confidence"] = conf

    # Average Daily Range
    daily_ranges = (df["high"] - df["low"]).tail(10)
    last_price   = float(df["close"].iloc[-1])
    result["adr_pct"] = round(float(daily_ranges.mean()) / max(last_price, 1) * 100, 3)

    return result


# ── Main S/R analysis ─────────────────────────────────────────────────────────

def analyse_sr_levels(df_1h: pd.DataFrame, df_15m: pd.DataFrame, current_price: float) -> dict:
    """
    Full S/R analysis:
      - Detect swing-based levels on 1H
      - Score each level for strength
      - Detect live breakouts on 15M
      - Classify range vs trend on 1H
      - Return nearest support and resistance + all levels

    Returns dict with keys:
        levels         : list of all scored levels (sorted by proximity)
        nearest_support: dict or None
        nearest_resistance: dict or None
        breakouts      : list of active breakouts
        market_context : dict from classify_market_context
        breakout_signal: 'BULLISH_BREAKOUT' | 'BEARISH_BREAKOUT' | None
    """
    result = {
        "levels": [], "nearest_support": None, "nearest_resistance": None,
        "breakouts": [], "market_context": {}, "breakout_signal": None,
    }

    if df_1h.empty or len(df_1h) < 30:
        return result

    # Swing levels from 1H
    raw_res, raw_sup = _swing_levels(df_1h, pivot=5)

    # Filter only levels above/below current price (with small tolerance)
    tol = current_price * 0.01   # 1%
    res_levels = _cluster_levels([l for l in raw_res if l > current_price - tol], 0.004)
    sup_levels = _cluster_levels([l for l in raw_sup if l < current_price + tol], 0.004)

    # Score each level
    all_levels = []
    for lv in res_levels[:6]:
        scored = _score_level(lv, df_1h, "resistance")
        bo     = _detect_breakout(lv, "resistance", df_15m) if not df_15m.empty else {"status": "NONE"}
        scored["breakout"] = bo
        all_levels.append(scored)

    for lv in sup_levels[:6]:
        scored = _score_level(lv, df_1h, "support")
        bo     = _detect_breakout(lv, "support", df_15m) if not df_15m.empty else {"status": "NONE"}
        scored["breakout"] = bo
        all_levels.append(scored)

    # Sort by proximity to current price
    all_levels.sort(key=lambda x: abs(x["level"] - current_price))
    result["levels"] = all_levels

    # Nearest support and resistance
    for lv in all_levels:
        if lv["type"] == "resistance" and result["nearest_resistance"] is None:
            result["nearest_resistance"] = lv
        if lv["type"] == "support" and result["nearest_support"] is None:
            result["nearest_support"] = lv

    # Active breakouts
    breakouts = [lv for lv in all_levels if lv["breakout"]["status"] in ("CONFIRMED", "POTENTIAL")]
    result["breakouts"] = breakouts

    # Dominant breakout signal (CONFIRMED only, STRONG levels first)
    confirmed = [b for b in breakouts if b["breakout"]["status"] == "CONFIRMED" and b["strength"] in ("STRONG", "MODERATE")]
    if confirmed:
        top = confirmed[0]
        result["breakout_signal"] = top["breakout"]["direction"] + "_BREAKOUT"

    # Market context
    result["market_context"] = classify_market_context(df_1h)

    return result
