"""
SMC Analysis Engine
────────────────────
Fetches real OHLCV candles via Twelve Data and runs actual algorithmic detection:
  - Market Structure: BOS (Break of Structure) & ChoCH (Change of Character)
  - Liquidity Sweeps: stop hunts above swing highs / below swing lows
  - Supply & Demand Zones: identified from impulse + base candles
  - Fair Value Gaps (FVG): 3-candle imbalance detection
  - Multi-timeframe: 4H trend → 1H structure → 15M entry trigger
  - Composite score (0-100) + per-check breakdown
"""

import json
import os
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import pandas as pd
from datetime import datetime, timedelta, timezone
import pytz

NAIROBI_TZ = pytz.timezone("Africa/Nairobi")

SYMBOL_TICKERS = {
    "XAUUSD": "XAU/USD",
    "NAS100": "NDX",
    "US500":  "SPX",
}
_DATA_CACHE: dict[tuple[str, str], tuple[float, pd.DataFrame]] = {}
_DATA_CACHE_LOCK = threading.Lock()
_LAST_DATA_REQUEST = 0.0
_DATA_REQUEST_LOCK = threading.Lock()

# ─── CANDLE FETCH ─────────────────────────────────────────────────────────────

def fetch_ohlcv(symbol: str, interval: str, lookback_days: int) -> pd.DataFrame:
    """
    Fetch OHLCV candles from Twelve Data.
    interval: '15m', '1h', '4h', or '1min'.

    Twelve Data returns newest-first records; the strategy receives a
    chronological UTC-indexed DataFrame.
    """
    twelve_symbol = SYMBOL_TICKERS.get(symbol)
    api_key = os.environ.get("TWELVEDATA_API_KEY", "").strip()
    if not twelve_symbol or not api_key:
        return pd.DataFrame()

    interval_map = {
        "15m": "15min",
        "15min": "15min",
        "1h": "1h",
        "4h": "4h",
        "1m": "1min",
        "1min": "1min",
    }
    twelve_interval = interval_map.get(interval)
    if not twelve_interval:
        return pd.DataFrame()

    cache_key = (symbol, twelve_interval)
    cache_ttl = 50.0 if twelve_interval == "1min" else 90.0
    with _DATA_CACHE_LOCK:
        cached = _DATA_CACHE.get(cache_key)
        if cached and time.monotonic() - cached[0] < cache_ttl:
            return cached[1].copy()

    # Keep calls below Twelve Data's per-minute limit when the dashboard,
    # scanner, and price thread request the same feed together.
    global _LAST_DATA_REQUEST
    with _DATA_REQUEST_LOCK:
        elapsed = time.monotonic() - _LAST_DATA_REQUEST
        if elapsed < 1.5:
            time.sleep(1.5 - elapsed)
        _LAST_DATA_REQUEST = time.monotonic()

    # outputsize is bounded by the requested history and Twelve Data's API.
    minutes_per_bar = {"1min": 1, "15min": 15, "1h": 60, "4h": 240}[twelve_interval]
    outputsize = min(5000, max(50, int((lookback_days * 24 * 60) / minutes_per_bar) + 5))
    query = urllib.parse.urlencode({
        "symbol": twelve_symbol,
        "interval": twelve_interval,
        "outputsize": outputsize,
        "timezone": "UTC",
        "format": "JSON",
        "apikey": api_key,
    })
    url = f"https://api.twelvedata.com/time_series?{query}"

    try:
        request = urllib.request.Request(
            url,
            headers={"User-Agent": "SMC-Signal-System/1.0"},
        )
        with urllib.request.urlopen(request, timeout=20) as response:
            payload = json.loads(response.read().decode("utf-8"))
        if payload.get("status") == "error" or not payload.get("values"):
            return pd.DataFrame()

        rows = []
        for value in payload["values"]:
            rows.append({
                "datetime": value.get("datetime"),
                "open": value.get("open"),
                "high": value.get("high"),
                "low": value.get("low"),
                "close": value.get("close"),
                "volume": value.get("volume", 0),
            })
        df = pd.DataFrame(rows)
        if df.empty:
            return pd.DataFrame()
        df["datetime"] = pd.to_datetime(df["datetime"], utc=True, errors="coerce")
        for column in ("open", "high", "low", "close", "volume"):
            df[column] = pd.to_numeric(df[column], errors="coerce")
        df = (
            df.dropna(subset=["datetime", "open", "high", "low", "close"])
            .set_index("datetime")
            [["open", "high", "low", "close", "volume"]]
            .sort_index()
        )
        with _DATA_CACHE_LOCK:
            _DATA_CACHE[cache_key] = (time.monotonic(), df.copy())
        return df
    except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, ValueError, KeyError, json.JSONDecodeError):
        return pd.DataFrame()


def resample_to_4h(df_1h: pd.DataFrame) -> pd.DataFrame:
    """Resample 1H candles to 4H for a consistent higher-timeframe view."""
    if df_1h.empty:
        return pd.DataFrame()
    try:
        df = df_1h.resample("4h").agg({
            "open":   "first",
            "high":   "max",
            "low":    "min",
            "close":  "last",
            "volume": "sum",
        }).dropna()
        return df
    except Exception:
        return pd.DataFrame()


# ─── SWING HIGHS / LOWS ───────────────────────────────────────────────────────

def find_swing_highs(df: pd.DataFrame, left: int = 3, right: int = 3) -> pd.Series:
    """Return boolean mask of swing high candles."""
    highs = df["high"]
    mask  = pd.Series(False, index=df.index)
    for i in range(left, len(df) - right):
        window = highs.iloc[i - left: i + right + 1]
        if highs.iloc[i] == window.max():
            mask.iloc[i] = True
    return mask


def find_swing_lows(df: pd.DataFrame, left: int = 3, right: int = 3) -> pd.Series:
    """Return boolean mask of swing low candles."""
    lows = df["low"]
    mask  = pd.Series(False, index=df.index)
    for i in range(left, len(df) - right):
        window = lows.iloc[i - left: i + right + 1]
        if lows.iloc[i] == window.min():
            mask.iloc[i] = True
    return mask


# ─── MARKET STRUCTURE: BOS / ChoCH ───────────────────────────────────────────

def detect_market_structure(df: pd.DataFrame) -> dict:
    """
    Detect Break of Structure (BOS) and Change of Character (ChoCH).

    BOS  = price closes beyond the LAST swing high (bullish) or swing low (bearish)
           in the SAME trend direction → trend continuation.
    ChoCH = BOS that flips the trend direction → reversal signal.

    Returns:
        bias        : 'bullish' | 'bearish' | 'neutral'
        bos         : bool — recent BOS detected
        choch       : bool — recent ChoCH detected
        last_sh     : float — last swing high price
        last_sl     : float — last swing low price
        structure_strength : 0-100
    """
    result = {
        "bias": "neutral", "bos": False, "choch": False,
        "last_sh": None, "last_sl": None, "structure_strength": 0,
    }

    if len(df) < 20:
        return result

    sh_mask = find_swing_highs(df)
    sl_mask = find_swing_lows(df)

    sh_prices = df["high"][sh_mask].values
    sl_prices = df["low"][sl_mask].values

    if len(sh_prices) < 2 or len(sl_prices) < 2:
        return result

    result["last_sh"] = float(sh_prices[-1])
    result["last_sl"] = float(sl_prices[-1])

    # Determine trend from last 2 swing highs & lows
    hh = sh_prices[-1] > sh_prices[-2]   # Higher High
    lh = sh_prices[-1] < sh_prices[-2]   # Lower High
    hl = sl_prices[-1] > sl_prices[-2]   # Higher Low
    ll = sl_prices[-1] < sl_prices[-2]   # Lower Low

    if hh and hl:
        prev_bias = "bullish"
    elif lh and ll:
        prev_bias = "bearish"
    else:
        prev_bias = "neutral"

    # BOS: last close breaks beyond last confirmed swing
    last_close = float(df["close"].iloc[-1])

    bullish_bos = last_close > result["last_sh"]
    bearish_bos = last_close < result["last_sl"]

    if bullish_bos:
        result["bos"] = True
        if prev_bias == "bearish":
            result["choch"] = True
            result["bias"]  = "bullish"
        else:
            result["bias"]  = "bullish"
    elif bearish_bos:
        result["bos"] = True
        if prev_bias == "bullish":
            result["choch"] = True
            result["bias"]  = "bearish"
        else:
            result["bias"]  = "bearish"
    else:
        result["bias"] = prev_bias

    # Structure strength: how many of the 4 swing conditions are aligned
    if result["bias"] == "bullish":
        aligned = sum([hh, hl])
    elif result["bias"] == "bearish":
        aligned = sum([lh, ll])
    else:
        aligned = 0

    result["structure_strength"] = int(aligned / 2 * 100)
    return result


# ─── LIQUIDITY SWEEP ──────────────────────────────────────────────────────────

def detect_liquidity_sweep(df: pd.DataFrame) -> dict:
    """
    Liquidity sweep: price wicks above a recent swing high (bull trap) or
    below a recent swing low (bear trap) and then CLOSES back inside range.

    Returns:
        swept          : bool
        sweep_type     : 'bull_trap' | 'bear_trap' | None
        swept_level    : float price level that was swept
        candles_ago    : int
    """
    result = {"swept": False, "sweep_type": None, "swept_level": None, "candles_ago": None}

    if len(df) < 15:
        return result

    df_hist   = df.iloc[:-3].copy()             # exclude last 3 candles
    sh_mask   = find_swing_highs(df_hist)
    sl_mask   = find_swing_lows(df_hist)

    sh_levels = df_hist["high"][sh_mask].values
    sl_levels = df_hist["low"][sl_mask].values

    if not len(sh_levels) and not len(sl_levels):
        return result

    # Check last 5 candles for sweeps
    recent = df.iloc[-5:]
    for i in range(len(recent) - 1, -1, -1):
        candle = recent.iloc[i]

        # Bullish sweep (bear trap): wick below swing low, closes above it
        if len(sl_levels):
            last_sl = sl_levels[-1]
            if candle["low"] < last_sl and candle["close"] > last_sl:
                result.update({"swept": True, "sweep_type": "bear_trap",
                                "swept_level": round(float(last_sl), 4),
                                "candles_ago": len(recent) - 1 - i})
                return result

        # Bearish sweep (bull trap): wick above swing high, closes below it
        if len(sh_levels):
            last_sh = sh_levels[-1]
            if candle["high"] > last_sh and candle["close"] < last_sh:
                result.update({"swept": True, "sweep_type": "bull_trap",
                                "swept_level": round(float(last_sh), 4),
                                "candles_ago": len(recent) - 1 - i})
                return result

    return result


# ─── SUPPLY & DEMAND ZONES ────────────────────────────────────────────────────

def detect_sd_zones(df: pd.DataFrame, current_price: float) -> dict:
    """
    Supply & Demand zones via impulse-base-impulse pattern.

    Demand zone: strong bullish impulse candle preceded by a base (small body candles)
    Supply zone: strong bearish impulse candle preceded by a base

    Returns:
        at_demand  : bool — price is inside a demand zone
        at_supply  : bool — price is inside a supply zone
        demand_zone: (top, bottom) or None
        supply_zone: (top, bottom) or None
    """
    result = {"at_demand": False, "at_supply": False, "demand_zone": None, "supply_zone": None}
    if len(df) < 10:
        return result

    atr = (df["high"] - df["low"]).rolling(14).mean().iloc[-1]
    if pd.isna(atr) or atr == 0:
        return result

    zones_demand = []
    zones_supply = []

    for i in range(3, len(df) - 1):
        body = abs(df["close"].iloc[i] - df["open"].iloc[i])
        candle_range = df["high"].iloc[i] - df["low"].iloc[i]

        # Strong impulse candle: body > 60% of range AND body > 1x ATR
        is_strong = body > (0.6 * candle_range) and body > atr

        if not is_strong:
            continue

        # Check preceding base (2 small-body candles)
        base_ok = True
        for j in range(i - 2, i):
            base_body = abs(df["close"].iloc[j] - df["open"].iloc[j])
            if base_body > 0.5 * atr:
                base_ok = False
                break

        if not base_ok:
            continue

        # Bullish impulse → demand zone = base candles' low to high
        if df["close"].iloc[i] > df["open"].iloc[i]:
            zone_top    = df["high"].iloc[i - 1]
            zone_bottom = df["low"].iloc[i - 2]
            zones_demand.append((float(zone_bottom), float(zone_top)))

        # Bearish impulse → supply zone
        elif df["close"].iloc[i] < df["open"].iloc[i]:
            zone_top    = df["high"].iloc[i - 2]
            zone_bottom = df["low"].iloc[i - 1]
            zones_supply.append((float(zone_bottom), float(zone_top)))

    # Check if current price is inside the most recent zone
    if zones_demand:
        result["demand_zone"] = zones_demand[-1]
        bot, top = zones_demand[-1]
        if bot <= current_price <= top * 1.005:   # 0.5% tolerance
            result["at_demand"] = True

    if zones_supply:
        result["supply_zone"] = zones_supply[-1]
        bot, top = zones_supply[-1]
        if bot * 0.995 <= current_price <= top:
            result["at_supply"] = True

    return result


# ─── FAIR VALUE GAP ───────────────────────────────────────────────────────────

def detect_fvg(df: pd.DataFrame, current_price: float) -> dict:
    """
    Fair Value Gap: 3-candle pattern where candle[i-2].high < candle[i].low (bullish FVG)
    or candle[i-2].low > candle[i].high (bearish FVG).

    Returns:
        fvg_present  : bool
        fvg_type     : 'bullish' | 'bearish' | None
        fvg_zone     : (bottom, top) or None
        price_in_fvg : bool — current price is inside the gap
    """
    result = {"fvg_present": False, "fvg_type": None, "fvg_zone": None, "price_in_fvg": False}

    if len(df) < 10:
        return result

    # Scan last 20 candles for the most recent FVG
    scan = df.iloc[-20:]
    for i in range(2, len(scan)):
        c0 = scan.iloc[i - 2]
        c2 = scan.iloc[i]

        # Bullish FVG: gap between c0.high and c2.low
        if c0["high"] < c2["low"]:
            gap_bot = float(c0["high"])
            gap_top = float(c2["low"])
            result.update({
                "fvg_present": True, "fvg_type": "bullish",
                "fvg_zone": (gap_bot, gap_top),
                "price_in_fvg": gap_bot <= current_price <= gap_top,
            })
            # Keep looking for more recent ones — last one wins

        # Bearish FVG: gap between c0.low and c2.high
        elif c0["low"] > c2["high"]:
            gap_bot = float(c2["high"])
            gap_top = float(c0["low"])
            result.update({
                "fvg_present": True, "fvg_type": "bearish",
                "fvg_zone": (gap_bot, gap_top),
                "price_in_fvg": gap_bot <= current_price <= gap_top,
            })

    return result


# ─── STRONG S/R DETECTION ─────────────────────────────────────────────────────

def detect_sr_rejection(df: pd.DataFrame, current_price: float) -> dict:
    """
    Strong S/R based on:
    - Multiple touches (≥2) within a tight band (0.3% of price)
    - Strong wick rejection (wick > 2× body)
    - Previous BOS from the level

    Returns:
        sr_rejection : bool
        level        : float or None
        touches      : int
        wick_rejection: bool
    """
    result = {"sr_rejection": False, "level": None, "touches": 0, "wick_rejection": False}
    if len(df) < 15:
        return result

    tolerance = current_price * 0.003   # 0.3% band

    # Count candles that touched near current price
    near_touches = 0
    wick_reject  = False

    for _, row in df.iloc[-30:].iterrows():
        # Touch: high or low within tolerance of current price
        at_high = abs(row["high"] - current_price) < tolerance
        at_low  = abs(row["low"]  - current_price) < tolerance

        if at_high or at_low:
            near_touches += 1
            body  = abs(row["close"] - row["open"])
            wick  = (row["high"] - row["low"]) - body
            if body > 0 and wick > 2 * body:
                wick_reject = True

    result["touches"]       = near_touches
    result["wick_rejection"] = wick_reject

    if near_touches >= 2 or wick_reject:
        result["sr_rejection"] = True
        result["level"]        = round(current_price, 4)

    return result


# ─── COMPOSITE SCORE ──────────────────────────────────────────────────────────

def _score(checks: dict) -> float:
    """
    Weighted composite score 0-100 from individual check results.
    Weights reflect institutional importance.
    """
    weights = {
        "4h_trend":          20,
        "1h_bos":            15,
        "1h_choch":          10,
        "liquidity_sweep":   20,
        "sr_rejection":      15,
        "sd_zone":           10,
        "fvg_present":       10,
    }
    total_weight  = sum(weights.values())
    earned_weight = sum(w for k, w in weights.items() if checks.get(k))
    return round((earned_weight / total_weight) * 100, 1)


# ─── MAIN ANALYSIS ENTRY POINT ────────────────────────────────────────────────

def run_full_analysis(symbol: str, signal: str) -> dict:
    """
    Full SMC analysis for a symbol and signal direction.

    Returns:
        passed        : bool — all critical filters met
        score         : float 0-100 (computed from real checks)
        bias_4h       : str
        bias_1h       : str
        checks        : dict of individual check results
        details       : dict of raw detected levels & zones
        failure_reason: str | None
        current_price : float
    """
    signal = signal.upper()

    result = {
        "passed": False, "score": 0,
        "bias_4h": "neutral", "bias_1h": "neutral",
        "checks": {}, "details": {}, "failure_reason": None,
        "current_price": None,
    }

    # ── Fetch candles ───────────────────────────────────────────────────────
    df_1h  = fetch_ohlcv(symbol, "1h",  lookback_days=60)
    df_15m = fetch_ohlcv(symbol, "15m", lookback_days=10)

    if df_1h.empty or df_15m.empty:
        result["failure_reason"] = "Could not fetch market data"
        return result

    df_4h = resample_to_4h(df_1h)
    if df_4h.empty:
        result["failure_reason"] = "Could not resample 4H data"
        return result

    current_price = float(df_15m["close"].iloc[-1])
    result["current_price"] = round(current_price, 4)

    # ── 4H Market Structure ─────────────────────────────────────────────────
    ms_4h = detect_market_structure(df_4h)
    result["bias_4h"] = ms_4h["bias"]
    result["details"]["ms_4h"] = ms_4h

    # 4H trend must agree with signal direction
    trend_ok_4h = (
        (signal == "BUY"  and ms_4h["bias"] == "bullish") or
        (signal == "SELL" and ms_4h["bias"] == "bearish")
    )

    # ── 1H Market Structure ─────────────────────────────────────────────────
    ms_1h = detect_market_structure(df_1h)
    result["bias_1h"] = ms_1h["bias"]
    result["details"]["ms_1h"] = ms_1h

    trend_ok_1h = (
        (signal == "BUY"  and ms_1h["bias"] in ("bullish", "neutral")) or
        (signal == "SELL" and ms_1h["bias"] in ("bearish", "neutral"))
    )

    # ── 15M Liquidity Sweep ─────────────────────────────────────────────────
    liq = detect_liquidity_sweep(df_15m)
    result["details"]["liquidity"] = liq

    sweep_ok = liq["swept"] and (
        (signal == "BUY"  and liq["sweep_type"] == "bear_trap") or
        (signal == "SELL" and liq["sweep_type"] == "bull_trap")
    )

    # ── 15M FVG ─────────────────────────────────────────────────────────────
    fvg = detect_fvg(df_15m, current_price)
    result["details"]["fvg"] = fvg

    fvg_ok = fvg["fvg_present"] and (
        (signal == "BUY"  and fvg["fvg_type"] == "bullish") or
        (signal == "SELL" and fvg["fvg_type"] == "bearish") or
        fvg["price_in_fvg"]
    )

    # ── 1H S&D Zones ─────────────────────────────────────────────────────────
    sd = detect_sd_zones(df_1h, current_price)
    result["details"]["sd"] = sd

    sd_ok = (
        (signal == "BUY"  and sd["at_demand"]) or
        (signal == "SELL" and sd["at_supply"])
    )

    # ── 15M S/R Rejection ────────────────────────────────────────────────────
    sr = detect_sr_rejection(df_15m, current_price)
    result["details"]["sr"] = sr

    sr_ok = sr["sr_rejection"]

    # ── BOS / ChoCH on 1H ────────────────────────────────────────────────────
    bos_ok   = ms_1h["bos"]
    choch_ok = ms_1h["choch"]

    # ── Build checks dict ────────────────────────────────────────────────────
    checks = {
        "4h_trend":        trend_ok_4h,
        "1h_bos":          bos_ok,
        "1h_choch":        choch_ok,
        "liquidity_sweep": sweep_ok,
        "sr_rejection":    sr_ok,
        "sd_zone":         sd_ok,
        "fvg_present":     fvg_ok,
    }
    result["checks"] = checks

    # ── Composite score ───────────────────────────────────────────────────────
    score = _score(checks)
    result["score"] = score

    # ── Prop-firm pass criteria ───────────────────────────────────────────────
    # Critical: 4H trend + liquidity sweep must both pass
    if not trend_ok_4h:
        result["failure_reason"] = f"4H trend ({ms_4h['bias']}) disagrees with {signal} signal"
        return result

    if not sweep_ok:
        result["failure_reason"] = "No liquidity sweep confirmed on 15M"
        return result

    if score < 75:
        failing = [k for k, v in checks.items() if not v]
        result["failure_reason"] = f"Score {score}/100 < 75 — failing: {', '.join(failing)}"
        return result

    result["passed"] = True
    return result
