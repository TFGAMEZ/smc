"""
Backtest Engine
───────────────
Walks historical 1H candles (up to 90 days) through the SMC + S/R rules
without forward-looking bias, simulates trade outcomes, and returns
performance statistics broken down by symbol, session, and direction.

Entry logic (simplified to match live bot):
  - BOS detected on last 10 candles (close > swing high or < swing low)
  - ATR > 0 (volatility filter)
  - Checks session window (Asia/London/NY Nairobi UTC+3)

Trade simulation:
  SL = 1 × ATR from entry
  TP = 2 × ATR from entry (2:1 RR)
  Outcome checked over next 20 candles
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import pytz

from smc_engine import fetch_ohlcv, SYMBOL_TICKERS

NAIROBI_TZ = pytz.timezone("Africa/Nairobi")

SESSIONS = {
    "Asia":     (2.0,  5.0),
    "London":   (8.0, 11.0),
    "New York": (15.0, 18.0),
}


def _session_for_ts(ts) -> str:
    """Return session name for a UTC timestamp."""
    try:
        if ts.tzinfo is None:
            ts = ts.replace(tzinfo=pytz.utc)
        local = ts.astimezone(NAIROBI_TZ)
        h = local.hour + local.minute / 60.0
        for name, (s, e) in SESSIONS.items():
            if s <= h < e:
                return name
    except Exception:
        pass
    return "Off-Session"


def _calc_atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """Average True Range."""
    high  = df["high"]
    low   = df["low"]
    close = df["close"].shift(1)
    tr = pd.concat([high - low, (high - close).abs(), (low - close).abs()], axis=1).max(axis=1)
    return tr.rolling(period).mean()


def _swing_high(df: pd.DataFrame, i: int, left: int = 3) -> float | None:
    """Last swing high looking back from index i."""
    end   = i
    start = max(0, end - 40)
    window = df["high"].iloc[start:end]
    for j in range(len(window) - left, left, -1):
        if window.iloc[j] == window.iloc[j - left: j + left + 1].max():
            return float(window.iloc[j])
    return None


def _swing_low(df: pd.DataFrame, i: int, left: int = 3) -> float | None:
    """Last swing low looking back from index i."""
    end   = i
    start = max(0, end - 40)
    window = df["low"].iloc[start:end]
    for j in range(len(window) - left, left, -1):
        if window.iloc[j] == window.iloc[j - left: j + left + 1].min():
            return float(window.iloc[j])
    return None


def run_backtest(symbol: str, days: int = 90) -> dict:
    """
    Run a walk-forward backtest on 1H candles.

    Returns:
        total_trades  : int
        wins          : int
        losses        : int
        winrate       : float  (%)
        rr            : float  (net R)
        by_session    : dict   {session: {trades, wins, losses, winrate}}
        by_direction  : dict   {BUY/SELL: {trades, wins, losses, winrate}}
        equity_curve  : list[float]   (cumulative R, starting 0)
        trades        : list[dict]    (last 30 trades for display)
        error         : str | None
    """
    empty = {
        "total_trades": 0, "wins": 0, "losses": 0, "winrate": 0.0,
        "rr": 0.0, "by_session": {}, "by_direction": {},
        "equity_curve": [], "trades": [], "symbol": symbol, "days": days, "error": None,
    }

    df = fetch_ohlcv(symbol, "1h", lookback_days=days)
    if df is None or len(df) < 60:
        empty["error"] = "Insufficient historical data"
        return empty

    atr_series = _calc_atr(df)

    results   = []
    equity    = 0.0
    eq_curve  = [0.0]
    MIN_CANDLES = 40   # Need at least this many candles of history

    for i in range(MIN_CANDLES, len(df) - 20):
        ts  = df.index[i]
        atr = float(atr_series.iloc[i])
        if atr <= 0 or np.isnan(atr):
            continue

        session = _session_for_ts(ts)
        if session == "Off-Session":
            continue

        close = float(df["close"].iloc[i])
        sh    = _swing_high(df, i)
        sl    = _swing_low(df, i)
        if sh is None or sl is None:
            continue

        # Entry signals based on BOS
        signal = None
        if close > sh and close - sh < atr * 0.5:   # just broke swing high — bullish BOS
            signal = "BUY"
        elif close < sl and sl - close < atr * 0.5:  # just broke swing low — bearish BOS
            signal = "SELL"

        if signal is None:
            continue

        entry = close
        if signal == "BUY":
            sl_price = entry - atr
            tp_price = entry + 2 * atr
        else:
            sl_price = entry + atr
            tp_price = entry - 2 * atr

        # Simulate outcome over next 20 candles (no lookahead - these are future candles)
        outcome = "timeout"
        for j in range(i + 1, min(i + 21, len(df))):
            h = float(df["high"].iloc[j])
            l = float(df["low"].iloc[j])
            if signal == "BUY":
                if l <= sl_price:
                    outcome = "loss"; break
                if h >= tp_price:
                    outcome = "win";  break
            else:
                if h >= sl_price:
                    outcome = "loss"; break
                if l <= tp_price:
                    outcome = "win";  break

        if outcome == "timeout":
            continue   # skip inconclusive trades

        pnl = 2.0 if outcome == "win" else -1.0
        equity += pnl
        eq_curve.append(round(equity, 2))

        results.append({
            "ts":      str(ts)[:16],
            "symbol":  symbol,
            "signal":  signal,
            "entry":   round(entry, 4),
            "sl":      round(sl_price, 4),
            "tp":      round(tp_price, 4),
            "outcome": outcome,
            "session": session,
            "pnl":     pnl,
        })

    if not results:
        empty["error"] = "No valid signals in period"
        return empty

    total  = len(results)
    wins   = sum(1 for r in results if r["outcome"] == "win")
    losses = total - wins

    by_session: dict = {}
    for r in results:
        s = r["session"]
        if s not in by_session:
            by_session[s] = {"trades": 0, "wins": 0, "losses": 0, "winrate": 0.0}
        by_session[s]["trades"] += 1
        if r["outcome"] == "win":
            by_session[s]["wins"] += 1
        else:
            by_session[s]["losses"] += 1
    for s in by_session:
        t = by_session[s]["trades"]
        w = by_session[s]["wins"]
        by_session[s]["winrate"] = round(w / t * 100, 1) if t else 0.0

    by_direction: dict = {}
    for d in ("BUY", "SELL"):
        sub = [r for r in results if r["signal"] == d]
        t   = len(sub)
        w   = sum(1 for r in sub if r["outcome"] == "win")
        by_direction[d] = {"trades": t, "wins": w, "losses": t - w,
                           "winrate": round(w / t * 100, 1) if t else 0.0}

    return {
        "symbol":       symbol,
        "days":         days,
        "total_trades": total,
        "wins":         wins,
        "losses":       losses,
        "winrate":      round(wins / total * 100, 1),
        "rr":           round(equity, 2),
        "by_session":   by_session,
        "by_direction": by_direction,
        "equity_curve": eq_curve,
        "trades":       list(reversed(results[-30:])),
        "error":        None,
    }
