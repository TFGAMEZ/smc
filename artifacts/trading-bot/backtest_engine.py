"""
Strategy-Aware Backtest Engine
────────────────────────────────
Walk-forward simulation on historical 4H candles.
Classifies each signal as Type A/B/C/D, tracks performance by:
  - Strategy type
  - Market regime (TREND_UP / TREND_DOWN / RANGE / TRANSITION)
  - Session (Asia / London / New York)
  - Score range

Outcome simulation: ATR-based SL (1×) and TP (2×), checked over next 24 candles.
Updates weight engine with results.
"""

import pandas as pd
import numpy as np
import pytz
from datetime import datetime

from smc_engine   import fetch_ohlcv, resample_to_4h, NAIROBI_TZ
from signal_engine import (
    detect_4h_bias_and_regime, _swings, _atr, _find_sd_zones,
    _check_htf_liquidity_sweep, _detect_bos_choch, _check_displacement,
    _check_15m_confirmation, SESSION_SCORES,
)
from weight_engine import weight_engine

SESSIONS = {
    "London":   (8.0,  11.0),
    "New York": (15.0, 18.0),
    "Asia":     (2.0,   5.0),
}


def _session_for(ts) -> str:
    try:
        if ts.tzinfo is None:
            ts = ts.replace(tzinfo=pytz.utc)
        loc = ts.astimezone(NAIROBI_TZ)
        h   = loc.hour + loc.minute / 60.0
        for name, (s, e) in SESSIONS.items():
            if s <= h < e:
                return name
    except Exception:
        pass
    return "Off-Session"


def _score_candle(df_4h: pd.DataFrame, df_1h: pd.DataFrame, i: int,
                  direction: str, bias_res: dict, atr: float) -> dict:
    """Fast scoring for a single candle position during walk-forward."""
    regime   = bias_res["regime"]
    bias     = bias_res["bias"]
    bos_4h   = _detect_bos_choch(df_4h.iloc[:i+1])
    bos_1h   = _detect_bos_choch(df_1h.iloc[:max(0, i*4):]) if len(df_1h) > i*4 else {}
    sweep_4h = _check_htf_liquidity_sweep(df_4h.iloc[:i+1], df_1h.iloc[:max(0,i*4)] if len(df_1h) > i*4 else df_4h.iloc[:i+1])
    ts       = df_4h.index[i]
    session  = _session_for(ts)
    sess_pts = SESSION_SCORES.get(session, 0)

    # Determine strategy type
    if sweep_4h.get("swept") and sweep_4h.get("direction") == direction:
        st = "A"
    elif bos_4h.get("bos") and not bos_4h.get("choch"):
        st = "C"
    elif bias in ("BULLISH", "BEARISH"):
        st = "B"
    else:
        st = "D" if regime == "RANGE" else "A"

    # Base scoring
    s1 = 3 if bos_4h.get("bos") else 1
    s2 = 2  # Assume 1H zone present in historical context
    s3 = 1  # Conservative 15M assumption (no df_15m in backtest)
    s4 = sweep_4h.get("score_pts", 0)
    s5 = 1 if (direction == "BUY" and bias == "BULLISH") or \
              (direction == "SELL" and bias == "BEARISH") else 0
    s6 = 2 if _check_displacement(df_4h.iloc[:i+1], direction) else 0
    s7 = sess_pts
    s8 = 2 if (regime in ("TREND_UP","TREND_DOWN") and st in ("B","C")) or \
              (regime == "RANGE" and st == "D") or \
              (regime == "TRANSITION" and st == "A") else 0

    base   = s1 + s2 + s3 + s4 + s5 + s6 + s7 + s8
    sw     = weight_engine.get_strategy_weight(st)
    rw     = weight_engine.get_regime_multiplier(st, regime)
    final  = round(base * sw * rw, 2)

    return {
        "strategy_type": st,
        "session":       session,
        "regime":        regime,
        "base_score":    base,
        "final_score":   final,
        "sw":            sw, "rw": rw,
    }


def run_backtest(symbol: str = "XAUUSD", days: int = 90) -> dict:
    """
    Walk-forward backtest on 4H candles.
    Returns comprehensive performance statistics.
    """
    empty = {
        "symbol": symbol, "days": days, "total_trades": 0, "wins": 0, "losses": 0,
        "winrate": 0, "net_rr": 0, "by_type": {}, "by_regime": {}, "by_session": {},
        "by_score_range": {}, "equity_curve": [0], "trades": [], "error": None,
        "best_combos": [],
    }

    df_1h_raw = fetch_ohlcv(symbol, "1h", lookback_days=days)
    if df_1h_raw is None or len(df_1h_raw) < 60:
        empty["error"] = "Insufficient historical data"
        return empty

    df_4h = resample_to_4h(df_1h_raw)
    if len(df_4h) < 30:
        empty["error"] = "Insufficient 4H candles"
        return empty

    atr_s = pd.Series(
        pd.concat([df_4h["high"]-df_4h["low"],
                   (df_4h["high"]-df_4h["close"].shift(1)).abs(),
                   (df_4h["low"] -df_4h["close"].shift(1)).abs()], axis=1).max(axis=1)
    ).rolling(14).mean()

    results  = []
    equity   = 0.0
    eq_curve = [0.0]
    MIN_I    = 30

    for i in range(MIN_I, len(df_4h) - 24):
        atr = float(atr_s.iloc[i])
        if np.isnan(atr) or atr <= 0:
            continue

        close   = float(df_4h["close"].iloc[i])
        ts      = df_4h.index[i]
        session = _session_for(ts)
        if session == "Off-Session":
            continue

        bias_res = detect_4h_bias_and_regime(df_4h.iloc[:i+1])
        bias     = bias_res["bias"]
        regime   = bias_res["regime"]

        # Determine signal direction from bias + sweeps
        sweep = _check_htf_liquidity_sweep(df_4h.iloc[:i+1], df_4h.iloc[:i+1])
        if sweep.get("swept"):
            direction = sweep["direction"]
        elif bias == "BULLISH":
            direction = "BUY"
        elif bias == "BEARISH":
            direction = "SELL"
        else:
            continue   # No clear bias

        scored = _score_candle(df_4h, df_1h_raw, i, direction, bias_res, atr)
        if scored["final_score"] < 8.0:
            continue

        st = scored["strategy_type"]

        # Simulate: SL = 1×ATR, TP = 2×ATR
        entry  = close
        sl_p   = entry - atr if direction == "BUY" else entry + atr
        tp_p   = entry + 2 * atr if direction == "BUY" else entry - 2 * atr

        outcome = None
        for j in range(i + 1, min(i + 25, len(df_4h))):
            hi = float(df_4h["high"].iloc[j])
            lo = float(df_4h["low"].iloc[j])
            if direction == "BUY":
                if lo <= sl_p:   outcome = "loss"; break
                if hi >= tp_p:   outcome = "win";  break
            else:
                if hi >= sl_p:   outcome = "loss"; break
                if lo <= tp_p:   outcome = "win";  break

        if outcome is None:
            continue  # Inconclusive

        pnl    = 2.0 if outcome == "win" else -1.0
        equity += pnl
        eq_curve.append(round(equity, 2))

        results.append({
            "ts":            str(ts)[:16],
            "direction":     direction,
            "strategy_type": st,
            "regime":        regime,
            "session":       session,
            "base_score":    scored["base_score"],
            "final_score":   scored["final_score"],
            "entry":         round(entry, 2),
            "sl":            round(sl_p, 2),
            "tp":            round(tp_p, 2),
            "outcome":       outcome,
            "pnl":           pnl,
        })

    if not results:
        empty["error"] = "No signals generated in period"
        return empty

    total  = len(results)
    wins   = sum(1 for r in results if r["outcome"] == "win")
    losses = total - wins

    def _group(key, possible_vals=None):
        vals = possible_vals or list({r[key] for r in results})
        out  = {}
        for v in vals:
            sub  = [r for r in results if r[key] == v]
            if not sub: continue
            sw   = sum(1 for r in sub if r["outcome"] == "win")
            sl_  = len(sub) - sw
            wr   = round(sw / len(sub) * 100, 1)
            avg_rr = round(sum(r["pnl"] for r in sub if r["outcome"]=="win") / max(sw,1), 2)
            exp   = round((wr/100) * avg_rr - (1 - wr/100), 3)
            out[v] = {"trades": len(sub), "wins": sw, "losses": sl_, "winrate": wr,
                      "avg_rr": avg_rr, "expectancy": exp}
        return out

    by_type    = _group("strategy_type", ["A","B","C","D"])
    by_regime  = _group("regime")
    by_session = _group("session", ["Asia","London","New York"])

    # Score range breakdown
    by_score: dict = {}
    for r in results:
        fs = r["final_score"]
        bucket = f"{int(fs//2)*2}-{int(fs//2)*2+2}"
        if bucket not in by_score:
            by_score[bucket] = {"trades":0,"wins":0,"losses":0}
        by_score[bucket]["trades"] += 1
        if r["outcome"] == "win": by_score[bucket]["wins"] += 1
        else:                     by_score[bucket]["losses"] += 1
    for b in by_score:
        t = by_score[b]["trades"]
        w = by_score[b]["wins"]
        by_score[b]["winrate"] = round(w/t*100,1) if t else 0

    # Best type+regime+session combos
    combo_map: dict = {}
    for r in results:
        k = f"{r['strategy_type']}+{r['regime'][:5]}+{r['session'][:3]}"
        combo_map.setdefault(k, {"trades":0,"wins":0})
        combo_map[k]["trades"] += 1
        if r["outcome"]=="win": combo_map[k]["wins"] += 1
    best_combos = sorted(
        [{"combo":k,"trades":v["trades"],"wins":v["wins"],
          "winrate":round(v["wins"]/v["trades"]*100,1)}
         for k,v in combo_map.items() if v["trades"]>=3],
        key=lambda x: x["winrate"], reverse=True
    )[:8]

    # Update weights from backtest results
    perf_stats = {
        "by_type": {k: {
            "trades": v["trades"], "wins": v["wins"],
            "winrate": v["winrate"], "avg_rr": v["avg_rr"],
            "expectancy": v["expectancy"],
        } for k, v in by_type.items()}
    }
    weight_engine.update_from_stats(perf_stats)

    return {
        "symbol":         symbol,
        "days":           days,
        "total_trades":   total,
        "wins":           wins,
        "losses":         losses,
        "winrate":        round(wins / total * 100, 1),
        "net_rr":         round(equity, 2),
        "by_type":        by_type,
        "by_regime":      by_regime,
        "by_session":     by_session,
        "by_score_range": by_score,
        "equity_curve":   eq_curve,
        "best_combos":    best_combos,
        "trades":         list(reversed(results[-30:])),
        "error":          None,
    }
