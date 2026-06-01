import os
import json
import math
from datetime import datetime, timedelta
from flask import Flask, request, jsonify, render_template
import pytz

app = Flask(__name__)

# ─── GLOBAL STATE ───────────────────────────────────────────────────────────
active_symbol = "XAUUSD"
trade_history = []
last_signal = None

NAIROBI_TZ = pytz.timezone("Africa/Nairobi")  # UTC+3

ALLOWED_SYMBOLS = ["XAUUSD", "NAS100", "US500"]

# ─── SESSION FILTER ──────────────────────────────────────────────────────────

def get_session_info():
    """Return current session name and whether it is active."""
    now = datetime.now(NAIROBI_TZ)
    h = now.hour + now.minute / 60.0

    if 8.0 <= h < 11.0:
        return "London", True
    elif 15.0 <= h < 18.0:
        return "New York", True
    else:
        return "Closed", False

# ─── SMC ENGINE ──────────────────────────────────────────────────────────────

def simulate_4h_trend(signal, score):
    """
    Simulate 4H trend bias check.
    In a live system this would pull real OHLCV data.
    Here we derive it from score and signal direction.
    """
    # A score > 60 suggests the higher-timeframe bias agrees with the signal
    return score >= 60

def simulate_1h_structure(signal, score):
    """
    Simulate 1H structure (BOS / ChoCH) confirmation.
    Requires stronger evidence than 4H.
    """
    return score >= 65

def simulate_liquidity_sweep(score):
    """
    Simulate liquidity sweep detection.
    Stop-hunt above highs (sell) or below lows (buy) must precede entry.
    """
    return score >= 68

def simulate_bos_confirmed(score):
    """
    Simulate Break of Structure or Change of Character confirmation.
    """
    return score >= 63

def simulate_sr_rejection(score):
    """
    Simulate strong Support / Resistance rejection.
    Price must tap a key level and show a rejection candle.
    """
    return score >= 70

def simulate_sd_zone(score):
    """
    Simulate Supply / Demand zone confluence.
    BUY at demand, SELL at supply.
    """
    return score >= 65

def simulate_fvg(score):
    """
    Simulate Fair Value Gap (imbalance) detection.
    Entry preferred inside an FVG retracement.
    """
    return score >= 62

def run_smc_engine(signal, score):
    """
    Run full SMC filter.
    Returns (passed: bool, details: dict, failure_reason: str | None)
    """
    checks = {
        "4h_trend":        simulate_4h_trend(signal, score),
        "1h_structure":    simulate_1h_structure(signal, score),
        "liquidity_sweep": simulate_liquidity_sweep(score),
        "bos_confirmed":   simulate_bos_confirmed(score),
        "sr_rejection":    simulate_sr_rejection(score),
        "sd_zone":         simulate_sd_zone(score),
        "fvg_present":     simulate_fvg(score),
    }

    failures = [k for k, v in checks.items() if not v]

    if failures:
        reason = "SMC filter failed: " + ", ".join(failures)
        return False, checks, reason

    return True, checks, None

# ─── RISK CALCULATOR ─────────────────────────────────────────────────────────

def calculate_risk(score):
    """Prop-firm style risk allocation."""
    if score >= 85:
        return 15
    elif score >= 75:
        return 10
    else:
        return None  # Reject

# ─── PROBABILITY ENGINE ──────────────────────────────────────────────────────

def calculate_probability(symbol, signal, score):
    """
    Winrate of historical trades with same symbol + direction + score range ±10.
    Falls back to 50% when no data exists.
    """
    similar = [
        t for t in trade_history
        if t["symbol"] == symbol
        and t["signal"] == signal
        and abs(t["score"] - score) <= 10
    ]

    if not similar:
        return 50.0

    wins = sum(1 for t in similar if t.get("result") == "win")
    return round((wins / len(similar)) * 100, 1)

# ─── OVERALL WINRATE ────────────────────────────────────────────────────────

def calculate_winrate(symbol=None):
    trades = [t for t in trade_history if t.get("result") in ("win", "loss")]
    if symbol:
        trades = [t for t in trades if t["symbol"] == symbol]
    if not trades:
        return 0.0
    wins = sum(1 for t in trades if t["result"] == "win")
    return round((wins / len(trades)) * 100, 1)

# ─── BACKTEST SIMULATION ─────────────────────────────────────────────────────

def simulate_trade_result(score):
    """
    Deterministic simulation: higher score = higher win probability.
    In production, replace with real P&L tracking.
    TP = 2R, SL = 1R
    """
    win_prob = min(0.90, 0.50 + (score - 75) * 0.02)
    # Use score as a seed so results are reproducible
    import hashlib
    seed = int(hashlib.md5(str(score + len(trade_history)).encode()).hexdigest(), 16)
    return "win" if (seed % 100) < (win_prob * 100) else "loss"

# ─── WEBHOOK ROUTE ────────────────────────────────────────────────────────────

@app.route("/webhook", methods=["POST"])
def webhook():
    global last_signal

    data = request.get_json(force=True, silent=True)
    if not data:
        return jsonify({"status": "error", "reason": "Invalid JSON"}), 400

    signal    = str(data.get("signal", "")).upper()
    symbol    = str(data.get("symbol", "")).upper()
    timeframe = str(data.get("timeframe", ""))
    price     = float(data.get("price", 0))
    score     = float(data.get("score", 0))

    # ── 1. Validate signal direction ────────────────────────────────────────
    if signal not in ("BUY", "SELL"):
        return jsonify({"status": "rejected", "reason": "Invalid signal direction"}), 400

    # ── 2. Symbol filter ────────────────────────────────────────────────────
    if symbol != active_symbol:
        return jsonify({
            "status":   "rejected",
            "signal":   signal,
            "symbol":   symbol,
            "reason":   f"Symbol mismatch — active: {active_symbol}",
            "session":  get_session_info()[0],
        })

    # ── 3. Session filter ───────────────────────────────────────────────────
    session_name, session_active = get_session_info()
    if not session_active:
        return jsonify({
            "status":  "rejected",
            "signal":  signal,
            "symbol":  symbol,
            "session": session_name,
            "reason":  "Low liquidity session — trade outside London/NY window",
        })

    # ── 4. Score pre-filter ─────────────────────────────────────────────────
    if score < 75:
        return jsonify({
            "status":  "rejected",
            "signal":  signal,
            "symbol":  symbol,
            "session": session_name,
            "reason":  f"Score too low ({score}) — minimum 75 required",
        })

    # ── 5. SMC engine ───────────────────────────────────────────────────────
    smc_passed, smc_checks, smc_reason = run_smc_engine(signal, score)
    if not smc_passed:
        return jsonify({
            "status":  "rejected",
            "signal":  signal,
            "symbol":  symbol,
            "session": session_name,
            "reason":  smc_reason,
            "checks":  smc_checks,
        })

    # ── 6. Risk calculator ──────────────────────────────────────────────────
    risk = calculate_risk(score)
    if risk is None:
        return jsonify({
            "status":  "rejected",
            "signal":  signal,
            "symbol":  symbol,
            "session": session_name,
            "reason":  "Score below risk threshold",
        })

    # ── 7. Probability engine ───────────────────────────────────────────────
    probability = calculate_probability(symbol, signal, score)
    winrate     = calculate_winrate(symbol)

    # ── 8. Record trade ─────────────────────────────────────────────────────
    result = simulate_trade_result(score)
    trade = {
        "id":        len(trade_history) + 1,
        "symbol":    symbol,
        "signal":    signal,
        "timeframe": timeframe,
        "price":     price,
        "score":     score,
        "risk":      risk,
        "result":    result,
        "session":   session_name,
        "timestamp": datetime.now(NAIROBI_TZ).strftime("%Y-%m-%d %H:%M:%S"),
        "probability": probability,
    }
    trade_history.append(trade)
    last_signal = trade

    response = {
        "status":      "accepted",
        "signal":      signal,
        "symbol":      symbol,
        "price":       price,
        "score":       score,
        "risk":        f"{risk}%",
        "probability": f"{probability}%",
        "winrate":     f"{winrate}%",
        "session":     session_name,
        "result":      result,
        "reason":      "All SMC filters passed — trade accepted",
        "checks":      smc_checks,
    }
    return jsonify(response)

# ─── STATS ROUTE ─────────────────────────────────────────────────────────────

@app.route("/stats")
def stats():
    total  = len(trade_history)
    wins   = sum(1 for t in trade_history if t.get("result") == "win")
    losses = sum(1 for t in trade_history if t.get("result") == "loss")

    by_symbol = {}
    for sym in ALLOWED_SYMBOLS:
        sym_trades = [t for t in trade_history if t["symbol"] == sym]
        sym_wins   = sum(1 for t in sym_trades if t.get("result") == "win")
        by_symbol[sym] = {
            "trades":  len(sym_trades),
            "wins":    sym_wins,
            "losses":  len(sym_trades) - sym_wins,
            "winrate": round((sym_wins / len(sym_trades) * 100), 1) if sym_trades else 0,
        }

    return jsonify({
        "active_symbol": active_symbol,
        "total_trades":  total,
        "wins":          wins,
        "losses":        losses,
        "winrate":       calculate_winrate(),
        "by_symbol":     by_symbol,
        "history":       list(reversed(trade_history[-20:])),
    })

# ─── SET SYMBOL ROUTE ─────────────────────────────────────────────────────────

@app.route("/set_symbol", methods=["POST"])
def set_symbol():
    global active_symbol
    data = request.get_json(force=True, silent=True) or {}
    sym  = str(data.get("symbol", "")).upper()

    if sym not in ALLOWED_SYMBOLS:
        return jsonify({
            "status": "error",
            "reason": f"Symbol '{sym}' not supported. Allowed: {ALLOWED_SYMBOLS}",
        }), 400

    active_symbol = sym
    return jsonify({"status": "ok", "active_symbol": active_symbol})

# ─── DASHBOARD ROUTE ─────────────────────────────────────────────────────────

@app.route("/")
def dashboard():
    session_name, session_active = get_session_info()
    winrate   = calculate_winrate()
    total     = len(trade_history)
    wins      = sum(1 for t in trade_history if t.get("result") == "win")
    losses    = total - wins
    recent    = list(reversed(trade_history[-10:]))
    now_str   = datetime.now(NAIROBI_TZ).strftime("%Y-%m-%d %H:%M:%S")

    return render_template(
        "dashboard.html",
        active_symbol=active_symbol,
        allowed_symbols=ALLOWED_SYMBOLS,
        session_name=session_name,
        session_active=session_active,
        last_signal=last_signal,
        winrate=winrate,
        total=total,
        wins=wins,
        losses=losses,
        recent=recent,
        now_str=now_str,
    )

# ─── ENTRY POINT ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)
