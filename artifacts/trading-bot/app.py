import os
import json
import hashlib
import threading
import time as _time
from datetime import datetime
from flask import Flask, request, jsonify, render_template
import pytz

from smc_engine import (
    run_full_analysis, fetch_ohlcv, resample_to_4h,
    SYMBOL_TICKERS, NAIROBI_TZ,
)

app = Flask(__name__)

# ─── GLOBAL STATE ────────────────────────────────────────────────────────────
active_symbol = "XAUUSD"
trade_history  = []
last_signal    = None
price_cache    = {}
price_lock     = threading.Lock()

# Analysis cache: avoid hammering yfinance on every webhook
analysis_cache      = {}   # symbol -> {result, ts}
ANALYSIS_CACHE_TTL  = 300  # seconds (5 min)

ALLOWED_SYMBOLS = ["XAUUSD", "NAS100", "US500"]

SESSIONS = {
    "Asia":     (2.0,  5.0),
    "London":   (8.0,  11.0),
    "New York": (15.0, 18.0),
}

# ─── SESSION ─────────────────────────────────────────────────────────────────

def get_session_info():
    now = datetime.now(NAIROBI_TZ)
    h   = now.hour + now.minute / 60.0
    for name, (start, end) in SESSIONS.items():
        if start <= h < end:
            return name, True
    return "Closed", False

# ─── LIVE PRICE BACKGROUND THREAD ────────────────────────────────────────────

def fetch_prices_background():
    while True:
        try:
            import yfinance as yf
            for sym, ticker in SYMBOL_TICKERS.items():
                try:
                    tk   = yf.Ticker(ticker)
                    hist = tk.history(period="2d", interval="1m")
                    if hist.empty:
                        continue
                    latest   = float(hist["Close"].iloc[-1])
                    prev_day = float(hist["Close"].iloc[0])
                    change   = round(((latest - prev_day) / prev_day) * 100, 2)
                    ts       = datetime.now(NAIROBI_TZ).strftime("%H:%M:%S")
                    closes   = hist["Close"].tail(60).tolist()
                    with price_lock:
                        price_cache[sym] = {
                            "price":  round(latest, 2),
                            "change": change,
                            "ts":     ts,
                            "closes": closes,
                        }
                except Exception:
                    pass
        except Exception:
            pass
        _time.sleep(60)

_price_thread = threading.Thread(target=fetch_prices_background, daemon=True)
_price_thread.start()

# ─── RISK ────────────────────────────────────────────────────────────────────

def calculate_risk(score):
    if score >= 85: return 15
    if score >= 75: return 10
    return None

# ─── PROBABILITY / WINRATE ───────────────────────────────────────────────────

def calculate_probability(symbol, signal, score):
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

def calculate_winrate(symbol=None):
    trades = [t for t in trade_history if t.get("result") in ("win", "loss")]
    if symbol:
        trades = [t for t in trades if t["symbol"] == symbol]
    if not trades:
        return 0.0
    wins = sum(1 for t in trades if t["result"] == "win")
    return round((wins / len(trades)) * 100, 1)

def simulate_trade_result(score):
    """Simulate TP=2R / SL=1R outcome using score as probability proxy."""
    win_prob = min(0.90, 0.50 + (score - 75) * 0.02)
    seed = int(hashlib.md5(str(score + len(trade_history)).encode()).hexdigest(), 16)
    return "win" if (seed % 100) < (win_prob * 100) else "loss"

# ─── ANALYSIS CACHE HELPER ───────────────────────────────────────────────────

def get_cached_analysis(symbol, signal):
    """Return cached analysis or run fresh one."""
    cache_key = f"{symbol}:{signal}"
    now_ts    = _time.time()
    cached    = analysis_cache.get(cache_key)
    if cached and (now_ts - cached["ts"]) < ANALYSIS_CACHE_TTL:
        return cached["result"]
    result = run_full_analysis(symbol, signal)
    analysis_cache[cache_key] = {"result": result, "ts": now_ts}
    return result

# ─── WEBHOOK ─────────────────────────────────────────────────────────────────

@app.route("/webhook", methods=["POST"])
def webhook():
    global last_signal

    data = request.get_json(force=True, silent=True)
    if not data:
        return jsonify({"status": "error", "reason": "Invalid JSON"}), 400

    signal    = str(data.get("signal", "")).upper()
    symbol    = str(data.get("symbol", "")).upper()
    timeframe = str(data.get("timeframe", "15m"))
    price_in  = data.get("price")   # optional hint from TradingView

    if signal not in ("BUY", "SELL"):
        return jsonify({"status": "rejected", "reason": "Invalid signal direction"}), 400

    if symbol != active_symbol:
        return jsonify({
            "status": "rejected", "signal": signal, "symbol": symbol,
            "reason": f"Symbol mismatch — active: {active_symbol}",
            "session": get_session_info()[0],
        })

    session_name, session_active = get_session_info()
    if not session_active:
        return jsonify({
            "status": "rejected", "signal": signal, "symbol": symbol,
            "session": session_name,
            "reason": "Low liquidity — trade outside Asia/London/NY window",
        })

    # ── Real SMC Analysis ──────────────────────────────────────────────────
    analysis = get_cached_analysis(symbol, signal)

    if analysis["failure_reason"] == "Could not fetch market data":
        return jsonify({
            "status": "rejected", "signal": signal, "symbol": symbol,
            "session": session_name, "reason": "Market data unavailable — retry shortly",
        })

    score        = analysis["score"]
    checks       = analysis["checks"]
    details      = analysis["details"]
    current_price = analysis.get("current_price") or price_in or 0

    if not analysis["passed"]:
        return jsonify({
            "status":   "rejected",
            "signal":   signal,
            "symbol":   symbol,
            "session":  session_name,
            "score":    score,
            "reason":   analysis["failure_reason"],
            "checks":   checks,
            "bias_4h":  analysis["bias_4h"],
            "bias_1h":  analysis["bias_1h"],
        })

    risk = calculate_risk(score)
    if risk is None:
        return jsonify({
            "status": "rejected", "signal": signal, "symbol": symbol,
            "session": session_name, "reason": f"Score {score} below 75 risk threshold",
        })

    probability = calculate_probability(symbol, signal, score)
    winrate     = calculate_winrate(symbol)
    result      = simulate_trade_result(score)

    trade = {
        "id":          len(trade_history) + 1,
        "symbol":      symbol,
        "signal":      signal,
        "timeframe":   timeframe,
        "price":       round(float(current_price), 4),
        "score":       score,
        "risk":        risk,
        "result":      result,
        "session":     session_name,
        "timestamp":   datetime.now(NAIROBI_TZ).strftime("%Y-%m-%d %H:%M:%S"),
        "probability": probability,
        "bias_4h":     analysis["bias_4h"],
        "bias_1h":     analysis["bias_1h"],
        "checks":      checks,
    }
    trade_history.append(trade)
    last_signal = trade

    return jsonify({
        "status":      "accepted",
        "signal":      signal,
        "symbol":      symbol,
        "price":       round(float(current_price), 4),
        "score":       score,
        "risk":        f"{risk}%",
        "probability": f"{probability}%",
        "winrate":     f"{winrate}%",
        "session":     session_name,
        "result":      result,
        "bias_4h":     analysis["bias_4h"],
        "bias_1h":     analysis["bias_1h"],
        "reason":      "All SMC filters passed — trade accepted",
        "checks":      checks,
    })

# ─── ANALYSIS ROUTE (manual trigger) ─────────────────────────────────────────

@app.route("/analyze", methods=["POST"])
def analyze():
    """Run full SMC analysis and return raw results — for dashboard live scan."""
    data   = request.get_json(force=True, silent=True) or {}
    symbol = str(data.get("symbol", active_symbol)).upper()
    signal = str(data.get("signal", "BUY")).upper()

    if symbol not in ALLOWED_SYMBOLS:
        return jsonify({"error": f"Unknown symbol {symbol}"}), 400
    if signal not in ("BUY", "SELL"):
        return jsonify({"error": "signal must be BUY or SELL"}), 400

    result = run_full_analysis(symbol, signal)
    return jsonify(result)

# ─── PRICES ──────────────────────────────────────────────────────────────────

@app.route("/prices")
def prices():
    with price_lock:
        return jsonify(dict(price_cache))

# ─── STATS ───────────────────────────────────────────────────────────────────

@app.route("/stats")
def stats():
    total  = len(trade_history)
    wins   = sum(1 for t in trade_history if t.get("result") == "win")
    losses = total - wins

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

# ─── SET SYMBOL ──────────────────────────────────────────────────────────────

@app.route("/set_symbol", methods=["POST"])
def set_symbol():
    global active_symbol
    data = request.get_json(force=True, silent=True) or {}
    sym  = str(data.get("symbol", "")).upper()
    if sym not in ALLOWED_SYMBOLS:
        return jsonify({"status": "error",
                        "reason": f"Allowed: {ALLOWED_SYMBOLS}"}), 400
    active_symbol = sym
    return jsonify({"status": "ok", "active_symbol": active_symbol})

# ─── DASHBOARD ───────────────────────────────────────────────────────────────

@app.route("/")
def dashboard():
    session_name, session_active = get_session_info()
    winrate = calculate_winrate()
    total   = len(trade_history)
    wins    = sum(1 for t in trade_history if t.get("result") == "win")
    losses  = total - wins
    recent  = list(reversed(trade_history[-10:]))
    now_str = datetime.now(NAIROBI_TZ).strftime("%Y-%m-%d %H:%M:%S")

    with price_lock:
        prices_snap = dict(price_cache)

    return render_template(
        "dashboard.html",
        active_symbol=active_symbol,
        allowed_symbols=ALLOWED_SYMBOLS,
        session_name=session_name,
        session_active=session_active,
        sessions=SESSIONS,
        last_signal=last_signal,
        winrate=winrate,
        total=total,
        wins=wins,
        losses=losses,
        recent=recent,
        now_str=now_str,
        prices=prices_snap,
    )

# ─── ENTRY POINT ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)
