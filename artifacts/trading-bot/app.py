import os
import json
import math
import hashlib
import threading
import time as _time
from datetime import datetime
from flask import Flask, request, jsonify, render_template
import pytz

app = Flask(__name__)

# ─── GLOBAL STATE ───────────────────────────────────────────────────────────
active_symbol = "XAUUSD"
trade_history  = []
last_signal    = None
price_cache    = {}          # { symbol: {"price": float, "change": float, "ts": str} }
price_lock     = threading.Lock()

NAIROBI_TZ = pytz.timezone("Africa/Nairobi")   # UTC+3

ALLOWED_SYMBOLS = ["XAUUSD", "NAS100", "US500"]

# yfinance ticker mapping
SYMBOL_TICKERS = {
    "XAUUSD": "GC=F",     # Gold futures
    "NAS100": "NQ=F",     # NASDAQ-100 futures
    "US500":  "ES=F",     # S&P 500 futures
}

# ─── SESSION FILTER ──────────────────────────────────────────────────────────

SESSIONS = {
    "Asia":     (2.0,  5.0),    # 02:00–05:00 UTC+3
    "London":   (8.0,  11.0),   # 08:00–11:00 UTC+3
    "New York": (15.0, 18.0),   # 15:00–18:00 UTC+3
}

def get_session_info():
    """Return (session_name, is_active) for current Nairobi time."""
    now = datetime.now(NAIROBI_TZ)
    h   = now.hour + now.minute / 60.0
    for name, (start, end) in SESSIONS.items():
        if start <= h < end:
            return name, True
    return "Closed", False

# ─── LIVE PRICE FETCHER ───────────────────────────────────────────────────────

def fetch_prices_background():
    """Runs in a background thread; refreshes prices every 60 s."""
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

                    # Keep last 60 1-min closes for a sparkline
                    closes = hist["Close"].tail(60).tolist()

                    with price_lock:
                        price_cache[sym] = {
                            "price":   round(latest, 2),
                            "change":  change,
                            "ts":      ts,
                            "closes":  closes,
                        }
                except Exception:
                    pass
        except Exception:
            pass
        _time.sleep(60)

# Start background thread immediately
_thread = threading.Thread(target=fetch_prices_background, daemon=True)
_thread.start()

# ─── SMC ENGINE ──────────────────────────────────────────────────────────────

def simulate_4h_trend(score):    return score >= 60
def simulate_1h_structure(score): return score >= 65
def simulate_liquidity_sweep(score): return score >= 68
def simulate_bos_confirmed(score):   return score >= 63
def simulate_sr_rejection(score):    return score >= 70
def simulate_sd_zone(score):         return score >= 65
def simulate_fvg(score):             return score >= 62

def run_smc_engine(signal, score):
    checks = {
        "4h_trend":        simulate_4h_trend(score),
        "1h_structure":    simulate_1h_structure(score),
        "liquidity_sweep": simulate_liquidity_sweep(score),
        "bos_confirmed":   simulate_bos_confirmed(score),
        "sr_rejection":    simulate_sr_rejection(score),
        "sd_zone":         simulate_sd_zone(score),
        "fvg_present":     simulate_fvg(score),
    }
    failures = [k for k, v in checks.items() if not v]
    if failures:
        return False, checks, "SMC filter failed: " + ", ".join(failures)
    return True, checks, None

# ─── RISK CALCULATOR ─────────────────────────────────────────────────────────

def calculate_risk(score):
    if score >= 85: return 15
    if score >= 75: return 10
    return None

# ─── PROBABILITY ENGINE ──────────────────────────────────────────────────────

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

# ─── BACKTEST SIMULATION ─────────────────────────────────────────────────────

def simulate_trade_result(score):
    win_prob = min(0.90, 0.50 + (score - 75) * 0.02)
    seed = int(hashlib.md5(str(score + len(trade_history)).encode()).hexdigest(), 16)
    return "win" if (seed % 100) < (win_prob * 100) else "loss"

# ─── WEBHOOK ──────────────────────────────────────────────────────────────────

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

    if signal not in ("BUY", "SELL"):
        return jsonify({"status": "rejected", "reason": "Invalid signal direction"}), 400

    # Symbol filter
    if symbol != active_symbol:
        return jsonify({
            "status": "rejected", "signal": signal, "symbol": symbol,
            "reason": f"Symbol mismatch — active: {active_symbol}",
            "session": get_session_info()[0],
        })

    # Session filter
    session_name, session_active = get_session_info()
    if not session_active:
        return jsonify({
            "status": "rejected", "signal": signal, "symbol": symbol,
            "session": session_name,
            "reason": "Low liquidity session — trade outside Asia/London/NY window",
        })

    # Score pre-filter
    if score < 75:
        return jsonify({
            "status": "rejected", "signal": signal, "symbol": symbol,
            "session": session_name,
            "reason": f"Score too low ({score}) — minimum 75 required",
        })

    # SMC engine
    smc_passed, smc_checks, smc_reason = run_smc_engine(signal, score)
    if not smc_passed:
        return jsonify({
            "status": "rejected", "signal": signal, "symbol": symbol,
            "session": session_name, "reason": smc_reason, "checks": smc_checks,
        })

    # Risk
    risk = calculate_risk(score)
    if risk is None:
        return jsonify({
            "status": "rejected", "signal": signal, "symbol": symbol,
            "session": session_name, "reason": "Score below risk threshold",
        })

    probability = calculate_probability(symbol, signal, score)
    winrate     = calculate_winrate(symbol)
    result      = simulate_trade_result(score)

    trade = {
        "id":          len(trade_history) + 1,
        "symbol":      symbol,
        "signal":      signal,
        "timeframe":   timeframe,
        "price":       price,
        "score":       score,
        "risk":        risk,
        "result":      result,
        "session":     session_name,
        "timestamp":   datetime.now(NAIROBI_TZ).strftime("%Y-%m-%d %H:%M:%S"),
        "probability": probability,
    }
    trade_history.append(trade)
    last_signal = trade

    return jsonify({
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
    })

# ─── PRICES ───────────────────────────────────────────────────────────────────

@app.route("/prices")
def prices():
    with price_lock:
        return jsonify(dict(price_cache))

# ─── STATS ────────────────────────────────────────────────────────────────────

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

# ─── SET SYMBOL ───────────────────────────────────────────────────────────────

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

# ─── DASHBOARD ────────────────────────────────────────────────────────────────

@app.route("/")
def dashboard():
    session_name, session_active = get_session_info()
    winrate  = calculate_winrate()
    total    = len(trade_history)
    wins     = sum(1 for t in trade_history if t.get("result") == "win")
    losses   = total - wins
    recent   = list(reversed(trade_history[-10:]))
    now_str  = datetime.now(NAIROBI_TZ).strftime("%Y-%m-%d %H:%M:%S")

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
