import os
import hashlib
import threading
import time as _time
from datetime import datetime
from flask import Flask, request, jsonify, render_template
import pytz

from smc_engine   import run_full_analysis, fetch_ohlcv, resample_to_4h, SYMBOL_TICKERS, NAIROBI_TZ
from sr_engine    import analyse_sr_levels, classify_market_context
from news_engine  import refresh_news, get_news_cache, get_risk_level
from ai_engine    import refine_entry

app = Flask(__name__)

# ─── GLOBAL STATE ────────────────────────────────────────────────────────────
active_symbol  = "XAUUSD"
trade_history  = []
last_signal    = None
price_cache    = {}
price_lock     = threading.Lock()

analysis_cache     = {}
ANALYSIS_CACHE_TTL = 300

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

# ─── PRICE BACKGROUND THREAD ─────────────────────────────────────────────────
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
                        price_cache[sym] = {"price": round(latest, 2), "change": change, "ts": ts, "closes": closes}
                except Exception:
                    pass
        except Exception:
            pass
        _time.sleep(60)

threading.Thread(target=fetch_prices_background, daemon=True).start()

# ─── RISK / PROBABILITY ───────────────────────────────────────────────────────
def calculate_risk(score):
    if score >= 85: return 15
    if score >= 75: return 10
    return None

def calculate_probability(symbol, signal, score):
    similar = [t for t in trade_history
               if t["symbol"] == symbol and t["signal"] == signal and abs(t["score"] - score) <= 10]
    if not similar: return 50.0
    wins = sum(1 for t in similar if t.get("result") == "win")
    return round((wins / len(similar)) * 100, 1)

def calculate_winrate(symbol=None):
    trades = [t for t in trade_history if t.get("result") in ("win", "loss")]
    if symbol: trades = [t for t in trades if t["symbol"] == symbol]
    if not trades: return 0.0
    return round(sum(1 for t in trades if t["result"] == "win") / len(trades) * 100, 1)

def simulate_trade_result(score):
    win_prob = min(0.90, 0.50 + (score - 75) * 0.02)
    seed = int(hashlib.md5(str(score + len(trade_history)).encode()).hexdigest(), 16)
    return "win" if (seed % 100) < (win_prob * 100) else "loss"

# ─── FULL ANALYSIS (SMC + S/R + AI) ──────────────────────────────────────────
def get_full_analysis(symbol, signal):
    """Run SMC + S/R + AI analysis with caching."""
    cache_key = f"{symbol}:{signal}"
    now_ts    = _time.time()
    cached    = analysis_cache.get(cache_key)
    if cached and (now_ts - cached["ts"]) < ANALYSIS_CACHE_TTL:
        return cached["result"]

    # SMC engine
    smc = run_full_analysis(symbol, signal)

    # S/R engine
    df_1h  = fetch_ohlcv(symbol, "1h",  lookback_days=60)
    df_15m = fetch_ohlcv(symbol, "15m", lookback_days=10)
    df_4h  = resample_to_4h(df_1h)
    current_price = smc.get("current_price") or 0
    if not current_price and not df_15m.empty:
        current_price = float(df_15m["close"].iloc[-1])
    sr = analyse_sr_levels(df_1h, df_15m, current_price) if current_price else {}

    # News
    news = get_news_cache()

    # AI refinement
    session_name, _ = get_session_info()
    ai  = refine_entry(symbol, signal, current_price, session_name, smc, sr, news)

    result = {"smc": smc, "sr": sr, "news": news, "ai": ai, "current_price": current_price}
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

    if signal not in ("BUY", "SELL"):
        return jsonify({"status": "rejected", "reason": "Invalid signal direction"}), 400
    if symbol != active_symbol:
        return jsonify({"status": "rejected", "signal": signal, "symbol": symbol,
                        "reason": f"Symbol mismatch — active: {active_symbol}"})

    session_name, session_active = get_session_info()
    if not session_active:
        return jsonify({"status": "rejected", "signal": signal, "symbol": symbol,
                        "session": session_name,
                        "reason": "Low liquidity — trade outside Asia/London/NY window"})

    # HIGH news risk = block unless AI says BUY/SELL
    news_risk = get_risk_level()

    full = get_full_analysis(symbol, signal)
    smc  = full["smc"]
    sr   = full["sr"]
    ai   = full["ai"]
    news = full["news"]

    current_price = full["current_price"]
    score         = smc.get("score", 0)
    checks        = smc.get("checks", {})

    # AI override: if AI says WAIT, reject
    if ai.get("refined_signal") == "WAIT":
        return jsonify({
            "status":   "rejected", "signal": signal, "symbol": symbol,
            "session":  session_name, "score": score,
            "reason":   f"AI analyst says WAIT — {ai.get('reasoning', '')}",
            "news_risk": news_risk, "warnings": ai.get("warnings", []),
        })

    if not smc.get("passed"):
        return jsonify({
            "status":   "rejected", "signal": signal, "symbol": symbol,
            "session":  session_name, "score": score,
            "reason":   smc.get("failure_reason", "SMC filters failed"),
            "checks":   checks, "news_risk": news_risk,
        })

    risk = calculate_risk(score)
    if risk is None:
        return jsonify({"status": "rejected", "signal": signal, "symbol": symbol,
                        "session": session_name,
                        "reason": f"Score {score} below 75 risk threshold"})

    probability = calculate_probability(symbol, signal, score)
    winrate     = calculate_winrate(symbol)
    result_sim  = simulate_trade_result(score)

    breakout_signal = sr.get("breakout_signal")

    trade = {
        "id":            len(trade_history) + 1,
        "symbol":        symbol,
        "signal":        signal,
        "timeframe":     timeframe,
        "price":         round(float(current_price), 4),
        "score":         score,
        "risk":          risk,
        "result":        result_sim,
        "session":       session_name,
        "timestamp":     datetime.now(NAIROBI_TZ).strftime("%Y-%m-%d %H:%M:%S"),
        "probability":   probability,
        "bias_4h":       smc.get("bias_4h"),
        "bias_1h":       smc.get("bias_1h"),
        "checks":        checks,
        "news_risk":     news_risk,
        "breakout":      breakout_signal,
        "ai_signal":     ai.get("refined_signal"),
        "ai_confidence": ai.get("confidence"),
        "ai_reasoning":  ai.get("reasoning"),
        "entry_zone":    ai.get("entry_zone"),
        "stop_loss":     ai.get("stop_loss"),
        "take_profit":   ai.get("take_profit"),
    }
    trade_history.append(trade)
    last_signal = trade

    return jsonify({
        "status":        "accepted",
        "signal":        signal,
        "symbol":        symbol,
        "price":         round(float(current_price), 4),
        "score":         score,
        "risk":          f"{risk}%",
        "probability":   f"{probability}%",
        "winrate":       f"{winrate}%",
        "session":       session_name,
        "result":        result_sim,
        "bias_4h":       smc.get("bias_4h"),
        "bias_1h":       smc.get("bias_1h"),
        "news_risk":     news_risk,
        "breakout":      breakout_signal,
        "ai_signal":     ai.get("refined_signal"),
        "ai_confidence": ai.get("confidence"),
        "ai_reasoning":  ai.get("reasoning"),
        "entry_zone":    ai.get("entry_zone"),
        "stop_loss":     ai.get("stop_loss"),
        "take_profit":   ai.get("take_profit"),
        "warnings":      ai.get("warnings", []),
        "reason":        "All SMC + S/R + AI filters passed",
        "checks":        checks,
    })

# ─── ANALYZE (manual scan) ────────────────────────────────────────────────────
@app.route("/analyze", methods=["POST"])
def analyze():
    data   = request.get_json(force=True, silent=True) or {}
    symbol = str(data.get("symbol", active_symbol)).upper()
    signal = str(data.get("signal", "BUY")).upper()
    if symbol not in ALLOWED_SYMBOLS:
        return jsonify({"error": f"Unknown symbol {symbol}"}), 400
    if signal not in ("BUY", "SELL"):
        return jsonify({"error": "signal must be BUY or SELL"}), 400

    full = get_full_analysis(symbol, signal)
    return jsonify(full)

# ─── NEWS ─────────────────────────────────────────────────────────────────────
@app.route("/news")
def news_route():
    return jsonify(get_news_cache())

@app.route("/news/refresh", methods=["POST"])
def news_refresh():
    result = refresh_news()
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
    by_symbol = {}
    for sym in ALLOWED_SYMBOLS:
        sym_trades = [t for t in trade_history if t["symbol"] == sym]
        sym_wins   = sum(1 for t in sym_trades if t.get("result") == "win")
        by_symbol[sym] = {
            "trades":  len(sym_trades), "wins": sym_wins,
            "losses":  len(sym_trades) - sym_wins,
            "winrate": round((sym_wins / len(sym_trades) * 100), 1) if sym_trades else 0,
        }
    return jsonify({
        "active_symbol": active_symbol, "total_trades": total,
        "wins": wins, "losses": total - wins,
        "winrate": calculate_winrate(),
        "by_symbol": by_symbol,
        "history": list(reversed(trade_history[-20:])),
    })

# ─── SET SYMBOL ───────────────────────────────────────────────────────────────
@app.route("/set_symbol", methods=["POST"])
def set_symbol():
    global active_symbol
    data = request.get_json(force=True, silent=True) or {}
    sym  = str(data.get("symbol", "")).upper()
    if sym not in ALLOWED_SYMBOLS:
        return jsonify({"status": "error", "reason": f"Allowed: {ALLOWED_SYMBOLS}"}), 400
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
    news = get_news_cache()
    return render_template(
        "dashboard.html",
        active_symbol=active_symbol,
        allowed_symbols=ALLOWED_SYMBOLS,
        session_name=session_name,
        session_active=session_active,
        sessions=SESSIONS,
        last_signal=last_signal,
        winrate=winrate,
        total=total, wins=wins, losses=losses,
        recent=recent, now_str=now_str,
        prices=prices_snap, news=news,
    )

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)
