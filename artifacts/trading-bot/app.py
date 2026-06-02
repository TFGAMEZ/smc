import os
import json
import hashlib
import threading
import time as _time
from datetime import datetime
from flask import Flask, request, jsonify, render_template
from flask.json.provider import DefaultJSONProvider
import pytz
import numpy as np

from smc_engine      import run_full_analysis, fetch_ohlcv, resample_to_4h, SYMBOL_TICKERS, NAIROBI_TZ
from sr_engine       import analyse_sr_levels
from news_engine     import refresh_news, get_news_cache, get_risk_level
from ai_engine       import refine_entry
from backtest_engine import run_backtest

# ─── NUMPY-SAFE JSON PROVIDER ─────────────────────────────────────────────────
class _NumpyProvider(DefaultJSONProvider):
    @staticmethod
    def default(obj):
        if isinstance(obj, np.bool_):     return bool(obj)
        if isinstance(obj, np.integer):   return int(obj)
        if isinstance(obj, np.floating):  return float(obj)
        if isinstance(obj, np.ndarray):   return obj.tolist()
        return DefaultJSONProvider.default(obj)

app = Flask(__name__)
app.json_provider_class = _NumpyProvider
app.json = _NumpyProvider(app)

# ─── GLOBAL STATE ─────────────────────────────────────────────────────────────
active_symbol  = "XAUUSD"
trade_history  = []
last_signal    = None
ai_enabled     = False          # OFF by default — saves tokens

price_cache    = {}
price_lock     = threading.Lock()

analysis_cache     = {}
analysis_cache_lock = threading.Lock()
ANALYSIS_CACHE_TTL  = 300       # 5 min

auto_scan_cache     = {}        # {symbol: {BUY:..., SELL:..., scanned_at:...}}
auto_scan_lock      = threading.Lock()
auto_scan_status    = {"running": False, "last_run": None, "error": None}

backtest_cache      = {}
backtest_lock       = threading.Lock()

ALLOWED_SYMBOLS = ["XAUUSD", "NAS100", "US500"]

SESSIONS = {
    "Asia":     (2.0,  5.0),
    "London":   (8.0, 11.0),
    "New York": (15.0, 18.0),
}

# ─── SESSION ──────────────────────────────────────────────────────────────────
def get_session_info():
    now = datetime.now(NAIROBI_TZ)
    h   = now.hour + now.minute / 60.0
    for name, (start, end) in SESSIONS.items():
        if start <= h < end:
            return name, True
    return "Closed", False


# ─── PRICE BACKGROUND THREAD ──────────────────────────────────────────────────
def _fetch_prices_bg():
    import yfinance as yf
    while True:
        for sym, ticker in SYMBOL_TICKERS.items():
            try:
                tk   = yf.Ticker(ticker)
                hist = tk.history(period="2d", interval="1m")
                if hist.empty:
                    continue
                latest   = float(hist["Close"].iloc[-1])
                prev_day = float(hist["Close"].iloc[0])
                change   = round(((latest - prev_day) / max(prev_day, 1)) * 100, 2)
                ts       = datetime.now(NAIROBI_TZ).strftime("%H:%M:%S")
                closes   = hist["Close"].tail(60).tolist()
                with price_lock:
                    price_cache[sym] = {
                        "price": round(latest, 2), "change": change,
                        "ts": ts, "closes": closes,
                    }
            except Exception:
                pass
        _time.sleep(60)

threading.Thread(target=_fetch_prices_bg, daemon=True, name="prices").start()


# ─── AUTO-SCAN BACKGROUND THREAD ──────────────────────────────────────────────
def _run_auto_scan():
    """Scan all symbols for BUY and SELL every 5 minutes."""
    while True:
        auto_scan_status["running"] = True
        auto_scan_status["error"]   = None
        try:
            for sym in ALLOWED_SYMBOLS:
                best_score = -1
                best_dir   = "BUY"
                best_full  = None
                for direction in ("BUY", "SELL"):
                    try:
                        full  = _get_full_analysis(sym, direction)
                        score = (full.get("smc") or {}).get("score", 0)
                        if score > best_score:
                            best_score = score
                            best_dir   = direction
                            best_full  = full
                    except Exception:
                        pass
                if best_full:
                    with auto_scan_lock:
                        auto_scan_cache[sym] = {
                            "direction":   best_dir,
                            "score":       best_score,
                            "passed":      (best_full.get("smc") or {}).get("passed", False),
                            "bias_4h":     (best_full.get("smc") or {}).get("bias_4h", "neutral"),
                            "bias_1h":     (best_full.get("smc") or {}).get("bias_1h", "neutral"),
                            "breakout":    (best_full.get("sr")  or {}).get("breakout_signal"),
                            "context":     ((best_full.get("sr") or {}).get("market_context") or {}).get("context", "RANGE"),
                            "ai_signal":   (best_full.get("ai")  or {}).get("refined_signal", "—"),
                            "ai_conf":     (best_full.get("ai")  or {}).get("confidence", 0),
                            "news_risk":   (best_full.get("news") or {}).get("risk_level", "CLEAR"),
                            "price":       best_full.get("current_price", 0),
                            "failure":     (best_full.get("smc") or {}).get("failure_reason"),
                            "scanned_at":  datetime.now(NAIROBI_TZ).strftime("%H:%M:%S"),
                        }
        except Exception as e:
            auto_scan_status["error"] = str(e)[:120]
        finally:
            auto_scan_status["running"]  = False
            auto_scan_status["last_run"] = datetime.now(NAIROBI_TZ).strftime("%H:%M:%S")
        _time.sleep(300)

threading.Thread(target=_run_auto_scan, daemon=True, name="auto_scan").start()


# ─── HELPERS ──────────────────────────────────────────────────────────────────
def calculate_risk(score: int) -> int | None:
    if score >= 85: return 15
    if score >= 75: return 10
    return None

def calculate_winrate(symbol: str | None = None) -> float:
    trades = [t for t in trade_history if t.get("result") in ("win", "loss")]
    if symbol:
        trades = [t for t in trades if t["symbol"] == symbol]
    if not trades: return 0.0
    return round(sum(1 for t in trades if t["result"] == "win") / len(trades) * 100, 1)

def simulate_result(score: int) -> str:
    win_prob = min(0.90, 0.50 + (score - 75) * 0.02)
    seed     = int(hashlib.md5(str(score + len(trade_history)).encode()).hexdigest(), 16)
    return "win" if (seed % 100) < (win_prob * 100) else "loss"


# ─── FULL ANALYSIS (SMC + S/R + AI, cached) ───────────────────────────────────
def _get_full_analysis(symbol: str, signal: str) -> dict:
    cache_key = f"{symbol}:{signal}:{'ai' if ai_enabled else 'rb'}"
    now_ts    = _time.time()

    with analysis_cache_lock:
        cached = analysis_cache.get(cache_key)
        if cached and (now_ts - cached["ts"]) < ANALYSIS_CACHE_TTL:
            return cached["result"]

    smc           = run_full_analysis(symbol, signal)
    df_1h         = fetch_ohlcv(symbol, "1h",  lookback_days=60)
    df_15m        = fetch_ohlcv(symbol, "15m", lookback_days=10)
    current_price = smc.get("current_price") or 0
    if not current_price and df_15m is not None and not df_15m.empty:
        current_price = float(df_15m["close"].iloc[-1])

    sr   = analyse_sr_levels(df_1h, df_15m, current_price) if current_price else {}
    news = get_news_cache()
    session_name, _ = get_session_info()
    ai   = refine_entry(symbol, signal, current_price, session_name, smc, sr, news, ai_enabled=ai_enabled)

    result = {"smc": smc, "sr": sr, "news": news, "ai": ai, "current_price": current_price}
    with analysis_cache_lock:
        analysis_cache[cache_key] = {"result": result, "ts": now_ts}
    return result


# ─── ROUTES ───────────────────────────────────────────────────────────────────

@app.route("/webhook", methods=["POST"])
def webhook():
    global last_signal
    data = request.get_json(force=True, silent=True)
    if not data:
        return jsonify({"status": "error", "reason": "Invalid JSON"}), 400

    signal    = str(data.get("signal",    "")).upper()
    symbol    = str(data.get("symbol",    "")).upper()
    timeframe = str(data.get("timeframe", "15m"))

    if signal not in ("BUY", "SELL"):
        return jsonify({"status": "rejected", "reason": "signal must be BUY or SELL"}), 400
    if symbol not in ALLOWED_SYMBOLS:
        return jsonify({"status": "rejected", "reason": f"Unknown symbol. Use: {ALLOWED_SYMBOLS}"}), 400
    if symbol != active_symbol:
        return jsonify({"status": "rejected", "reason": f"Symbol {symbol} not active (active: {active_symbol})"}), 400

    session_name, session_active = get_session_info()
    if not session_active:
        return jsonify({"status": "rejected", "reason": "Outside Asia/London/NY session"}), 200

    news_risk = get_risk_level()
    full      = _get_full_analysis(symbol, signal)
    smc       = full.get("smc", {})
    sr        = full.get("sr",  {})
    ai        = full.get("ai",  {})
    news      = full.get("news",{})

    current_price = full.get("current_price", 0)
    score         = smc.get("score", 0)
    checks        = smc.get("checks", {})

    if ai.get("refined_signal") == "WAIT":
        return jsonify({"status": "rejected", "reason": f"AI says WAIT — {ai.get('reasoning','')}", "score": score})

    if not smc.get("passed"):
        return jsonify({"status": "rejected", "reason": smc.get("failure_reason", "SMC failed"), "score": score, "checks": checks})

    risk = calculate_risk(score)
    if risk is None:
        return jsonify({"status": "rejected", "reason": f"Score {score} < 75 threshold"})

    result_sim      = simulate_result(score)
    breakout_signal = (sr or {}).get("breakout_signal")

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
        "score":         score,
        "risk":          f"{risk}%",
        "session":       session_name,
        "news_risk":     news_risk,
        "breakout":      breakout_signal,
        "ai_signal":     ai.get("refined_signal"),
        "ai_confidence": ai.get("confidence"),
        "ai_reasoning":  ai.get("reasoning"),
        "entry_zone":    ai.get("entry_zone"),
        "stop_loss":     ai.get("stop_loss"),
        "take_profit":   ai.get("take_profit"),
        "warnings":      ai.get("warnings", []),
    })


@app.route("/analyze", methods=["POST"])
def analyze():
    data   = request.get_json(force=True, silent=True) or {}
    symbol = str(data.get("symbol", active_symbol)).upper()
    signal = str(data.get("signal", "BUY")).upper()
    if symbol not in ALLOWED_SYMBOLS:
        return jsonify({"error": f"Unknown symbol {symbol}"}), 400
    if signal not in ("BUY", "SELL"):
        return jsonify({"error": "signal must be BUY or SELL"}), 400
    return jsonify(_get_full_analysis(symbol, signal))


@app.route("/scan_cache")
def scan_cache_route():
    with auto_scan_lock:
        data = dict(auto_scan_cache)
    return jsonify({"symbols": data, "status": auto_scan_status, "ai_enabled": ai_enabled})


@app.route("/ai_toggle", methods=["POST"])
def ai_toggle():
    global ai_enabled
    data       = request.get_json(force=True, silent=True) or {}
    ai_enabled = bool(data.get("enabled", not ai_enabled))
    # Bust analysis cache so next scan uses correct mode
    with analysis_cache_lock:
        analysis_cache.clear()
    return jsonify({"ai_enabled": ai_enabled})


@app.route("/backtest", methods=["POST"])
def backtest():
    data   = request.get_json(force=True, silent=True) or {}
    symbol = str(data.get("symbol", "XAUUSD")).upper()
    days   = int(data.get("days", 90))
    days   = max(30, min(days, 180))
    if symbol not in ALLOWED_SYMBOLS:
        return jsonify({"error": f"Unknown symbol {symbol}"}), 400

    cache_key = f"{symbol}:{days}"
    with backtest_lock:
        cached = backtest_cache.get(cache_key)
        # cache backtests for 30 min
        if cached and (_time.time() - cached["ts"]) < 1800:
            return jsonify(cached["result"])

    result = run_backtest(symbol, days)

    with backtest_lock:
        backtest_cache[cache_key] = {"result": result, "ts": _time.time()}
    return jsonify(result)


@app.route("/news")
def news_route():
    return jsonify(get_news_cache())

@app.route("/news/refresh", methods=["POST"])
def news_refresh():
    return jsonify(refresh_news())

@app.route("/prices")
def prices():
    with price_lock:
        return jsonify(dict(price_cache))

@app.route("/set_symbol", methods=["POST"])
def set_symbol():
    global active_symbol
    data = request.get_json(force=True, silent=True) or {}
    sym  = str(data.get("symbol", "")).upper()
    if sym not in ALLOWED_SYMBOLS:
        return jsonify({"status": "error", "reason": f"Allowed: {ALLOWED_SYMBOLS}"}), 400
    active_symbol = sym
    return jsonify({"status": "ok", "active_symbol": active_symbol})

@app.route("/stats")
def stats():
    total  = len(trade_history)
    wins   = sum(1 for t in trade_history if t.get("result") == "win")
    by_sym = {}
    for sym in ALLOWED_SYMBOLS:
        sub  = [t for t in trade_history if t["symbol"] == sym]
        sw   = sum(1 for t in sub if t.get("result") == "win")
        by_sym[sym] = {"trades": len(sub), "wins": sw, "losses": len(sub) - sw,
                       "winrate": round(sw / len(sub) * 100, 1) if sub else 0}
    return jsonify({
        "active_symbol": active_symbol, "total_trades": total,
        "wins": wins, "losses": total - wins,
        "winrate": calculate_winrate(), "by_symbol": by_sym,
        "history": list(reversed(trade_history[-20:])),
    })


@app.route("/")
def dashboard():
    session_name, session_active = get_session_info()
    total  = len(trade_history)
    wins   = sum(1 for t in trade_history if t.get("result") == "win")
    recent = list(reversed(trade_history[-15:]))
    with price_lock:
        prices_snap = dict(price_cache)
    with auto_scan_lock:
        scan_snap = dict(auto_scan_cache)
    news = get_news_cache()
    return render_template(
        "dashboard.html",
        active_symbol   = active_symbol,
        allowed_symbols = ALLOWED_SYMBOLS,
        session_name    = session_name,
        session_active  = session_active,
        last_signal     = last_signal,
        winrate         = calculate_winrate(),
        total           = total,
        wins            = wins,
        losses          = total - wins,
        recent          = recent,
        now_str         = datetime.now(NAIROBI_TZ).strftime("%Y-%m-%d %H:%M:%S"),
        prices          = prices_snap,
        news            = news,
        scan            = scan_snap,
        ai_enabled      = ai_enabled,
        scan_status     = auto_scan_status,
    )


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)
