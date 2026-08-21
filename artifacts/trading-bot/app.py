"""
SMC Trading Bot — Flask Application
─────────────────────────────────────
Routes:
  GET  /                → dashboard
  GET  /prices          → live price cache
  GET  /active_signals  → all active (open) signals from journal
  GET  /journal         → recent signal history (last 50)
  GET  /weights         → current strategy weights A/B/C/D
  GET  /scan_status     → auto-scan thread status + last result
  GET  /stats           → win/loss/winrate stats
  POST /analyze         → on-demand deep scan
  POST /backtest        → walk-forward backtest
  POST /ai_toggle       → enable/disable GPT refinement
  POST /set_symbol      → change active symbol
  POST /outcome         → manually record signal outcome
  GET  /news            → news cache
  POST /news/refresh    → force refresh news
  GET  /telegram/status → Telegram connection/channel status
  POST /telegram/verify → verify the bot and configured channel
  GET  /telegram/discover → discover channels with recent bot posts
  POST /telegram/test → send a test message to the configured channel

Background threads:
  Price fetch     — every 60s  (Twelve Data 1-min candles)
  Signal scan     — every 10min (full MTF analysis, dedup, saves to journal)
  Active monitor  — every 10s  (check active signals vs price → auto-close TP/SL)
  Daily restart   — 00:30 Nairobi (clean process restart via sys.exit)
"""

import os
import sys
import json
import hashlib
import threading
import time as _time
from datetime import datetime
import numpy as np
from flask import Flask, request, jsonify, render_template
from flask.json.provider import DefaultJSONProvider
import pytz

from smc_engine    import SYMBOL_TICKERS, NAIROBI_TZ
from news_engine   import refresh_news, get_news_cache, get_risk_level
from signal_engine import generate_signal, detect_4h_bias_and_regime
from smc_engine    import fetch_ohlcv, resample_to_4h
from backtest_engine import run_backtest
from weight_engine import weight_engine
from telegram_alerts import (
    configured as telegram_configured,
    discover_channels,
    get_status as telegram_status,
    send_signal_alert,
    verify as verify_telegram,
)
from journal_db    import (
    save_signal, update_outcome, get_active_signals,
    get_recent_signals, get_performance_stats, is_duplicate,
)

# ─── NUMPY-SAFE JSON ─────────────────────────────────────────────────────────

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
ALLOWED_SYMBOLS  = ["XAUUSD", "NAS100", "US500"]
active_symbol    = "XAUUSD"
ai_enabled       = False

price_cache      = {}
price_lock       = threading.Lock()

last_scan_result = {}           # Most recent signal scan output
scan_lock        = threading.Lock()
scan_status      = {
    "running": False, "last_run": None,
    "next_run": None, "error": None,
    "signals_generated": 0,
}

backtest_cache   = {}
bt_lock          = threading.Lock()

# ─── PRICE THREAD ─────────────────────────────────────────────────────────────
def _fetch_prices():
    while True:
        # XAUUSD is the primary instrument. Avoid spending Twelve Data
        # credits polling secondary indices that are not part of the signal.
        for sym in ("XAUUSD",):
            try:
                hist = fetch_ohlcv(sym, "1min", lookback_days=2)
                if hist.empty:
                    continue
                latest   = float(hist["close"].iloc[-1])
                prev_day = float(hist["close"].iloc[0])
                change   = round(((latest - prev_day) / max(prev_day, 1)) * 100, 2)
                closes   = hist["close"].tail(60).tolist()
                with price_lock:
                    price_cache[sym] = {
                        "price":  round(latest, 2),
                        "change": change,
                        "ts":     datetime.now(NAIROBI_TZ).strftime("%H:%M:%S"),
                        "closes": closes,
                    }
            except Exception:
                pass
        with price_lock:
            for sym in ("NAS100", "US500"):
                if sym not in price_cache:
                    price_cache[sym] = {
                        "price": None,
                        "change": 0,
                        "ts": "Not enabled",
                        "closes": [],
                        "unavailable": True,
                    }
        _time.sleep(60)

threading.Thread(target=_fetch_prices, daemon=True, name="prices").start()


# ─── ACTIVE SIGNAL MONITOR (10s) ─────────────────────────────────────────────
def _monitor_active():
    """Check every 10s whether any active signal has hit its TP or SL."""
    while True:
        try:
            actives = get_active_signals()
            if actives:
                with price_lock:
                    p_snap = dict(price_cache)
                for sig in actives:
                    sym = sig.get("symbol", "XAUUSD")
                    p   = p_snap.get(sym, {}).get("price")
                    if not p:
                        continue
                    sl  = sig.get("stop_loss")
                    tp  = sig.get("take_profit")
                    sid = sig["id"]
                    direction = sig.get("direction", "BUY")

                    if sl and tp:
                        if direction == "BUY":
                            if p <= sl:
                                update_outcome(sid, "loss", -1.0, "SL hit by live price")
                            elif p >= tp:
                                rr = sig.get("rr_ratio", 2.0) or 2.0
                                update_outcome(sid, "win", float(rr), "TP hit by live price")
                        else:
                            if p >= sl:
                                update_outcome(sid, "loss", -1.0, "SL hit by live price")
                            elif p <= tp:
                                rr = sig.get("rr_ratio", 2.0) or 2.0
                                update_outcome(sid, "win", float(rr), "TP hit by live price")
        except Exception:
            pass
        _time.sleep(10)

threading.Thread(target=_monitor_active, daemon=True, name="monitor").start()


# ─── SIGNAL SCAN THREAD (10 min) ─────────────────────────────────────────────
def _scan_loop():
    """Generate signals every 10 minutes. Deduplicates automatically."""
    _time.sleep(30)   # Give prices time to load first
    while True:
        scan_status["running"] = True
        scan_status["error"]   = None
        scan_status["next_run"] = None
        try:
            sig = generate_signal("XAUUSD")

            with scan_lock:
                last_scan_result.clear()
                last_scan_result.update(sig)

            if sig.get("signal"):
                dedup = sig.get("dedup_hash", "")
                if dedup and not is_duplicate(dedup):
                    db_row = {
                        "symbol":          sig["symbol"],
                        "direction":       sig["direction"],
                        "strategy_type":   sig["strategy_type"],
                        "regime":          sig["regime"],
                        "session":         sig["session"],
                        "base_score":      sig["base_score"],
                        "final_score":     sig["final_score"],
                        "score_breakdown": sig.get("score_breakdown", {}),
                        "zone_top":        sig.get("zone_top"),
                        "zone_bottom":     sig.get("zone_bottom"),
                        "zone_freshness":  sig.get("zone_freshness"),
                        "entry_price":     sig.get("current_price"),
                        "stop_loss":       sig.get("stop_loss"),
                        "take_profit":     sig.get("take_profit"),
                        "rr_ratio":        sig.get("rr_ratio"),
                        "strategy_weight": sig.get("strategy_weight"),
                        "regime_weight":   sig.get("regime_weight"),
                        "dedup_hash":      dedup,
                        "timestamp":       sig.get("timestamp"),
                    }
                    saved_id = save_signal(db_row)
                    if saved_id > 0:
                        alert_result = send_signal_alert(sig, saved_id)
                        if not alert_result.get("ok") and not alert_result.get("skipped"):
                            scan_status["telegram_error"] = alert_result.get("description", "Telegram alert failed")
                    scan_status["signals_generated"] = scan_status.get("signals_generated", 0) + 1
        except Exception as e:
            scan_status["error"] = str(e)[:200]
        finally:
            scan_status["running"]  = False
            scan_status["last_run"] = datetime.now(NAIROBI_TZ).strftime("%H:%M:%S")
            nxt = datetime.now(NAIROBI_TZ)
            scan_status["next_run"] = nxt.strftime("%H:%M") + " + 10min"
        _time.sleep(600)   # 10 minutes

threading.Thread(target=_scan_loop, daemon=True, name="scanner").start()


# ─── DAILY / WEEKEND RESTART ─────────────────────────────────────────────────
def _restart_scheduler():
    """
    Restart the process at 00:30 Nairobi every day (clean nightly restart).
    On weekends (Sat/Sun) also restart at 01:00 to pick up any updates.
    The workflow manager will restart the process automatically after exit.
    """
    while True:
        try:
            now = datetime.now(NAIROBI_TZ)
            h, m, dow = now.hour, now.minute, now.weekday()
            # Nightly at 00:30
            if h == 0 and 30 <= m <= 32:
                sys.exit(0)
            # Weekend at 01:00 Sat / Sun
            if dow in (5, 6) and h == 1 and 0 <= m <= 2:
                sys.exit(0)
        except SystemExit:
            raise
        except Exception:
            pass
        _time.sleep(60)

threading.Thread(target=_restart_scheduler, daemon=True, name="scheduler").start()


# ─── HELPERS ──────────────────────────────────────────────────────────────────
def _get_session():
    now = datetime.now(NAIROBI_TZ)
    h   = now.hour + now.minute / 60.0
    for name, (s, e) in [("Asia",(2,5)),("London",(8,11)),("New York",(15,18))]:
        if s <= h < e:
            return name, True
    return "Closed", False


# ─── ROUTES ───────────────────────────────────────────────────────────────────

@app.route("/prices")
def prices():
    with price_lock:
        return jsonify(dict(price_cache))


@app.route("/active_signals")
def active_signals():
    sigs = get_active_signals()
    # Enrich with live price and current P&L
    with price_lock:
        p_snap = dict(price_cache)
    for s in sigs:
        sym  = s.get("symbol", "XAUUSD")
        price = p_snap.get(sym, {}).get("price", 0)
        s["live_price"] = price
        if price and s.get("entry_price") and s.get("stop_loss") and s.get("take_profit"):
            entry = s["entry_price"]
            sl    = s["stop_loss"]
            tp    = s["take_profit"]
            if s.get("direction") == "BUY":
                s["unrealized_r"] = round((price - entry) / max(abs(entry - sl), 1e-6), 2)
            else:
                s["unrealized_r"] = round((entry - price) / max(abs(entry - sl), 1e-6), 2)
        else:
            s["unrealized_r"] = None
        # Parse score_breakdown if stored as string
        if isinstance(s.get("score_breakdown"), str):
            try:
                s["score_breakdown"] = json.loads(s["score_breakdown"])
            except Exception:
                pass
    return jsonify(sigs)


@app.route("/journal")
def journal():
    limit = int(request.args.get("limit", 50))
    sigs  = get_recent_signals(limit)
    for s in sigs:
        if isinstance(s.get("score_breakdown"), str):
            try:
                s["score_breakdown"] = json.loads(s["score_breakdown"])
            except Exception:
                pass
    return jsonify(sigs)


@app.route("/weights")
def weights():
    w    = weight_engine.get_all_weights()
    perf = get_performance_stats()
    return jsonify({
        "weights":     w,
        "performance": perf,
        "ai_enabled":  ai_enabled,
    })


@app.route("/scan_status")
def scan_status_route():
    with scan_lock:
        sr = dict(last_scan_result)
    if isinstance(sr.get("score_breakdown"), dict):
        pass  # already dict
    return jsonify({
        "status":      dict(scan_status),
        "last_signal": sr,
        "ai_enabled":  ai_enabled,
    })


@app.route("/stats")
def stats():
    perf  = get_performance_stats()
    total = sum(v.get("trades",0) for v in perf["by_type"].values())
    wins  = sum(v.get("wins",0)   for v in perf["by_type"].values())
    wr    = round(wins / total * 100, 1) if total else 0
    return jsonify({
        "total": total, "wins": wins, "losses": total - wins,
        "winrate": wr,
        "by_type": perf["by_type"],
        "best_combos": perf["best_combos"],
        "weights": weight_engine.get_all_weights(),
        "threshold": weight_engine.get_dynamic_threshold(wr),
    })


@app.route("/analyze", methods=["POST"])
def analyze():
    data   = request.get_json(force=True, silent=True) or {}
    symbol = str(data.get("symbol", "XAUUSD")).upper()
    if symbol not in ALLOWED_SYMBOLS:
        return jsonify({"error": f"Unknown symbol {symbol}"}), 400
    try:
        result = generate_signal(symbol)
        return jsonify(result)
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/backtest", methods=["POST"])
def backtest():
    data   = request.get_json(force=True, silent=True) or {}
    symbol = str(data.get("symbol", "XAUUSD")).upper()
    days   = int(data.get("days", 90))
    days   = max(30, min(days, 180))
    if symbol not in ALLOWED_SYMBOLS:
        return jsonify({"error": f"Unknown symbol {symbol}"}), 400

    cache_key = f"{symbol}:{days}"
    with bt_lock:
        cached = backtest_cache.get(cache_key)
        if cached and (_time.time() - cached["ts"]) < 1800:
            return jsonify(cached["result"])

    result = run_backtest(symbol, days)
    with bt_lock:
        backtest_cache[cache_key] = {"result": result, "ts": _time.time()}
    return jsonify(result)


@app.route("/outcome", methods=["POST"])
def record_outcome():
    data   = request.get_json(force=True, silent=True) or {}
    sig_id = data.get("id")
    outcome= str(data.get("outcome", "")).lower()
    rr     = float(data.get("rr", 0))
    reason = str(data.get("reason", ""))
    if not sig_id or outcome not in ("win", "loss", "invalid"):
        return jsonify({"error": "Provide id and outcome (win/loss/invalid)"}), 400
    update_outcome(int(sig_id), outcome, rr, reason)
    return jsonify({"status": "ok"})


@app.route("/ai_toggle", methods=["POST"])
def ai_toggle():
    global ai_enabled
    data       = request.get_json(force=True, silent=True) or {}
    ai_enabled = bool(data.get("enabled", not ai_enabled))
    return jsonify({"ai_enabled": ai_enabled})


@app.route("/set_symbol", methods=["POST"])
def set_symbol():
    global active_symbol
    data = request.get_json(force=True, silent=True) or {}
    sym  = str(data.get("symbol", "")).upper()
    if sym not in ALLOWED_SYMBOLS:
        return jsonify({"error": f"Allowed: {ALLOWED_SYMBOLS}"}), 400
    active_symbol = sym
    return jsonify({"active_symbol": active_symbol})


@app.route("/news")
def news_route():
    return jsonify(get_news_cache())

@app.route("/news/refresh", methods=["POST"])
def news_refresh():
    return jsonify(refresh_news())


@app.route("/telegram/status")
def telegram_status_route():
    result = telegram_status()
    result["configured"] = telegram_configured()
    return jsonify(result)


@app.route("/telegram/verify", methods=["POST"])
def telegram_verify_route():
    return jsonify(verify_telegram())


@app.route("/telegram/discover")
def telegram_discover_route():
    return jsonify(discover_channels())


@app.route("/telegram/test", methods=["POST"])
def telegram_test_route():
    if not telegram_configured():
        return jsonify({"ok": False, "error": "TELEGRAM_CHAT_ID is not configured"}), 400
    result = send_signal_alert(
        {
            "direction": "TEST",
            "strategy_type": "SYSTEM",
            "regime": "TEST",
            "session": "TEST",
            "final_score": "—",
            "entry_price": "—",
            "stop_loss": "—",
            "take_profit": "—",
            "zone_bottom": "—",
            "zone_top": "—",
        }
    )
    return jsonify(result), (200 if result.get("ok") else 502)


@app.route("/")
def dashboard():
    session_name, session_active = _get_session()
    with price_lock:
        prices_snap = dict(price_cache)
    with scan_lock:
        scan_snap = dict(last_scan_result)

    news    = get_news_cache()
    perf    = get_performance_stats()
    actives = get_active_signals()
    recent  = get_recent_signals(20)
    weights = weight_engine.get_all_weights()

    total = sum(v.get("trades",0) for v in perf["by_type"].values())
    wins  = sum(v.get("wins",0)   for v in perf["by_type"].values())
    wr    = round(wins / total * 100, 1) if total else 0

    # Current 4H regime
    try:
        df_1h = fetch_ohlcv("XAUUSD", "1h", lookback_days=30)
        df_4h = resample_to_4h(df_1h) if df_1h is not None and not df_1h.empty else None
        bias_res = detect_4h_bias_and_regime(df_4h) if df_4h is not None and len(df_4h) > 20 else {}
    except Exception:
        bias_res = {}

    return render_template(
        "dashboard.html",
        active_symbol   = active_symbol,
        allowed_symbols = ALLOWED_SYMBOLS,
        session_name    = session_name,
        session_active  = session_active,
        prices          = prices_snap,
        news            = news,
        scan            = scan_snap,
        scan_status     = scan_status,
        active_signals  = actives,
        recent_signals  = recent,
        weights         = weights,
        perf            = perf,
        total           = total,
        wins            = wins,
        losses          = total - wins,
        winrate         = wr,
        ai_enabled      = ai_enabled,
        bias_res        = bias_res,
        now_str         = datetime.now(NAIROBI_TZ).strftime("%Y-%m-%d %H:%M:%S"),
    )


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)
