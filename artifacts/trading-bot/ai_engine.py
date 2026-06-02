"""
AI Entry Refinement Engine
───────────────────────────
When AI is ENABLED  → calls GPT-4o-mini for institutional-grade entry advice.
When AI is DISABLED → uses a fast rule-based fallback (no API calls, no tokens).

Rule-based fallback scoring:
  - SMC score ≥ 80 + STRONG S/R breakout → HIGH confidence
  - SMC score ≥ 70 + MODERATE S/R       → MEDIUM confidence
  - SMC score < 65 or HIGH news risk     → WAIT
"""

import os
import json
import time
import threading
from typing import Optional

_cache: dict = {}
_cache_lock  = threading.Lock()
_CACHE_TTL   = 180  # 3 minutes


def _get_client():
    from openai import OpenAI
    api_key  = os.environ.get("OPENAI_API_KEY")
    base_url = os.environ.get("AI_INTEGRATIONS_OPENAI_BASE_URL")
    kwargs   = {"api_key": api_key}
    if base_url:
        kwargs["base_url"] = base_url
    return OpenAI(**kwargs)


# ── Rule-based fallback (no AI calls) ────────────────────────────────────────

def _rule_based_refine(
    symbol: str,
    signal: str,
    current_price: float,
    smc_result: dict,
    sr_result: dict,
    news_result: dict,
) -> dict:
    """
    Fast deterministic entry refinement — no API call.
    Returns the same schema as the GPT path.
    """
    score      = smc_result.get("score", 0)
    news_risk  = news_result.get("risk_level", "CLEAR")
    ns         = (sr_result.get("nearest_support")    or {})
    nr         = (sr_result.get("nearest_resistance") or {})
    bo_signal  = sr_result.get("breakout_signal")
    mc         = sr_result.get("market_context", {})
    ctx        = mc.get("context", "RANGE")

    # Bias check: signal must align with 4H trend
    bias_4h    = smc_result.get("bias_4h", "neutral")
    bias_align = (signal == "BUY" and bias_4h == "bullish") or \
                 (signal == "SELL" and bias_4h == "bearish")

    # SR strength of the relevant level
    key_level = nr if signal == "BUY" else ns
    sr_strength = (key_level or {}).get("strength", "WEAK")
    sr_score    = (key_level or {}).get("score", 0)

    warnings = []
    refined  = signal  # default: keep the signal

    # ── WAIT conditions ──────────────────────────────────────────────────────
    if news_risk == "HIGH":
        warnings.append("HIGH news risk event — elevated volatility")
        if score < 80:
            refined = "WAIT"

    if not bias_align and score < 80:
        warnings.append(f"Signal conflicts with 4H bias ({bias_4h})")
        refined = "WAIT"

    if score < 65:
        warnings.append(f"SMC score too low ({score}/100)")
        refined = "WAIT"

    if ctx == "RANGE" and sr_strength == "WEAK":
        warnings.append("Range market with weak S/R — skip")
        refined = "WAIT"

    # ── Confidence ───────────────────────────────────────────────────────────
    if refined == "WAIT":
        confidence = 25
    elif bo_signal and sr_strength == "STRONG":
        confidence = min(95, score + 5)
    elif sr_strength == "STRONG":
        confidence = min(88, score)
    elif sr_strength == "MODERATE":
        confidence = min(75, score - 5)
    else:
        confidence = min(65, score - 10)

    # ── Zones ────────────────────────────────────────────────────────────────
    atr_est = current_price * 0.003  # rough 0.3% ATR estimate
    if signal == "BUY":
        entry_low  = round(current_price - atr_est * 0.5, 4)
        entry_high = round(current_price + atr_est * 0.3, 4)
        sl         = round(current_price - atr_est * 1.5, 4)
        tp         = round(current_price + atr_est * 3.0, 4)
    else:
        entry_low  = round(current_price - atr_est * 0.3, 4)
        entry_high = round(current_price + atr_est * 0.5, 4)
        sl         = round(current_price + atr_est * 1.5, 4)
        tp         = round(current_price - atr_est * 3.0, 4)

    # ── Reasoning ────────────────────────────────────────────────────────────
    reason_parts = []
    reason_parts.append(f"SMC score {score}/100")
    if bo_signal:
        reason_parts.append(f"active {bo_signal} breakout")
    reason_parts.append(f"{sr_strength} S/R at key level")
    reason_parts.append(f"4H bias {bias_4h}, market context {ctx}")
    reasoning = f"Rule-based analysis: {', '.join(reason_parts)}."
    if warnings:
        reasoning += f" Flags: {'; '.join(warnings)}."

    return {
        "refined_signal": refined,
        "confidence":     int(confidence),
        "entry_zone":     [entry_low, entry_high],
        "stop_loss":      sl,
        "take_profit":    tp,
        "reasoning":      reasoning,
        "warnings":       warnings,
        "ai_available":   False,
        "mode":           "rule_based",
    }


# ── GPT path ─────────────────────────────────────────────────────────────────

def _build_prompt(ctx: dict) -> str:
    def fmt(v):
        if v is None:      return "N/A"
        if isinstance(v, float): return f"{v:.4f}"
        if isinstance(v, bool):  return "Yes" if v else "No"
        return str(v)

    sr   = ctx.get("sr", {})
    smc  = ctx.get("smc", {})
    news = ctx.get("news", {})
    mc   = sr.get("market_context", {})
    ns   = sr.get("nearest_support",    {}) or {}
    nr   = sr.get("nearest_resistance", {}) or {}
    bo   = ctx.get("breakout_signal")
    det  = smc.get("details", {})
    fvg  = det.get("fvg", {})
    liq  = det.get("liquidity", {})
    sd   = det.get("sd", {})
    ms4h = det.get("ms_4h", {}) or {}
    ms1h = det.get("ms_1h", {}) or {}

    lines = [
        f"SYMBOL: {ctx.get('symbol')}  |  SIGNAL: {ctx.get('signal')}",
        f"PRICE:  {fmt(ctx.get('current_price'))}  |  SESSION: {ctx.get('session')}",
        "── MARKET STRUCTURE ──",
        f"Context: {mc.get('context','N/A')} ({mc.get('confidence',0)}% conf) | ADR: {mc.get('adr_pct',0)}%",
        f"4H: {smc.get('bias_4h','N/A')} BOS={fmt(ms4h.get('bos'))} ChoCH={fmt(ms4h.get('choch'))}",
        f"1H: {smc.get('bias_1h','N/A')} BOS={fmt(ms1h.get('bos'))} ChoCH={fmt(ms1h.get('choch'))}",
        "── S/R ──",
        f"Support:    {fmt(ns.get('level'))} | {ns.get('strength','N/A')} ({ns.get('score',0)}/100) | {ns.get('touches',0)} touches",
        f"Resistance: {fmt(nr.get('level'))} | {nr.get('strength','N/A')} ({nr.get('score',0)}/100) | {nr.get('touches',0)} touches",
        f"Breakout:   {bo or 'NONE'}",
        "── SMC ──",
        f"LiqSweep: {fmt(liq.get('swept'))} {liq.get('sweep_type','N/A')} @ {fmt(liq.get('swept_level'))}",
        f"FVG: {fmt(fvg.get('fvg_present'))} {fvg.get('fvg_type','N/A')} inGap={fmt(fvg.get('price_in_fvg'))}",
        f"S&D: demand={fmt(sd.get('at_demand'))} supply={fmt(sd.get('at_supply'))}",
        f"Score: {smc.get('score',0)}/100",
        "── NEWS ──",
        f"Risk: {news.get('risk_level','CLEAR')} ({news.get('risk_score',0)})",
    ]
    for h in (news.get("items") or [])[:3]:
        lines.append(f"  [{h.get('risk_level','?')}] {h.get('title','')}")
    return "\n".join(lines)


def _gpt_refine(ctx: dict) -> dict:
    system = (
        "You are an institutional SMC day trader and prop-firm analyst. "
        "Analyse the context and return ONLY valid JSON (no markdown):\n"
        '{"refined_signal":"BUY"|"SELL"|"WAIT","confidence":<0-100>,'
        '"entry_zone":[<lo>,<hi>],"stop_loss":<price>,"take_profit":<price>,'
        '"reasoning":"<2 sentences>","warnings":["<flag>"]}\n'
        "Rules: HIGH news → prefer WAIT unless confirmed breakout. "
        "Breakout through STRONG S/R = main trigger. "
        "Signal must align with 4H bias. Liquidity sweep required."
    )
    client = _get_client()
    resp   = client.chat.completions.create(
        model="gpt-4o-mini",
        max_completion_tokens=350,
        messages=[
            {"role": "system", "content": system},
            {"role": "user",   "content": _build_prompt(ctx)},
        ],
        response_format={"type": "json_object"},
    )
    parsed = json.loads(resp.choices[0].message.content.strip())
    parsed["ai_available"] = True
    parsed["mode"]         = "gpt"
    return parsed


# ── Public API ────────────────────────────────────────────────────────────────

def refine_entry(
    symbol:        str,
    signal:        str,
    current_price: float,
    session:       str,
    smc_result:    dict,
    sr_result:     dict,
    news_result:   dict,
    ai_enabled:    bool = True,
) -> dict:
    """
    Refine a trade entry. When ai_enabled=False, uses the rule-based path.
    When ai_enabled=True, attempts GPT then falls back to rule-based on error.
    Results are cached for CACHE_TTL seconds regardless of path.
    """
    cache_key = f"{symbol}:{signal}:{round(current_price, 1)}:{'ai' if ai_enabled else 'rb'}"
    now_ts    = time.time()

    with _cache_lock:
        cached = _cache.get(cache_key)
        if cached and (now_ts - cached["ts"]) < _CACHE_TTL:
            return cached["result"]

    # Always have fallback ready
    fallback = _rule_based_refine(symbol, signal, current_price, smc_result, sr_result, news_result)

    if not ai_enabled:
        with _cache_lock:
            _cache[cache_key] = {"result": fallback, "ts": now_ts}
        return fallback

    if not os.environ.get("OPENAI_API_KEY"):
        fallback["warnings"].insert(0, "OPENAI_API_KEY not set — using rule-based mode")
        with _cache_lock:
            _cache[cache_key] = {"result": fallback, "ts": now_ts}
        return fallback

    ctx = {
        "symbol": symbol, "signal": signal, "current_price": current_price,
        "session": session, "smc": smc_result, "sr": sr_result, "news": news_result,
        "breakout_signal": sr_result.get("breakout_signal"),
    }

    try:
        result = _gpt_refine(ctx)
        with _cache_lock:
            _cache[cache_key] = {"result": result, "ts": now_ts}
        return result
    except Exception as e:
        err_msg = str(e)[:120]
        fallback["warnings"].insert(0, f"AI error — {err_msg}")
        fallback["ai_error"] = err_msg
        with _cache_lock:
            _cache[cache_key] = {"result": fallback, "ts": now_ts}
        return fallback
