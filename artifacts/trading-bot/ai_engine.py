"""
AI Entry Refinement Engine
───────────────────────────
Uses OpenAI GPT to act as an institutional SMC analyst.
Receives the full context (market structure, S/R levels, FVG, liquidity,
news risk, session, trend) and returns:
  - refined_signal : BUY | SELL | WAIT
  - confidence     : 0-100
  - entry_zone     : (low, high) price range
  - stop_loss      : suggested SL price
  - take_profit    : suggested TP price (2R default)
  - reasoning      : 2-3 sentence explanation
  - warnings       : list of risk flags

Caches results for 3 minutes to avoid hammering the API.
"""

import os
import json
import time
import threading
from typing import Optional

_cache: dict = {}
_cache_lock  = threading.Lock()
_CACHE_TTL   = 180   # seconds


def _get_client():
    from openai import OpenAI
    api_key  = os.environ.get("OPENAI_API_KEY")
    base_url = os.environ.get("AI_INTEGRATIONS_OPENAI_BASE_URL")
    kwargs   = {"api_key": api_key}
    if base_url:
        kwargs["base_url"] = base_url
    return OpenAI(**kwargs)


def _build_prompt(ctx: dict) -> str:
    """Build the analyst prompt from analysis context."""
    def fmt(v):
        if v is None: return "N/A"
        if isinstance(v, float): return f"{v:.4f}"
        if isinstance(v, bool): return "Yes" if v else "No"
        return str(v)

    sr    = ctx.get("sr", {})
    smc   = ctx.get("smc", {})
    news  = ctx.get("news", {})
    mc    = sr.get("market_context", {})
    ns    = sr.get("nearest_support", {}) or {}
    nr    = sr.get("nearest_resistance", {}) or {}
    bo    = ctx.get("breakout_signal")
    fvg   = smc.get("details", {}).get("fvg", {})
    liq   = smc.get("details", {}).get("liquidity", {})
    sd    = smc.get("details", {}).get("sd", {})
    ms4h  = smc.get("details", {}).get("ms_4h", {}) or {}
    ms1h  = smc.get("details", {}).get("ms_1h", {}) or {}

    lines = [
        f"SYMBOL: {ctx.get('symbol')}  |  SIGNAL REQUESTED: {ctx.get('signal')}",
        f"CURRENT PRICE: {fmt(ctx.get('current_price'))}",
        f"SESSION: {ctx.get('session')}",
        "",
        "── MARKET CONTEXT ──",
        f"Market State : {mc.get('context', 'N/A')} (confidence {mc.get('confidence', 0)}%)",
        f"4H Bias      : {smc.get('bias_4h', 'N/A')} | BOS: {fmt(ms4h.get('bos'))} | ChoCH: {fmt(ms4h.get('choch'))}",
        f"1H Bias      : {smc.get('bias_1h', 'N/A')} | BOS: {fmt(ms1h.get('bos'))} | ChoCH: {fmt(ms1h.get('choch'))}",
        f"ADR          : {mc.get('adr_pct', 0)}%",
        "",
        "── SUPPORT & RESISTANCE ──",
        f"Nearest Support    : {fmt(ns.get('level'))} | Strength: {ns.get('strength','N/A')} ({ns.get('score',0)}/100) | Touches: {ns.get('touches',0)}",
        f"Nearest Resistance : {fmt(nr.get('level'))} | Strength: {nr.get('strength','N/A')} ({nr.get('score',0)}/100) | Touches: {nr.get('touches',0)}",
        f"Breakout Signal    : {bo or 'NONE'}",
        f"Range Top/Bottom   : {fmt(mc.get('range_top'))} / {fmt(mc.get('range_bottom'))}",
        "",
        "── SMC CONFLUENCES ──",
        f"Liquidity Sweep : {fmt(liq.get('swept'))} ({liq.get('sweep_type','N/A')} @ {fmt(liq.get('swept_level'))})",
        f"FVG             : {fmt(fvg.get('fvg_present'))} | Type: {fvg.get('fvg_type','N/A')} | Price in FVG: {fmt(fvg.get('price_in_fvg'))}",
        f"S&D Zone        : Demand: {fmt(sd.get('at_demand'))} | Supply: {fmt(sd.get('at_supply'))}",
        f"SMC Score       : {smc.get('score', 0)}/100 | Passed: {fmt(smc.get('passed'))}",
        "",
        "── NEWS RISK ──",
        f"Overall Risk   : {news.get('risk_level','CLEAR')} (score {news.get('risk_score',0)})",
        f"AI Risk Brief  : {news.get('ai_analysis','N/A')}",
    ]

    top_news = news.get("items", [])[:3]
    if top_news:
        lines.append("Top Headlines  :")
        for h in top_news:
            lines.append(f"  [{h.get('risk_level','?')}] {h.get('title','')}")

    return "\n".join(lines)


def refine_entry(
    symbol:        str,
    signal:        str,
    current_price: float,
    session:       str,
    smc_result:    dict,
    sr_result:     dict,
    news_result:   dict,
) -> dict:
    """
    Call GPT to refine the trade entry. Returns structured JSON advice.
    Falls back gracefully if OpenAI is unavailable.
    """
    cache_key = f"{symbol}:{signal}:{round(current_price, 1)}"
    now_ts    = time.time()

    with _cache_lock:
        cached = _cache.get(cache_key)
        if cached and (now_ts - cached["ts"]) < _CACHE_TTL:
            return cached["result"]

    ctx = {
        "symbol":        symbol,
        "signal":        signal,
        "current_price": current_price,
        "session":       session,
        "smc":           smc_result,
        "sr":            sr_result,
        "news":          news_result,
        "breakout_signal": sr_result.get("breakout_signal"),
    }

    prompt = _build_prompt(ctx)

    system_prompt = """You are an elite institutional SMC (Smart Money Concepts) day trader and prop-firm analyst.
You analyse multi-timeframe market structure, liquidity, FVG, S/R levels, and news risk to refine trade entries.

Your job: Given the full market context, determine the optimal trade decision.

CRITICAL RULES:
1. HIGH news risk = WAIT unless breakout is already CONFIRMED and running.
2. Breakout through a STRONG S/R level is the MAIN entry trigger — score it heavily.
3. In a RANGE, only trade from extreme edges (near strong support for BUY, strong resistance for SELL).
4. In a TREND, prefer pullbacks to structure (HTF BOS levels).
5. Liquidity must be swept before entry — no sweep = higher risk.
6. FVG inside the entry zone = best entry point.

Respond ONLY with valid JSON (no markdown, no explanation outside JSON):
{
  "refined_signal": "BUY" | "SELL" | "WAIT",
  "confidence": <integer 0-100>,
  "entry_zone": [<low_price>, <high_price>],
  "stop_loss": <price>,
  "take_profit": <price>,
  "reasoning": "<2-3 sentence professional rationale>",
  "warnings": ["<risk flag 1>", "<risk flag 2>"]
}"""

    fallback = {
        "refined_signal": signal,
        "confidence":     int(smc_result.get("score", 50)),
        "entry_zone":     [round(current_price * 0.999, 4), round(current_price * 1.001, 4)],
        "stop_loss":      None,
        "take_profit":    None,
        "reasoning":      "AI analysis unavailable — using raw SMC score.",
        "warnings":       [],
        "ai_available":   False,
    }

    if not os.environ.get("OPENAI_API_KEY"):
        return fallback

    try:
        client  = _get_client()
        resp    = client.chat.completions.create(
            model="gpt-4o-mini",
            max_completion_tokens=400,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user",   "content": prompt},
            ],
            response_format={"type": "json_object"},
        )
        raw     = resp.choices[0].message.content.strip()
        parsed  = json.loads(raw)
        parsed["ai_available"] = True

        with _cache_lock:
            _cache[cache_key] = {"result": parsed, "ts": now_ts}

        return parsed

    except Exception as e:
        fallback["warnings"].append(f"AI error: {str(e)[:80]}")
        return fallback
