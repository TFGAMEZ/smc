"""
News & Risk Engine
───────────────────
Fetches recent financial news for XAUUSD / NAS100 / US500 from Yahoo Finance
RSS feeds and scores each headline for risk impact using keyword heuristics +
OpenAI for deeper sentiment analysis.

Risk levels:
  HIGH   — major CB decisions, NFP, CPI, geopolitical shocks, war headlines
  MEDIUM — earnings, Fed speeches, PMI, oil, USD moves
  LOW    — routine commentary, minor data
  CLEAR  — no significant news risk
"""

import os
import time
import threading
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from typing import Optional

import requests
import pytz

# ── lazy import openai so the module loads even if the key is missing ────────
def _get_openai_client():
    from openai import OpenAI
    api_key  = os.environ.get("OPENAI_API_KEY")
    base_url = os.environ.get("AI_INTEGRATIONS_OPENAI_BASE_URL")
    kwargs   = {"api_key": api_key}
    if base_url:
        kwargs["base_url"] = base_url
    return OpenAI(**kwargs)

NAIROBI_TZ = pytz.timezone("Africa/Nairobi")

# Yahoo Finance RSS feeds — cover gold, indices, macro
RSS_FEEDS = [
    "https://feeds.finance.yahoo.com/rss/2.0/headline?s=GC=F&region=US&lang=en-US",
    "https://feeds.finance.yahoo.com/rss/2.0/headline?s=NQ=F&region=US&lang=en-US",
    "https://feeds.finance.yahoo.com/rss/2.0/headline?s=ES=F&region=US&lang=en-US",
    "https://feeds.finance.yahoo.com/rss/2.0/headline?s=%5EGSPC&region=US&lang=en-US",
    "https://feeds.finance.yahoo.com/rss/2.0/headline?s=%5EIXIC&region=US&lang=en-US",
]

HIGH_RISK_KEYWORDS = [
    "fed", "federal reserve", "fomc", "interest rate", "rate hike", "rate cut",
    "nfp", "non-farm payroll", "payrolls", "cpi", "inflation", "gdp",
    "recession", "war", "geopolit", "attack", "conflict", "sanctions",
    "bank failure", "banking crisis", "debt ceiling", "default",
    "emergency", "crash", "collapse", "plunge",
]

MEDIUM_RISK_KEYWORDS = [
    "pmi", "jobs", "unemployment", "earnings", "fomc minutes", "powell",
    "yellen", "ecb", "boe", "bank of england", "dollar", "usd",
    "oil", "crude", "opec", "china", "tariff", "trade war",
    "treasury", "yield", "bond", "deficit", "stimulus",
]

# ── In-memory news cache ─────────────────────────────────────────────────────
_news_cache: dict = {
    "items":      [],
    "risk_level": "CLEAR",
    "risk_score": 0,
    "summary":    "",
    "updated_at": None,
    "ai_analysis": "",
}
_news_lock   = threading.Lock()
_NEWS_TTL    = 300   # seconds


def _parse_rss(url: str, timeout: int = 8) -> list[dict]:
    """Fetch and parse a Yahoo Finance RSS feed."""
    try:
        r = requests.get(url, timeout=timeout, headers={"User-Agent": "Mozilla/5.0"})
        r.raise_for_status()
        root  = ET.fromstring(r.content)
        items = []
        for item in root.findall(".//item")[:5]:
            title = (item.findtext("title") or "").strip()
            link  = (item.findtext("link")  or "").strip()
            pub   = (item.findtext("pubDate") or "").strip()
            desc  = (item.findtext("description") or "").strip()
            if title:
                items.append({"title": title, "link": link, "pubDate": pub, "desc": desc})
        return items
    except Exception:
        return []


def _keyword_risk(title: str) -> tuple[str, int]:
    """Return (risk_level, score) from keyword scan."""
    tl = title.lower()
    for kw in HIGH_RISK_KEYWORDS:
        if kw in tl:
            return "HIGH", 90
    for kw in MEDIUM_RISK_KEYWORDS:
        if kw in tl:
            return "MEDIUM", 55
    return "LOW", 20


def _ai_risk_analysis(headlines: list[str]) -> str:
    """Use GPT to provide a concise risk summary for traders."""
    if not headlines or not os.environ.get("OPENAI_API_KEY"):
        return ""
    try:
        client  = _get_openai_client()
        joined  = "\n".join(f"- {h}" for h in headlines[:10])
        resp = client.chat.completions.create(
            model="gpt-4o-mini",
            max_completion_tokens=220,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are a professional forex & indices risk analyst. "
                        "Given a list of financial news headlines, write a concise 3-sentence "
                        "risk briefing for a prop-firm day trader. "
                        "State: (1) overall risk level (HIGH/MEDIUM/LOW/CLEAR), "
                        "(2) which symbols are most affected (XAUUSD/NAS100/US500), "
                        "(3) whether to trade or wait. Be direct and actionable. No fluff."
                    ),
                },
                {"role": "user", "content": f"Today's headlines:\n{joined}"},
            ],
        )
        return resp.choices[0].message.content.strip()
    except Exception as e:
        return f"AI analysis unavailable: {e}"


def refresh_news() -> dict:
    """Fetch news, score risk, run AI analysis. Updates in-memory cache."""
    all_items: list[dict] = []
    for feed in RSS_FEEDS:
        all_items.extend(_parse_rss(feed))

    # Deduplicate by title
    seen   = set()
    unique = []
    for item in all_items:
        if item["title"] not in seen:
            seen.add(item["title"])
            level, score = _keyword_risk(item["title"])
            item["risk_level"] = level
            item["risk_score"] = score
            unique.append(item)

    unique.sort(key=lambda x: x["risk_score"], reverse=True)
    top = unique[:15]

    # Overall risk = highest individual score
    overall_score = max((i["risk_score"] for i in top), default=0)
    if overall_score >= 80:
        overall_level = "HIGH"
    elif overall_score >= 50:
        overall_level = "MEDIUM"
    elif overall_score >= 20:
        overall_level = "LOW"
    else:
        overall_level = "CLEAR"

    headlines    = [i["title"] for i in top[:10]]
    ai_analysis  = _ai_risk_analysis(headlines)
    now_str      = datetime.now(NAIROBI_TZ).strftime("%Y-%m-%d %H:%M:%S")

    result = {
        "items":       top,
        "risk_level":  overall_level,
        "risk_score":  overall_score,
        "ai_analysis": ai_analysis,
        "updated_at":  now_str,
    }

    with _news_lock:
        _news_cache.update(result)

    return result


def get_news_cache() -> dict:
    with _news_lock:
        return dict(_news_cache)


def get_risk_level() -> str:
    with _news_lock:
        return _news_cache.get("risk_level", "CLEAR")


# ── Background refresh thread ────────────────────────────────────────────────
def _news_background():
    while True:
        try:
            refresh_news()
        except Exception:
            pass
        time.sleep(_NEWS_TTL)

_news_thread = threading.Thread(target=_news_background, daemon=True)
_news_thread.start()
