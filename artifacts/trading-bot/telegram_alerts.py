"""
Telegram signal alerts.

The Replit Telegram connector keeps the bot credential out of application
code.  TELEGRAM_CHAT_ID is intentionally non-secret and should be the numeric
channel id (normally beginning with -100) or a public @channel username.
"""

from __future__ import annotations

import html
import os
import threading
from typing import Any

try:
    from replit_connectors import ReplitConnectors
except ImportError:  # The app remains usable until the connector package is installed.
    ReplitConnectors = None  # type: ignore[assignment,misc]


_send_lock = threading.Lock()
_sent_ids: set[int] = set()


def configured() -> bool:
    return bool(os.environ.get("TELEGRAM_CHAT_ID", "").strip())


def _connector_response(path: str, body: dict[str, Any] | None = None) -> dict[str, Any]:
    if ReplitConnectors is None:
        return {"ok": False, "description": "Telegram connector package is not installed"}

    connectors = ReplitConnectors()
    response = connectors.proxy(
        "telegram",
        path,
        method="POST" if body is not None else "GET",
        json=body,
    )
    if hasattr(response, "json"):
        return response.json()
    return response


def get_status() -> dict[str, Any]:
    """Return safe Telegram configuration/connection status without a token."""
    return {
        "configured": configured(),
        "chat_id": os.environ.get("TELEGRAM_CHAT_ID", "").strip() or None,
        "bot": None,
        "error": None,
    }


def verify() -> dict[str, Any]:
    """Verify the connected bot and configured channel."""
    me = _connector_response("/getMe")
    if not me.get("ok"):
        return {"ok": False, "stage": "bot", "error": me.get("description", "Telegram verification failed")}
    if not configured():
        return {"ok": True, "stage": "bot", "bot": me.get("result"), "channel_required": True}

    chat = _connector_response(
        "/getChat",
        {"chat_id": os.environ["TELEGRAM_CHAT_ID"].strip()},
    )
    if not chat.get("ok"):
        return {"ok": False, "stage": "channel", "bot": me.get("result"), "error": chat.get("description")}
    return {"ok": True, "stage": "complete", "bot": me.get("result"), "channel": chat.get("result")}


def discover_channels() -> dict[str, Any]:
    """Read pending channel posts so the UI can show the channel id."""
    updates = _connector_response("/getUpdates", {"limit": 100, "timeout": 0})
    if not updates.get("ok"):
        return {"ok": False, "error": updates.get("description", "Could not read Telegram updates")}

    channels: dict[str, dict[str, Any]] = {}
    for update in updates.get("result", []):
        post = update.get("channel_post") or update.get("edited_channel_post")
        chat = (post or {}).get("chat", {})
        if chat.get("type") == "channel" and chat.get("id") is not None:
            channels[str(chat["id"])] = {
                "id": chat["id"],
                "title": chat.get("title"),
                "username": chat.get("username"),
                "type": chat.get("type"),
            }
    return {"ok": True, "channels": list(channels.values())}


def send_signal_alert(signal: dict[str, Any], signal_id: int | None = None) -> dict[str, Any]:
    """Publish one alert per journal id. Failure never stops signal generation."""
    if not configured():
        return {"ok": False, "skipped": True, "reason": "TELEGRAM_CHAT_ID is not configured"}
    if signal_id is not None:
        with _send_lock:
            if signal_id in _sent_ids:
                return {"ok": True, "deduplicated": True}

    direction = html.escape(str(signal.get("direction", "")))
    strategy = html.escape(str(signal.get("strategy_type", "")))
    regime = html.escape(str(signal.get("regime", "")))
    session = html.escape(str(signal.get("session", "")))
    score = signal.get("final_score", signal.get("base_score", "—"))
    entry = signal.get("entry_price", signal.get("current_price", "—"))
    stop = signal.get("stop_loss", "—")
    target = signal.get("take_profit", "—")
    zone_bottom = signal.get("zone_bottom", "—")
    zone_top = signal.get("zone_top", "—")
    text = (
        "<b>XAUUSD signal</b>\n"
        f"<b>Direction:</b> {direction}\n"
        f"<b>Setup:</b> {strategy}\n"
        f"<b>Regime:</b> {regime} · {session}\n"
        f"<b>Score:</b> {score}\n"
        f"<b>Entry:</b> {entry}\n"
        f"<b>Stop:</b> {stop}\n"
        f"<b>Target:</b> {target}\n"
        f"<b>Zone:</b> {zone_bottom} – {zone_top}\n"
        "<i>Research alert only — not trade execution.</i>"
    )
    result = _connector_response(
        "/sendMessage",
        {
            "chat_id": os.environ["TELEGRAM_CHAT_ID"].strip(),
            "text": text,
            "parse_mode": "HTML",
            "disable_notification": False,
        },
    )
    if result.get("ok") and signal_id is not None:
        with _send_lock:
            _sent_ids.add(signal_id)
            if len(_sent_ids) > 1000:
                _sent_ids.clear()
                _sent_ids.add(signal_id)
    return result