"""
Lightweight optional alerter (Telegram). All public functions are no-ops
when the relevant env vars are missing — so the rest of the codebase can
call them unconditionally without leaking config-aware branches.

Configuration (env vars):
    TELEGRAM_BOT_TOKEN — token from @BotFather
    TELEGRAM_CHAT_ID   — chat to receive messages

Usage:
    from utils.alerts import send_alert
    await send_alert("BUY SOL/USDT @ 152.30")

The implementation uses aiohttp (already a dep) so we never block the
event loop. Failures are swallowed and logged: an alerter outage must
never crash the trading agent.
"""
from __future__ import annotations

import asyncio
from typing import Optional

import aiohttp

import config
from utils.logger import get_logger

logger = get_logger("alerts")


def alerts_enabled() -> bool:
    return bool(config.TELEGRAM_BOT_TOKEN and config.TELEGRAM_CHAT_ID)


async def send_alert(text: str, *, parse_mode: str = "Markdown") -> bool:
    """Fire-and-forget Telegram message. Returns True on HTTP 200."""
    if not alerts_enabled():
        return False
    url = f"https://api.telegram.org/bot{config.TELEGRAM_BOT_TOKEN}/sendMessage"
    payload = {
        "chat_id":    config.TELEGRAM_CHAT_ID,
        "text":       text[:4000],   # Telegram hard limit 4096
        "parse_mode": parse_mode,
        "disable_web_page_preview": True,
    }
    try:
        async with aiohttp.ClientSession() as session:
            async with session.post(
                url, json=payload, timeout=aiohttp.ClientTimeout(total=8)
            ) as resp:
                if resp.status != 200:
                    body = await resp.text()
                    logger.warning(f"Telegram non-200: {resp.status} {body[:200]}")
                    return False
        return True
    except Exception as exc:
        logger.warning(f"Telegram send failed: {exc}")
        return False


def fire_and_forget(text: str) -> None:
    """Schedule an alert from a non-async caller without awaiting it."""
    if not alerts_enabled():
        return
    try:
        loop = asyncio.get_event_loop()
        if loop.is_running():
            asyncio.create_task(send_alert(text))
    except RuntimeError:
        # No running loop — silently drop. We never crash the caller.
        pass
