# Telegram alerts, does nothing if the token isn't set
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
    if not alerts_enabled():
        return False
    url = f"https://api.telegram.org/bot{config.TELEGRAM_BOT_TOKEN}/sendMessage"
    payload = {
        "chat_id":    config.TELEGRAM_CHAT_ID,
        "text":       text[:4000],  # telegram limit is 4096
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
    if not alerts_enabled():
        return
    try:
        loop = asyncio.get_event_loop()
        if loop.is_running():
            asyncio.create_task(send_alert(text))
    except RuntimeError:
        # no event loop, skip
        pass
