"""
Settings + secrets endpoints for the dashboard.

Exposes:
    GET  /settings              - redacted view (which keys are set)
    POST /settings/secrets      - upsert secrets into the encrypted vault
    DELETE /settings/secrets/{key}
    POST /settings/test/{service}   - live connection test
    GET  /settings/risk         - paper/live, risk_pct, kill-switch
    POST /settings/risk         - mutate runtime risk settings (paper only)

The frontend NEVER sees raw secret values back from the server. After save,
we only echo `{key: bool}` showing which fields are now populated.
"""
from __future__ import annotations

import asyncio
from typing import Any

import aiohttp
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

import config
from utils.logger import get_logger
from utils.settings_vault import (
    SECRET_KEYS,
    SettingsVault,
    get_default_vault,
)

logger = get_logger("api.settings")

router = APIRouter(prefix="/settings", tags=["settings"])


# --------------------------------------------------------------------------- #
# Schemas
# --------------------------------------------------------------------------- #


class SecretsPatch(BaseModel):
    """All fields optional. Empty strings = leave unchanged (not clear)."""

    binance_api_key: str | None = None
    binance_api_secret: str | None = None
    cryptopanic_api_key: str | None = None
    news_api_key: str | None = None
    telegram_bot_token: str | None = None
    telegram_chat_id: str | None = None


class RiskPatch(BaseModel):
    paper_trading: bool | None = None
    base_risk_pct: float | None = Field(default=None, ge=0.001, le=0.1)
    max_concurrent_positions: int | None = Field(default=None, ge=1, le=10)
    kill_switch_dd_pct: float | None = Field(default=None, ge=0.05, le=0.5)
    max_daily_loss_pct: float | None = Field(default=None, ge=0.005, le=0.2)


class SettingsView(BaseModel):
    secrets_set: dict[str, bool]
    paper_trading: bool
    risk: dict[str, Any]
    live_ack: bool
    onboarded: bool


class OnboardingComplete(BaseModel):
    accepted_risk: bool


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #


def _vault() -> SettingsVault:
    return get_default_vault()


def _refresh_runtime_secrets() -> None:
    """After a vault write, hot-reload the relevant config attrs so the next
    request/scan loop iteration sees the new values without a process restart."""
    v = _vault()
    config.BINANCE_API_KEY = v.get("binance_api_key") or ""
    config.BINANCE_API_SECRET = v.get("binance_api_secret") or ""
    config.NEWS_API_KEY = v.get("news_api_key") or ""
    config.CRYPTOPANIC_API_KEY = v.get("cryptopanic_api_key") or ""
    config.TELEGRAM_BOT_TOKEN = v.get("telegram_bot_token") or ""
    config.TELEGRAM_CHAT_ID = v.get("telegram_chat_id") or ""


# --------------------------------------------------------------------------- #
# Read
# --------------------------------------------------------------------------- #


@router.get("", response_model=SettingsView)
async def get_settings() -> SettingsView:
    return SettingsView(
        secrets_set=_vault().status(SECRET_KEYS),
        paper_trading=bool(config.PAPER_TRADING),
        live_ack=(config.LIVE_RISK_ACK == "YES"),
        onboarded=bool(_vault().get("onboarding_completed_at")),
        risk={
            "base_risk_pct": config.BASE_RISK_PCT,
            "max_concurrent_positions": config.MAX_CONCURRENT_POSITIONS,
            "kill_switch_dd_pct": config.KILL_SWITCH_DD_PCT,
            "max_daily_loss_pct": config.MAX_DAILY_LOSS_PCT,
        },
    )


@router.post("/onboarding/complete")
async def complete_onboarding(payload: OnboardingComplete) -> dict:
    if not payload.accepted_risk:
        raise HTTPException(400, "accepted_risk must be true to complete onboarding.")
    from datetime import datetime
    _vault().set("onboarding_completed_at", datetime.utcnow().isoformat())
    logger.info("Onboarding wizard completed.")
    return {"ok": True}


# --------------------------------------------------------------------------- #
# Mutate — secrets
# --------------------------------------------------------------------------- #


@router.post("/secrets")
async def upsert_secrets(patch: SecretsPatch) -> dict:
    items: dict[str, str | None] = {
        k: getattr(patch, k) for k in SECRET_KEYS
    }
    changed = _vault().set_many(items)
    if changed:
        _refresh_runtime_secrets()
        logger.info(
            "Vault updated via /settings/secrets: %s", ", ".join(changed)
        )
    return {"ok": True, "changed": changed, "secrets_set": _vault().status(SECRET_KEYS)}


@router.delete("/secrets/{key}")
async def delete_secret(key: str) -> dict:
    if key not in SECRET_KEYS:
        raise HTTPException(400, f"Unknown secret key: {key}")
    existed = _vault().delete(key)
    if existed:
        _refresh_runtime_secrets()
    return {"ok": True, "removed": existed, "secrets_set": _vault().status(SECRET_KEYS)}


# --------------------------------------------------------------------------- #
# Mutate — risk
# --------------------------------------------------------------------------- #


@router.post("/risk")
async def patch_risk(patch: RiskPatch) -> dict:
    changed: dict[str, Any] = {}
    if patch.paper_trading is not None and patch.paper_trading != config.PAPER_TRADING:
        if not patch.paper_trading and config.LIVE_RISK_ACK != "YES":
            raise HTTPException(
                400,
                "Cannot enable LIVE trading without I_CONFIRM_I_UNDERSTAND_RISK=YES "
                "in the environment. Set the env var, restart the server, then retry.",
            )
        config.PAPER_TRADING = bool(patch.paper_trading)
        changed["paper_trading"] = config.PAPER_TRADING

    for field, attr in (
        ("base_risk_pct", "BASE_RISK_PCT"),
        ("max_concurrent_positions", "MAX_CONCURRENT_POSITIONS"),
        ("kill_switch_dd_pct", "KILL_SWITCH_DD_PCT"),
        ("max_daily_loss_pct", "MAX_DAILY_LOSS_PCT"),
    ):
        new = getattr(patch, field)
        if new is None:
            continue
        if getattr(config, attr) == new:
            continue
        setattr(config, attr, new)
        changed[field] = new

    if changed:
        logger.info("Risk settings updated: %s", changed)
    return {"ok": True, "changed": changed}


# --------------------------------------------------------------------------- #
# Connection tests
# --------------------------------------------------------------------------- #


async def _test_binance() -> dict:
    key = _vault().get("binance_api_key") or config.BINANCE_API_KEY
    secret = _vault().get("binance_api_secret") or config.BINANCE_API_SECRET
    if not key or not secret:
        return {"ok": False, "reason": "Binance API key/secret not set"}
    try:
        import ccxt  # noqa: WPS433
    except ImportError:
        return {"ok": False, "reason": "ccxt not installed"}

    def _check() -> dict:
        ex = ccxt.binance({"apiKey": key, "secret": secret, "enableRateLimit": True})
        try:
            balance = ex.fetch_balance()
            total = balance.get("total", {}) if isinstance(balance, dict) else {}
            return {"ok": True, "non_zero_assets": [k for k, v in total.items() if v]}
        except Exception as exc:
            return {"ok": False, "reason": f"{type(exc).__name__}: {exc}"}

    return await asyncio.to_thread(_check)


async def _test_cryptopanic() -> dict:
    key = _vault().get("cryptopanic_api_key") or config.CRYPTOPANIC_API_KEY
    if not key:
        return {
            "ok": True,
            "reason": "No CryptoPanic key set — that's fine, RSS feeds will be used.",
            "skipped": True,
        }
    url = f"https://cryptopanic.com/api/v1/posts/?auth_token={key}&public=true"
    try:
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=10)) as s:
            async with s.get(url) as r:
                if r.status == 200:
                    body = await r.json()
                    return {"ok": True, "results": len(body.get("results", []))}
                text = await r.text()
                return {"ok": False, "reason": f"HTTP {r.status}: {text[:200]}"}
    except Exception as exc:
        return {"ok": False, "reason": f"{type(exc).__name__}: {exc}"}


async def _test_newsapi() -> dict:
    key = _vault().get("news_api_key") or config.NEWS_API_KEY
    if not key:
        return {"ok": True, "reason": "No NewsAPI key set — optional.", "skipped": True}
    url = f"https://newsapi.org/v2/everything?q=bitcoin&pageSize=1&apiKey={key}"
    try:
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=10)) as s:
            async with s.get(url) as r:
                body = await r.json()
                if r.status == 200 and body.get("status") == "ok":
                    return {"ok": True, "total_results": body.get("totalResults", 0)}
                return {"ok": False, "reason": body.get("message") or f"HTTP {r.status}"}
    except Exception as exc:
        return {"ok": False, "reason": f"{type(exc).__name__}: {exc}"}


async def _test_telegram() -> dict:
    token = _vault().get("telegram_bot_token") or config.TELEGRAM_BOT_TOKEN
    chat = _vault().get("telegram_chat_id") or config.TELEGRAM_CHAT_ID
    if not token or not chat:
        return {"ok": False, "reason": "Telegram token/chat_id not set"}
    url = f"https://api.telegram.org/bot{token}/sendMessage"
    payload = {"chat_id": chat, "text": "AMPRADE test alert ✓"}
    try:
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=10)) as s:
            async with s.post(url, json=payload) as r:
                body = await r.json()
                if body.get("ok"):
                    return {"ok": True}
                return {"ok": False, "reason": body.get("description") or f"HTTP {r.status}"}
    except Exception as exc:
        return {"ok": False, "reason": f"{type(exc).__name__}: {exc}"}


_TESTERS = {
    "binance": _test_binance,
    "cryptopanic": _test_cryptopanic,
    "newsapi": _test_newsapi,
    "telegram": _test_telegram,
}


@router.post("/test/{service}")
async def test_service(service: str) -> dict:
    if service not in _TESTERS:
        raise HTTPException(400, f"Unknown service '{service}'. Valid: {list(_TESTERS)}")
    result = await _TESTERS[service]()
    return {"service": service, **result}
