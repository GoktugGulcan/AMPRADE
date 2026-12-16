"""
AMPRADE Control API
===================

FastAPI surface for the AMPRADE trading bot. Lets the React dashboard:
  - read live state, equity, positions, trades
  - mutate runtime config (strategy params, ML/LSTM toggles, active assets)
  - start / stop the agent
  - subscribe to a real-time WebSocket feed

Run:
    uvicorn api.server:app --host 0.0.0.0 --port 8000 --reload
"""
from __future__ import annotations

import asyncio
import json
from datetime import datetime
from typing import Any

import csv
import io

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse

import config
from api.agent_runtime import AgentRuntime
from api.settings_routes import router as settings_router
from api.schemas import (
    AssetActivationRequest, CandleResponse, ConfigPatch, ConfigSnapshot,
    MetricsSnapshot, StateSnapshot,
)
from data.price_loader import PriceLoader
from engines.state_controller import state_controller
from utils.logger import get_logger

logger = get_logger("api.server")

app = FastAPI(
    title="AMPRADE Control API",
    version="0.1.0",
    description="Control & telemetry plane for the AMPRADE crypto bot.",
)

# Wide-open CORS so the local React dev server can hit us.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(settings_router)

# ---------------------------------------------------------------------------
# Lifecycle
# ---------------------------------------------------------------------------

_runtime = AgentRuntime.instance()
_price_loader = PriceLoader()


@app.on_event("startup")
async def _on_startup() -> None:
    try:
        cfg_status = config.validate_config()
        logger.info(
            f"API starting in {cfg_status['mode'].upper()} mode | "
            f"validated_assets={cfg_status['validated_assets']}"
        )
        for w in cfg_status["warnings"]:
            logger.warning(f"[CONFIG] {w}")
    except RuntimeError as exc:
        logger.critical(f"Config validation failed: {exc}")
        raise
    logger.info("API ready. Agent NOT auto-started — POST /agent/start to launch.")


@app.on_event("shutdown")
async def _on_shutdown() -> None:
    if _runtime.is_running:
        await _runtime.stop()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _config_snapshot() -> ConfigSnapshot:
    return ConfigSnapshot(
        primary_asset=config.PRIMARY_ASSET,
        macro_anchor=config.MACRO_ANCHOR,
        supported_assets=config.SUPPORTED_ASSETS,
        active_assets=list(config.ACTIVE_ASSETS),
        timeframes={
            "entry":  config.TF_ENTRY,
            "signal": config.TF_SIGNAL,
            "regime": config.TF_REGIME,
            "macro":  config.TF_MACRO,
        },
        starting_balance=config.STARTING_BALANCE,
        base_risk_pct=config.BASE_RISK_PCT,
        max_concurrent_positions=config.MAX_CONCURRENT_POSITIONS,
        max_leverage=config.MAX_LEVERAGE,
        kill_switch_dd_pct=config.KILL_SWITCH_DD_PCT,
        max_daily_loss_pct=config.MAX_DAILY_LOSS_PCT,
        sl_atr_multiplier=config.SL_ATR_MULTIPLIER,
        tp_atr_multiplier=config.TP_ATR_MULTIPLIER,
        max_holding_candles=config.MAX_HOLDING_CANDLES,
        z_threshold=config.Z_THRESHOLD,
        rsi_threshold=config.RSI_THRESHOLD,
        sma200z_threshold=config.SMA200Z_THRESHOLD,
        adx_max=config.ADX_MAX,
        exhaustion_lookback=config.EXHAUSTION_LOOKBACK,
        ml_gate_enabled=config.ML_GATE_ENABLED,
        lstm_enabled=config.LSTM_ENABLED,
        paper_trading=config.PAPER_TRADING,
        per_asset_params=config.PER_ASSET_PARAMS,
    )


def _derive_system_state(flags: dict, agent_running: bool) -> str:
    """
    Compute a single coarse system state for the UI banner. Order matters:
    NOT_RUNNING > NO_DATA > WARMING_UP > SIGNAL_TRIGGERED > WAITING_FOR_SIGNAL.
    """
    if not agent_running:
        return "NOT_RUNNING"
    warmup = flags.get("warmup_progress") or {}
    if warmup:
        states = {v.get("state") for v in warmup.values() if isinstance(v, dict)}
        if states == {"NO_DATA"}:
            return "NO_DATA"
        if "WARMING_UP" in states:
            return "WARMING_UP"
    # Any per-asset diagnostic with a non-flat action means a fresh signal
    for k, v in flags.items():
        if k.startswith("diagnostic_") and isinstance(v, dict):
            if v.get("action") not in (None, "flat"):
                return "SIGNAL_TRIGGERED"
    return "WAITING_FOR_SIGNAL"


async def _state_snapshot() -> StateSnapshot:
    flags = await state_controller.get_state()
    agent = _runtime.get_agent()

    open_positions: dict[str, dict] = {}
    if agent and agent.execution_engine:
        open_positions = agent.execution_engine.get_open_positions()

    risk = agent.risk_engine if agent else None
    equity = float(risk.current_equity) if risk else config.STARTING_BALANCE
    max_eq = float(risk.max_equity)     if risk else config.STARTING_BALANCE
    cs_sl  = int(risk.consecutive_sls)  if risk else 0
    rec    = str(risk.recovery_mode)    if risk else "NORMAL"
    dd_pct = ((max_eq - equity) / max_eq * 100.0) if max_eq > 0 else 0.0

    # Article count drives the news-data progress bar
    news_count = 0
    if agent and getattr(agent, "_news_store", None):
        try:
            news_count = int(agent._news_store.article_count())
        except Exception:
            news_count = 0

    # Convert position dict to list for consistent rendering on the FE
    positions_list = [
        {"asset": asset, **(pos if isinstance(pos, dict) else {})}
        for asset, pos in open_positions.items()
    ]

    return StateSnapshot(
        state_version=state_controller.state_version,
        last_updated=state_controller.last_updated,
        flags=flags,
        equity=equity,
        max_equity=max_eq,
        drawdown_pct=dd_pct,
        consecutive_sls=cs_sl,
        recovery_mode=rec,
        open_positions=open_positions,
        open_positions_list=positions_list,
        active_assets=flags.get("active_assets") or list(config.ACTIVE_ASSETS),
        agent_running=_runtime.is_running,
        system_state=_derive_system_state(flags, _runtime.is_running),
        news_article_count=news_count,
        lstm_min_articles=int(config.LSTM_MIN_ARTICLES),
    )


def _apply_config_patch(patch: ConfigPatch) -> dict[str, Any]:
    """
    Hot-patch the running config module attrs and re-build the strategy.
    Returns a dict of {field: new_value} for each field actually changed.
    """
    changed: dict[str, Any] = {}
    field_to_attr = {
        "sl_atr_multiplier":   "SL_ATR_MULTIPLIER",
        "tp_atr_multiplier":   "TP_ATR_MULTIPLIER",
        "max_holding_candles": "MAX_HOLDING_CANDLES",
        "z_threshold":         "Z_THRESHOLD",
        "rsi_threshold":       "RSI_THRESHOLD",
        "sma200z_threshold":   "SMA200Z_THRESHOLD",
        "adx_max":             "ADX_MAX",
        "exhaustion_lookback": "EXHAUSTION_LOOKBACK",
        "base_risk_pct":       "BASE_RISK_PCT",
        "ml_gate_enabled":     "ML_GATE_ENABLED",
        "lstm_enabled":        "LSTM_ENABLED",
    }
    for field, attr in field_to_attr.items():
        new_val = getattr(patch, field)
        if new_val is None:
            continue
        old = getattr(config, attr)
        if old == new_val:
            continue
        setattr(config, attr, new_val)
        changed[attr] = new_val
        logger.info(f"[CONFIG PATCH] {attr}: {old} -> {new_val}")

    # Drop per-asset strategy cache so the next bar picks up new params
    agent = _runtime.get_agent()
    if agent is not None and changed:
        agent.invalidate_strategy_cache()
        logger.info("[CONFIG PATCH] Per-asset strategy cache invalidated.")

    return changed


# ---------------------------------------------------------------------------
# Routes — Read
# ---------------------------------------------------------------------------

@app.get("/", tags=["meta"])
async def root() -> dict:
    return {
        "name": "AMPRADE Control API",
        "version": app.version,
        "agent_running": _runtime.is_running,
        "docs": "/docs",
    }


@app.get("/health", tags=["meta"])
async def health() -> dict:
    """Liveness + readiness. Reports agent status and per-asset coverage so
    a uptime monitor can detect a stuck market feed."""
    agent = _runtime.get_agent()
    market_assets_covered: list[str] = []
    if agent is not None:
        seen: set[str] = set()
        for key in agent.market_engine.ohlcv_buffers:
            asset = key.rsplit("_", 1)[0]
            buf = agent.market_engine.ohlcv_buffers[key]
            if len(buf) >= config.MIN_CANDLES_REQUIRED:
                seen.add(asset)
        market_assets_covered = sorted(seen)

    return {
        "ok": True,
        "ts": datetime.utcnow().isoformat(),
        "agent_running": _runtime.is_running,
        "mode": "paper" if config.PAPER_TRADING else "live",
        "market_assets_covered": market_assets_covered,
    }


@app.get("/state", response_model=StateSnapshot, tags=["state"])
async def get_state() -> StateSnapshot:
    return await _state_snapshot()


@app.get("/config", response_model=ConfigSnapshot, tags=["config"])
async def get_config() -> ConfigSnapshot:
    return _config_snapshot()


@app.patch("/config", tags=["config"])
async def patch_config(patch: ConfigPatch) -> dict:
    changed = _apply_config_patch(patch)
    return {"ok": True, "changed": changed, "config": _config_snapshot().model_dump()}


@app.get("/metrics", response_model=MetricsSnapshot, tags=["state"])
async def get_metrics() -> MetricsSnapshot:
    agent = _runtime.get_agent()
    risk = agent.risk_engine if agent else None
    ml   = agent.ml_engine if agent else None

    starting = float(config.STARTING_BALANCE)
    equity   = float(risk.current_equity) if risk else starting
    max_eq   = float(risk.max_equity) if risk else starting
    dd_pct   = ((max_eq - equity) / max_eq * 100.0) if max_eq > 0 else 0.0
    cs_sl    = int(risk.consecutive_sls) if risk else 0
    total_ret_pct = ((equity / starting) - 1.0) * 100.0

    recent: list[dict] = []
    win_rate = 0.0
    pf = 0.0
    if ml and ml.recent_trades:
        recent = list(ml.recent_trades[-50:])
        wins = [t for t in ml.recent_trades if t["pnl"] > 0]
        losses = [t for t in ml.recent_trades if t["pnl"] <= 0]
        win_rate = (len(wins) / len(ml.recent_trades) * 100.0) if ml.recent_trades else 0.0
        gp = sum(t["pnl"] for t in wins)
        gl = abs(sum(t["pnl"] for t in losses))
        pf = (gp / gl) if gl > 0 else (2.0 if gp > 0 else 0.0)

    return MetricsSnapshot(
        starting_balance=starting,
        current_equity=equity,
        max_equity=max_eq,
        total_return_pct=total_ret_pct,
        drawdown_pct=dd_pct,
        consecutive_sls=cs_sl,
        recent_trades=recent,
        win_rate=win_rate,
        profit_factor=pf,
    )


@app.get("/trades.csv", tags=["state"])
async def export_trades_csv() -> StreamingResponse:
    """Stream the recent_trades buffer as a CSV download."""
    agent = _runtime.get_agent()
    rows: list[dict] = []
    if agent and agent.ml_engine and agent.ml_engine.recent_trades:
        rows = list(agent.ml_engine.recent_trades)

    buf = io.StringIO()
    fieldnames = [
        "timestamp", "asset", "action", "entry_price", "exit_price",
        "size", "pnl", "reason", "ml_prob",
    ]
    writer = csv.DictWriter(buf, fieldnames=fieldnames, extrasaction="ignore")
    writer.writeheader()
    for r in rows:
        writer.writerow({k: r.get(k, "") for k in fieldnames})
    buf.seek(0)
    return StreamingResponse(
        iter([buf.getvalue()]),
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=amprade_trades.csv"},
    )


@app.get("/equity-curve", tags=["state"])
async def equity_curve() -> dict:
    """
    Reconstruct an equity curve from recent_trades. Returns x/y points the
    React chart can plot directly. If no trades are closed yet, returns the
    starting balance as a single point.
    """
    starting = float(config.STARTING_BALANCE)
    agent = _runtime.get_agent()
    points: list[dict] = [{"ts": None, "equity": starting, "pnl": 0.0}]

    if agent and agent.ml_engine and agent.ml_engine.recent_trades:
        eq = starting
        for t in agent.ml_engine.recent_trades:
            eq += float(t.get("pnl", 0.0))
            points.append({
                "ts":     t.get("timestamp") or t.get("opened_at"),
                "equity": round(eq, 2),
                "pnl":    float(t.get("pnl", 0.0)),
            })
    return {"starting_balance": starting, "points": points}


@app.get("/assets/supported", tags=["assets"])
async def list_supported_assets() -> dict:
    return {
        "supported": config.SUPPORTED_ASSETS,
        "validated": list(config.PER_ASSET_PARAMS.keys()),
        "active": list(await state_controller.get_flag("active_assets")
                       or config.ACTIVE_ASSETS),
    }


@app.get("/candles/{asset:path}", response_model=CandleResponse, tags=["market"])
async def get_candles(asset: str, tf: str = config.TF_SIGNAL, limit: int = 200) -> CandleResponse:
    """
    Returns the live in-memory candle buffer for an asset/timeframe.
    Falls back to PriceLoader cache if the agent is not running.
    """
    agent = _runtime.get_agent()
    candles: list[dict] = []

    if agent is not None:
        df = agent.market_engine.get_ohlcv_dataframe(asset, tf)
        if not df.empty:
            df = df.tail(limit).reset_index()
            candles = [
                {
                    "timestamp": ts.isoformat() if hasattr(ts, "isoformat") else str(ts),
                    "open":   float(o), "high": float(h),
                    "low":    float(l), "close": float(c),
                    "volume": float(v),
                }
                for ts, o, h, l, c, v in zip(
                    df["timestamp"], df["open"], df["high"],
                    df["low"], df["close"], df["volume"]
                )
            ]

    if not candles:
        # Fallback to disk-cached historical
        try:
            df = _price_loader.fetch_historical_data(symbol=asset, timeframe=tf, limit=limit)
            df = df.tail(limit).reset_index()
            candles = [
                {
                    "timestamp": row.timestamp.isoformat() if hasattr(row.timestamp, "isoformat")
                                 else str(row.timestamp),
                    "open":   float(row.open),
                    "high":   float(row.high),
                    "low":    float(row.low),
                    "close":  float(row.close),
                    "volume": float(row.volume),
                }
                for row in df.itertuples()
            ]
        except Exception as exc:
            logger.error(f"Failed to load candles for {asset}: {exc}")

    return CandleResponse(asset=asset, timeframe=tf, candles=candles)


# ---------------------------------------------------------------------------
# Routes — Mutate
# ---------------------------------------------------------------------------

@app.post("/agent/start", tags=["agent"])
async def start_agent() -> dict:
    try:
        return await _runtime.start()
    except RuntimeError as exc:
        raise HTTPException(500, f"Agent start failed: {exc}")


@app.post("/agent/stop", tags=["agent"])
async def stop_agent() -> dict:
    try:
        return await _runtime.stop()
    except RuntimeError as exc:
        raise HTTPException(500, f"Agent stop failed: {exc}")


@app.post("/assets/active", tags=["assets"])
async def set_active_assets(req: AssetActivationRequest) -> dict:
    """
    Replace the active asset list. Each asset must:
      1. Be in SUPPORTED_ASSETS
      2. Have a validated entry in PER_ASSET_PARAMS (else trading is unsafe)
    """
    invalid: list[str] = []
    unvalidated: list[str] = []
    for a in req.assets:
        if a not in config.SUPPORTED_ASSETS:
            invalid.append(a)
        elif a not in config.PER_ASSET_PARAMS:
            unvalidated.append(a)

    if invalid:
        raise HTTPException(400, f"Unsupported assets: {invalid}")
    if unvalidated:
        raise HTTPException(
            400,
            f"Assets without validated params: {unvalidated}. "
            f"Run sweep_walkforward.py per asset and update config.PER_ASSET_PARAMS.",
        )

    config.ACTIVE_ASSETS = list(req.assets)
    await state_controller.update_state("active_assets", list(req.assets), source="api")

    # Trigger market engine warmup for any new asset
    agent = _runtime.get_agent()
    if agent is not None:
        for a in req.assets:
            asyncio.create_task(agent.market_engine.ensure_asset_tracked(a))

    return {"ok": True, "active": list(req.assets)}


# ---------------------------------------------------------------------------
# WebSocket — live telemetry
# ---------------------------------------------------------------------------

class _ConnectionManager:
    def __init__(self) -> None:
        self.connections: set[WebSocket] = set()

    async def connect(self, ws: WebSocket) -> None:
        await ws.accept()
        self.connections.add(ws)

    def disconnect(self, ws: WebSocket) -> None:
        self.connections.discard(ws)

    async def broadcast(self, payload: dict) -> None:
        dead: list[WebSocket] = []
        msg = json.dumps(payload, default=str)
        for ws in self.connections:
            try:
                await ws.send_text(msg)
            except Exception:
                dead.append(ws)
        for ws in dead:
            self.disconnect(ws)


_ws_mgr = _ConnectionManager()


async def _broadcast_loop() -> None:
    """Periodically pushes a state snapshot to every WebSocket subscriber."""
    while True:
        try:
            await asyncio.sleep(2.0)
            if not _ws_mgr.connections:
                continue
            snapshot = await _state_snapshot()
            await _ws_mgr.broadcast({"type": "state", "data": snapshot.model_dump()})
        except asyncio.CancelledError:
            return
        except Exception as exc:
            logger.error(f"Broadcast loop error: {exc}")


@app.on_event("startup")
async def _start_broadcast_loop() -> None:
    asyncio.create_task(_broadcast_loop(), name="ws-broadcast-loop")


@app.websocket("/ws")
async def ws_telemetry(ws: WebSocket) -> None:
    await _ws_mgr.connect(ws)

    async def _heartbeat() -> None:
        # Server-initiated ping every 20s — surfaces dead connections faster
        try:
            while True:
                await asyncio.sleep(20)
                await ws.send_text(json.dumps({"type": "ping", "ts": datetime.utcnow().isoformat()}))
        except Exception:
            return

    hb_task = asyncio.create_task(_heartbeat())
    try:
        snapshot = await _state_snapshot()
        await ws.send_text(json.dumps({"type": "state", "data": snapshot.model_dump()}, default=str))
        while True:
            await ws.receive_text()  # keep-alive: any client message is fine
    except WebSocketDisconnect:
        _ws_mgr.disconnect(ws)
    except Exception as exc:
        logger.warning(f"WS error: {exc}")
        _ws_mgr.disconnect(ws)
    finally:
        hb_task.cancel()
