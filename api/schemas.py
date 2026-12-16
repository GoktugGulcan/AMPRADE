"""Pydantic models for the AMPRADE control API."""
from datetime import datetime
from typing import Any, Optional

from pydantic import BaseModel, Field


class StateSnapshot(BaseModel):
    """A snapshot of the global state controller plus enriched runtime data."""
    state_version: int
    last_updated: datetime
    flags: dict[str, Any]
    equity: float
    max_equity: float
    drawdown_pct: float
    consecutive_sls: int
    recovery_mode: str
    open_positions: dict[str, dict]
    open_positions_list: list[dict] = Field(default_factory=list)
    active_assets: list[str]
    agent_running: bool
    system_state: str = "NOT_RUNNING"
    news_article_count: int = 0
    lstm_min_articles: int = 0


class TradeRecord(BaseModel):
    asset: str
    action: str
    entry_price: float
    fill_size: float
    is_maker: bool
    ml_prob: float
    opened_at: str


class ConfigSnapshot(BaseModel):
    """Subset of config.py that is safe + useful to expose."""
    primary_asset: str
    macro_anchor: str
    supported_assets: list[str]
    active_assets: list[str]
    timeframes: dict[str, str]
    starting_balance: float
    base_risk_pct: float
    max_concurrent_positions: int
    max_leverage: float
    kill_switch_dd_pct: float
    max_daily_loss_pct: float
    sl_atr_multiplier: float
    tp_atr_multiplier: float
    max_holding_candles: int
    z_threshold: float
    rsi_threshold: float
    sma200z_threshold: float
    adx_max: int
    exhaustion_lookback: int
    ml_gate_enabled: bool
    lstm_enabled: bool
    paper_trading: bool
    per_asset_params: dict[str, dict]


class ConfigPatch(BaseModel):
    """Mutable subset of config that the UI may patch live."""
    sl_atr_multiplier: Optional[float] = Field(None, gt=0, le=5)
    tp_atr_multiplier: Optional[float] = Field(None, gt=0, le=20)
    max_holding_candles: Optional[int] = Field(None, gt=0, le=200)
    z_threshold: Optional[float] = Field(None, gt=0, le=10)
    rsi_threshold: Optional[float] = Field(None, gt=0, le=50)
    sma200z_threshold: Optional[float] = Field(None, gt=0, le=10)
    adx_max: Optional[int] = Field(None, gt=0, le=100)
    exhaustion_lookback: Optional[int] = Field(None, gt=0, le=50)
    base_risk_pct: Optional[float] = Field(None, gt=0, le=0.10)
    ml_gate_enabled: Optional[bool] = None
    lstm_enabled: Optional[bool] = None


class AssetActivationRequest(BaseModel):
    assets: list[str]


class CandleResponse(BaseModel):
    asset: str
    timeframe: str
    candles: list[dict]


class MetricsSnapshot(BaseModel):
    starting_balance: float
    current_equity: float
    max_equity: float
    total_return_pct: float
    drawdown_pct: float
    consecutive_sls: int
    recent_trades: list[dict]
    win_rate: float
    profit_factor: float
