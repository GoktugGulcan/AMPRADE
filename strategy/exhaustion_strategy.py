import pandas as pd
from typing import Dict, Any, Optional
from strategy.base_strategy import BaseStrategy
import config as cfg
from utils.logger import get_logger

logger = get_logger(__name__)

ATR_PCT_MIN = 0.50  # minimum atr_percentile for any trade


class ExhaustionStrategy(BaseStrategy):
    """
    Two-Stage Exhaustion Detector.

    Stage 1 — Panic/Euphoria within last `lookback` bars (vol elevated):
      Long:  min(Z) over window < -z_threshold AND min(RSI) < rsi_threshold
      Short: max(Z) over window > +z_threshold AND max(RSI) > 100-rsi_threshold
      AND atr_percentile > atr_pct_min (volatility regime confirmed)

    Stage 2 — Momentum reversal at the current bar:
      Long:  acceleration > 0  (downside momentum decelerating)
      Short: acceleration < 0  (upside momentum decelerating)

    Regime filter (any trade):
      |dist_sma_200_z| > sma200z_threshold AND ADX < adx_max

    Risk: SL = sl_mult × ATR, TP = tp_mult × ATR, max_holding = max_holding_candles

    Parameter resolution priority:
      1. Explicit kwargs (used by parameter sweep scripts)
      2. config.PER_ASSET_PARAMS[asset] when `asset` is provided
      3. Module-level config defaults (SOL-tuned)

    Passing `asset` for an entry that has no validated params raises ValueError —
    refusing to trade with unvalidated SOL params on a different asset.
    """

    def __init__(
        self,
        asset: Optional[str] = None,
        lookback: Optional[int] = None,
        z_threshold: Optional[float] = None,
        rsi_threshold: Optional[float] = None,
        sma200z_threshold: Optional[float] = None,
        adx_max: Optional[float] = None,
        atr_pct_min: Optional[float] = None,
        tp_mult: Optional[float] = None,
        sl_mult: Optional[float] = None,
        max_holding: Optional[int] = None,
    ):
        self.asset = asset

        # Per-asset overrides win, then explicit kwargs win on top of those.
        per_asset: dict = {}
        if asset is not None:
            if asset not in cfg.PER_ASSET_PARAMS:
                raise ValueError(
                    f"ExhaustionStrategy: asset '{asset}' has no validated params in "
                    f"config.PER_ASSET_PARAMS. Run sweep_walkforward.py --asset {asset} first."
                )
            per_asset = cfg.PER_ASSET_PARAMS[asset]

        def _pick(kwarg_value, per_asset_key: str, fallback):
            if kwarg_value is not None:
                return kwarg_value
            if per_asset_key in per_asset:
                return per_asset[per_asset_key]
            return fallback

        self.lookback          = _pick(lookback,          "lookback", cfg.EXHAUSTION_LOOKBACK)
        self.z_threshold       = _pick(z_threshold,       "z",        cfg.Z_THRESHOLD)
        self.rsi_threshold     = _pick(rsi_threshold,     "rsi",      cfg.RSI_THRESHOLD)
        self.sma200z_threshold = _pick(sma200z_threshold, "sma200z",  cfg.SMA200Z_THRESHOLD)
        self.adx_max           = _pick(adx_max,           "adx_max",  cfg.ADX_MAX)
        self.atr_pct_min       = atr_pct_min if atr_pct_min is not None else ATR_PCT_MIN
        self.tp_mult           = _pick(tp_mult,           "tp",       cfg.TP_ATR_MULTIPLIER)
        self.sl_mult           = _pick(sl_mult,           "sl",       cfg.SL_ATR_MULTIPLIER)
        self.max_holding       = _pick(max_holding,       "max_hold", cfg.MAX_HOLDING_CANDLES)

    def generate_signal(self, df: pd.DataFrame, **kwargs) -> Dict[str, Any]:
        signal = {
            "action": "flat",
            "confidence": 0.0,
            "tp": 0.0,
            "sl": 0.0,
            "max_holding": self.max_holding,
        }

        required_cols = [
            'atr', 'close_z_score', 'rsi', 'atr_percentile',
            'acceleration', 'dist_sma_200_z', 'adx',
        ]
        if df.empty or len(df) < self.lookback or not all(c in df.columns for c in required_cols):
            return signal

        bar      = df.iloc[-1]
        window   = df.iloc[-self.lookback:]
        close    = bar['close']
        atr      = bar['atr']
        accel    = bar['acceleration']
        atr_pct  = bar['atr_percentile']
        sma200z  = bar['dist_sma_200_z']
        adx      = bar['adx']

        regime_ok = (abs(sma200z) > self.sma200z_threshold) and (adx < self.adx_max)
        if not regime_ok or atr_pct <= self.atr_pct_min:
            return signal

        sl_dist = atr * self.sl_mult
        tp_dist = atr * self.tp_mult

        z_min   = window['close_z_score'].min()
        z_max   = window['close_z_score'].max()
        rsi_min = window['rsi'].min()
        rsi_max = window['rsi'].max()

        long_panic    = (z_min < -self.z_threshold) and (rsi_min < self.rsi_threshold)
        short_euphor  = (z_max > self.z_threshold)  and (rsi_max > (100 - self.rsi_threshold))

        if long_panic and accel > 0:
            signal["action"]     = "long"
            signal["confidence"] = min(abs(z_min) / 4.0, 1.0)
            signal["sl"]         = close - sl_dist
            signal["tp"]         = close + tp_dist
        elif short_euphor and accel < 0:
            signal["action"]     = "short"
            signal["confidence"] = min(abs(z_max) / 4.0, 1.0)
            signal["sl"]         = close + sl_dist
            signal["tp"]         = close - tp_dist

        return signal
