"""Unit tests for ExhaustionStrategy signal generation."""
import pandas as pd
import numpy as np
import pytest
from strategy.exhaustion_strategy import ExhaustionStrategy


def _make_bar(**overrides) -> dict:
    """Returns a dict of required columns with sensible neutral defaults."""
    defaults = {
        "close": 100.0,
        "atr": 2.0,
        "close_z_score": 0.0,
        "rsi": 50.0,
        "atr_percentile": 0.60,
        "acceleration": 0.0,
        "bb_width_pct_slope": 0.0,
        "dist_sma_200_z": 2.0,
        "adx": 30.0,
    }
    defaults.update(overrides)
    return defaults


def _make_df(bars: list[dict]) -> pd.DataFrame:
    return pd.DataFrame(bars)


def _window(panic_bar: dict, current_bar: dict, size: int = None) -> pd.DataFrame:
    """Build an N-bar window: panic at index 0, neutrals in middle, current at end.
    size defaults to EXHAUSTION_LOOKBACK so the panic bar always falls inside the window.
    """
    from config import EXHAUSTION_LOOKBACK
    if size is None:
        size = max(EXHAUSTION_LOOKBACK, 3)
    neutral = _make_bar()
    bars = [panic_bar] + [neutral] * (size - 2) + [current_bar]
    return pd.DataFrame(bars)


@pytest.fixture
def strategy():
    return ExhaustionStrategy()


class TestExhaustionSignal:

    def test_flat_signal_on_neutral_bar(self, strategy):
        df = _make_df([_make_bar()])
        sig = strategy.generate_signal(df)
        assert sig["action"] == "flat"

    def test_long_signal_on_panic_then_reversal(self, strategy):
        # Z must exceed Z_THRESHOLD (3.0) and RSI < RSI_THRESHOLD (30) — strict-less.
        panic = _make_bar(close_z_score=-3.5, rsi=20.0, dist_sma_200_z=2.0, adx=30.0)
        now   = _make_bar(close_z_score=-1.0, rsi=35.0,
                          acceleration=0.5, bb_width_pct_slope=-0.1,
                          dist_sma_200_z=2.0, adx=30.0)
        sig = strategy.generate_signal(_window(panic, now))
        assert sig["action"] == "long"
        assert sig["tp"] > now["close"]
        assert sig["sl"] < now["close"]

    def test_short_signal_on_euphoria_then_reversal(self, strategy):
        euphoria = _make_bar(close_z_score=3.5, rsi=80.0, dist_sma_200_z=2.0, adx=30.0)
        now      = _make_bar(close_z_score=1.0, rsi=65.0,
                             acceleration=-0.5, bb_width_pct_slope=-0.1,
                             dist_sma_200_z=2.0, adx=30.0)
        sig = strategy.generate_signal(_window(euphoria, now))
        assert sig["action"] == "short"
        assert sig["tp"] < now["close"]
        assert sig["sl"] > now["close"]

    def test_regime_filter_blocks_signal_when_adx_too_high(self, strategy):
        panic = _make_bar(close_z_score=-3.5, rsi=20.0, dist_sma_200_z=2.0, adx=50.0)
        now   = _make_bar(acceleration=0.5, bb_width_pct_slope=-0.1,
                          dist_sma_200_z=2.0, adx=50.0)
        sig = strategy.generate_signal(_window(panic, now))
        assert sig["action"] == "flat"

    def test_regime_filter_blocks_when_sma200z_too_small(self, strategy):
        panic = _make_bar(close_z_score=-3.5, rsi=20.0, dist_sma_200_z=0.5)
        now   = _make_bar(acceleration=0.5, bb_width_pct_slope=-0.1,
                          dist_sma_200_z=0.5)
        sig = strategy.generate_signal(_window(panic, now))
        assert sig["action"] == "flat"

    def test_flat_when_no_reversal_yet(self, strategy):
        # Panic happened but momentum still falling and vol still expanding
        panic = _make_bar(close_z_score=-3.5, rsi=20.0, dist_sma_200_z=2.0)
        now   = _make_bar(close_z_score=-2.0, rsi=22.0,
                          acceleration=-0.3, bb_width_pct_slope=0.2,  # still expanding
                          dist_sma_200_z=2.0)
        sig = strategy.generate_signal(_window(panic, now))
        assert sig["action"] == "flat"

    def test_flat_when_no_panic_in_window(self, strategy):
        # Reversal signs present but no recent panic
        bar1 = _make_bar(close_z_score=0.5, rsi=50.0, dist_sma_200_z=2.0)
        bar2 = _make_bar(close_z_score=0.3, rsi=48.0,
                         acceleration=0.5, bb_width_pct_slope=-0.1,
                         dist_sma_200_z=2.0)
        sig = strategy.generate_signal(_window(bar1, bar2))
        assert sig["action"] == "flat"

    def test_empty_df_returns_flat(self, strategy):
        sig = strategy.generate_signal(pd.DataFrame())
        assert sig["action"] == "flat"

    def test_too_few_bars_returns_flat(self, strategy):
        df = _make_df([_make_bar(close_z_score=-3.5, rsi=20.0)])
        sig = strategy.generate_signal(df)
        assert sig["action"] == "flat"

    def test_missing_columns_returns_flat(self, strategy):
        df = pd.DataFrame([{"close": 100.0}] * 5)
        sig = strategy.generate_signal(df)
        assert sig["action"] == "flat"

    def test_confidence_scales_with_z_score(self, strategy):
        # Both above Z_THRESHOLD (3.0); high should yield higher confidence
        panic_low  = _make_bar(close_z_score=-3.1, rsi=25.0, dist_sma_200_z=2.0)
        panic_high = _make_bar(close_z_score=-3.9, rsi=25.0, dist_sma_200_z=2.0)
        now        = _make_bar(acceleration=0.5, bb_width_pct_slope=-0.1, dist_sma_200_z=2.0)
        sig_low  = strategy.generate_signal(_window(panic_low,  now))
        sig_high = strategy.generate_signal(_window(panic_high, now))
        assert sig_high["confidence"] > sig_low["confidence"]


class TestPerAssetParams:

    def test_validated_asset_loads_params_from_per_asset_dict(self):
        from config import PER_ASSET_PARAMS
        params = PER_ASSET_PARAMS["SOL/USDT"]
        s = ExhaustionStrategy(asset="SOL/USDT")
        assert s.z_threshold       == params["z"]
        assert s.rsi_threshold     == params["rsi"]
        assert s.lookback          == params["lookback"]
        assert s.tp_mult           == params["tp"]
        assert s.sl_mult           == params["sl"]
        assert s.max_holding       == params["max_hold"]
        assert s.sma200z_threshold == params["sma200z"]

    def test_unvalidated_asset_raises(self):
        with pytest.raises(ValueError, match="no validated params"):
            ExhaustionStrategy(asset="DOGE/USDT")

    def test_explicit_kwargs_override_per_asset(self):
        s = ExhaustionStrategy(asset="SOL/USDT", z_threshold=4.2, lookback=7)
        assert s.z_threshold == 4.2
        assert s.lookback    == 7
        # Other fields still come from PER_ASSET_PARAMS
        assert s.tp_mult == pytest.approx(3.5)

    def test_no_asset_falls_back_to_module_defaults(self):
        from config import Z_THRESHOLD, RSI_THRESHOLD, EXHAUSTION_LOOKBACK
        s = ExhaustionStrategy()
        assert s.z_threshold   == Z_THRESHOLD
        assert s.rsi_threshold == RSI_THRESHOLD
        assert s.lookback      == EXHAUSTION_LOOKBACK
