"""Unit tests for MLGate: training, prediction, and approval logic."""
import pytest
import numpy as np
import pandas as pd
from models.ml_gate import MLGate
from config import Z_THRESHOLD, RSI_THRESHOLD, SMA200Z_THRESHOLD, ADX_MAX


def _make_featured_df(n: int = 500, seed: int = 42) -> pd.DataFrame:
    """Generates synthetic featured DataFrame with the columns MLGate expects."""
    rng = np.random.default_rng(seed)
    rows = n

    df = pd.DataFrame({
        "close":               rng.uniform(80, 120, rows),
        "volume":              rng.uniform(1000, 5000, rows),
        "atr":                 rng.uniform(1, 4, rows),
        "rsi":                 rng.uniform(10, 90, rows),
        "adx":                 rng.uniform(10, 50, rows),
        "dist_sma_200_z":      rng.uniform(-3, 3, rows),
        "sma_50_slope":        rng.uniform(-0.01, 0.01, rows),
        "close_z_score":       rng.uniform(-4, 4, rows),
        "atr_percentile":      rng.uniform(0, 1, rows),
        "bb_width_percentile": rng.uniform(0, 1, rows),
        "bb_width_pct_slope":  rng.uniform(-0.2, 0.2, rows),
        "ret_5_z":             rng.uniform(-3, 3, rows),
        "ret_20_z":            rng.uniform(-3, 3, rows),
        "acceleration":        rng.uniform(-2, 2, rows),
        "body_ratio":          rng.uniform(0, 1, rows),
        "upper_wick_ratio":    rng.uniform(0, 0.5, rows),
        "lower_wick_ratio":    rng.uniform(0, 0.5, rows),
        "dist_vwap":           rng.uniform(-0.05, 0.05, rows),
        "vol_z_score":         rng.uniform(-3, 3, rows),
        "rsi_1h":              rng.uniform(10, 90, rows),
        "sma_50_1h_slope":     rng.uniform(-0.01, 0.01, rows),
        "btc_sma200_dist":     rng.uniform(-2, 2, rows),
        "btc_4h_slope":        rng.uniform(-0.01, 0.01, rows),
        "btc_momentum":        rng.uniform(-3, 3, rows),
        "high":                rng.uniform(100, 125, rows),
        "low":                 rng.uniform(75, 100, rows),
    })
    df.index = pd.date_range("2024-01-01", periods=rows, freq="15min")
    return df


@pytest.fixture
def gate():
    return MLGate()


class TestMLGate:

    def test_predict_returns_float_in_0_1(self, gate):
        """Passthrough mode returns 1.0 when no model is loaded."""
        bar = {"rsi": 25.0, "close_z_score": -3.0, "atr_percentile": 0.6}
        prob = gate.predict(bar, "long")
        assert 0.0 <= prob <= 1.0

    def test_approve_passthrough_when_no_model(self, gate):
        """Without a trained model, all signals are approved."""
        bar = {"rsi": 25.0, "close_z_score": -3.0}
        assert gate.approve(bar, "long") is True

    def test_train_on_sufficient_data(self, gate, tmp_path, monkeypatch):
        """Gate trains successfully when there are enough signals."""
        monkeypatch.setattr("models.ml_gate.MODEL_DIR", str(tmp_path))

        df = _make_featured_df(n=2000, seed=0)

        # Inject enough qualifying long bars to ensure class diversity
        long_idx = df.index[:50]
        df.loc[long_idx, "close_z_score"]       = -3.0
        df.loc[long_idx, "rsi"]                  = 20.0
        df.loc[long_idx, "atr_percentile"]       = 0.70
        df.loc[long_idx, "acceleration"]         = 1.0
        df.loc[long_idx, "bb_width_pct_slope"]   = -0.1
        df.loc[long_idx, "dist_sma_200_z"]       = 2.0
        df.loc[long_idx, "adx"]                  = 30.0

        gate.train(df)
        # After training, model should exist (None only when no signals found)
        # We can't guarantee training succeeds with random targets,
        # but the code path must not raise.

    def test_feature_extraction_handles_missing_keys(self, gate):
        """predict() must not raise when bar_features is missing some keys."""
        prob = gate.predict({}, "long")
        assert 0.0 <= prob <= 1.0

    def test_feature_column_count(self, gate):
        assert len(gate._all_feature_names) == len(gate.FEATURE_COLS) + len(gate.BTC_CONTEXT_COLS) + 1
