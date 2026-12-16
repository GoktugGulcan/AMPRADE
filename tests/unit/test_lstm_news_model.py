"""Unit tests for NewsAugmentedLSTMModel — architecture, forward pass, scalers."""
import pytest
import numpy as np
import pandas as pd
import torch
from datetime import datetime, timezone

from models.lstm_news_model import (
    NewsAugmentedLSTMModel,
    _NewsAugmentedLSTMModule,
    _SelfAttention,
    PRICE_FEATURE_COLS,
    SENTIMENT_FEATURE_COLS,
    ALL_FEATURE_COLS,
)
from config import LSTM_LOOKBACK, LSTM_HIDDEN_SIZE


# -----------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------

def _make_combined_df(n: int = 200, seed: int = 0) -> pd.DataFrame:
    """Generates a minimal combined DataFrame for model tests."""
    rng   = np.random.default_rng(seed)
    close = 100 + np.cumsum(rng.normal(0, 0.3, n))

    df = pd.DataFrame({
        "close":            close,
        "volume":           rng.uniform(500, 5000, n),
        "atr":              rng.uniform(0.5, 3.0, n),
        "rsi":              rng.uniform(20, 80, n),
        "adx":              rng.uniform(10, 45, n),
        "close_z_score":    rng.uniform(-3, 3, n),
        "bb_width_pct_slope": rng.uniform(-0.2, 0.2, n),
        "atr_percentile":   rng.uniform(0, 1, n),
        "agg_nis":          rng.uniform(-1, 1, n),
        "velocity":         rng.uniform(0, 0.5, n),
        "momentum":         rng.uniform(-0.5, 0.5, n),
        "polarity_ratio":   rng.uniform(0.3, 0.7, n),
        # needed by triple-barrier labelling
        "high":  close * (1 + rng.uniform(0, 0.01, n)),
        "low":   close * (1 - rng.uniform(0, 0.01, n)),
    }, index=pd.date_range("2024-01-01", periods=n, freq="15min"))
    return df


# -----------------------------------------------------------------------
# Architecture tests
# -----------------------------------------------------------------------

class TestLSTMModule:

    def test_output_shape(self):
        model = _NewsAugmentedLSTMModule()
        x     = torch.randn(4, LSTM_LOOKBACK, 12)   # batch=4
        out   = model(x)
        assert out.shape == (4, 3)

    def test_single_sample(self):
        model = _NewsAugmentedLSTMModule()
        x     = torch.randn(1, LSTM_LOOKBACK, 12)
        out   = model(x)
        assert out.shape == (1, 3)

    def test_attention_output_shape(self):
        attn  = _SelfAttention(hidden_dim=256)
        x     = torch.randn(2, LSTM_LOOKBACK, 256)
        out   = attn(x)
        assert out.shape == (2, 256)


# -----------------------------------------------------------------------
# Model wrapper tests
# -----------------------------------------------------------------------

class TestNewsAugmentedLSTMModel:

    def test_column_counts(self):
        assert len(PRICE_FEATURE_COLS)     == 8
        assert len(SENTIMENT_FEATURE_COLS) == 4
        assert len(ALL_FEATURE_COLS)       == 12

    def test_predict_before_load_raises(self, tmp_path, monkeypatch):
        monkeypatch.setattr("models.lstm_news_model.MODEL_DIR", str(tmp_path))
        model = NewsAugmentedLSTMModel()
        df    = _make_combined_df(n=LSTM_LOOKBACK + 5)
        with pytest.raises((FileNotFoundError, RuntimeError, AttributeError)):
            model.predict(df)

    def test_predict_returns_probabilities_summing_to_one(self, tmp_path, monkeypatch):
        monkeypatch.setattr("models.lstm_news_model.MODEL_DIR", str(tmp_path))

        df    = _make_combined_df(n=250, seed=1)
        model = NewsAugmentedLSTMModel()
        model.train(df, epochs=2, batch_size=32)

        recent = df.tail(LSTM_LOOKBACK + 5)
        probs  = model.predict(recent)

        assert len(probs) == 3
        assert abs(sum(probs) - 1.0) < 1e-5
        assert all(0.0 <= p <= 1.0 for p in probs)

    def test_train_raises_on_missing_columns(self):
        df    = pd.DataFrame({"close": [100.0] * 100})
        model = NewsAugmentedLSTMModel()
        with pytest.raises(ValueError, match="missing required columns"):
            model.train(df, epochs=1)

    def test_save_and_load_roundtrip(self, tmp_path, monkeypatch):
        monkeypatch.setattr("models.lstm_news_model.MODEL_DIR", str(tmp_path))

        df    = _make_combined_df(n=250, seed=2)
        model = NewsAugmentedLSTMModel()
        model.train(df, epochs=2, batch_size=32)

        probs_before = model.predict(df.tail(LSTM_LOOKBACK + 5))

        # Reload from disk
        model2 = NewsAugmentedLSTMModel()
        model2.load(directory=str(tmp_path))
        probs_after = model2.predict(df.tail(LSTM_LOOKBACK + 5))

        assert np.allclose(probs_before, probs_after, atol=1e-5)

    def test_predict_returns_flat_when_insufficient_rows(self, tmp_path, monkeypatch):
        monkeypatch.setattr("models.lstm_news_model.MODEL_DIR", str(tmp_path))

        df    = _make_combined_df(n=250)
        model = NewsAugmentedLSTMModel()
        model.train(df, epochs=1, batch_size=32)

        short_df = df.tail(5)   # way less than LSTM_LOOKBACK
        probs    = model.predict(short_df)
        assert probs[0] == 1.0  # flat
