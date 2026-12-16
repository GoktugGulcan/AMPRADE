"""
Integration test: end-to-end pipeline from sentiment store → features → LSTM prediction.
Verifies that the full chain works without crashes and produces valid outputs.
"""
import pytest
import numpy as np
import pandas as pd
from datetime import datetime, timezone, timedelta

from data.sentiment_store import SentimentStore
from utils.sentiment_features import SentimentFeatureBuilder, SENTIMENT_COLS
from models.lstm_news_model import (
    NewsAugmentedLSTMModel,
    PRICE_FEATURE_COLS,
    ALL_FEATURE_COLS,
)
from config import LSTM_LOOKBACK


def _price_df(n: int = 250, seed: int = 7) -> pd.DataFrame:
    rng   = np.random.default_rng(seed)
    close = 100 + np.cumsum(rng.normal(0, 0.3, n))
    return pd.DataFrame({
        "close":              close,
        "volume":             rng.uniform(500, 5000, n),
        "atr":                rng.uniform(0.5, 3.0, n),
        "rsi":                rng.uniform(20, 80, n),
        "adx":                rng.uniform(10, 45, n),
        "close_z_score":      rng.uniform(-3, 3, n),
        "bb_width_pct_slope": rng.uniform(-0.2, 0.2, n),
        "atr_percentile":     rng.uniform(0, 1, n),
        "high":               close * 1.005,
        "low":                close * 0.995,
    }, index=pd.date_range("2024-03-01", periods=n, freq="15min", tz=timezone.utc))


class TestNewsToLSTPipeline:

    @pytest.fixture
    def store(self, tmp_path):
        s   = SentimentStore(db_path=str(tmp_path / "pipeline.db"))
        now = datetime(2024, 3, 1, tzinfo=timezone.utc)
        for i in range(40):
            pub    = now + timedelta(minutes=i * 30)
            row_id = s.insert_article(f"Pipeline headline {i}", "coindesk.com", pub)
            s.mark_sentiment(row_id, score=0.6 if i % 3 else -0.4, confidence=0.85)
        return s

    def test_sentiment_features_align_to_price_index(self, store):
        df      = _price_df()
        builder = SentimentFeatureBuilder(store, lookback_hours=4)
        sent_df = builder.build_for_index(df.index)

        assert list(sent_df.columns) == SENTIMENT_COLS
        assert len(sent_df) == len(df)
        assert sent_df.index.equals(df.index)

    def test_combined_df_has_all_feature_cols(self, store):
        df      = _price_df()
        builder = SentimentFeatureBuilder(store, lookback_hours=4)
        sent_df = builder.build_for_index(df.index)
        combined = pd.concat([df, sent_df], axis=1)

        for col in ALL_FEATURE_COLS:
            assert col in combined.columns, f"Missing column: {col}"

    def test_model_predict_on_combined_features(self, store, tmp_path, monkeypatch):
        monkeypatch.setattr("models.lstm_news_model.MODEL_DIR", str(tmp_path))

        df      = _price_df(n=300)
        builder = SentimentFeatureBuilder(store, lookback_hours=4)
        sent_df = builder.build_for_index(df.index)
        combined = pd.concat([df, sent_df], axis=1)
        combined[SENTIMENT_COLS] = combined[SENTIMENT_COLS].fillna(0.0)

        model = NewsAugmentedLSTMModel()
        model.train(combined, epochs=2, batch_size=32)

        recent = combined.tail(LSTM_LOOKBACK + 5)
        probs  = model.predict(recent)

        assert len(probs) == 3
        assert abs(sum(probs) - 1.0) < 1e-5

    def test_pipeline_works_with_zero_news(self, tmp_path, monkeypatch):
        """Pipeline must work even when sentiment store is completely empty."""
        monkeypatch.setattr("models.lstm_news_model.MODEL_DIR", str(tmp_path))

        empty_store = SentimentStore(db_path=str(tmp_path / "empty.db"))
        df          = _price_df(n=300)
        builder     = SentimentFeatureBuilder(empty_store)
        sent_df     = builder.build_for_index(df.index)
        combined    = pd.concat([df, sent_df], axis=1)

        assert (combined["agg_nis"] == 0.0).all()

        model = NewsAugmentedLSTMModel()
        model.train(combined, epochs=2, batch_size=32)
        probs = model.predict(combined.tail(LSTM_LOOKBACK + 5))

        assert abs(sum(probs) - 1.0) < 1e-5
