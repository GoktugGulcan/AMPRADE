"""Unit tests for SentimentFeatureBuilder."""
import pytest
import tempfile
import pandas as pd
import numpy as np
from datetime import datetime, timezone, timedelta

from data.sentiment_store import SentimentStore
from utils.sentiment_features import SentimentFeatureBuilder, SENTIMENT_COLS


@pytest.fixture
def store_with_data(tmp_path):
    store = SentimentStore(db_path=str(tmp_path / "test.db"))
    base  = datetime(2024, 6, 1, 12, 0, 0, tzinfo=timezone.utc)

    for i in range(20):
        pub    = base + timedelta(minutes=i * 20)
        row_id = store.insert_article(f"Test headline {i}", "coindesk.com", pub)
        score  = 0.8 if i % 2 == 0 else -0.5
        store.mark_sentiment(row_id, score=score, confidence=0.9)

    return store, base


class TestSentimentFeatureBuilder:

    def test_build_for_index_returns_correct_columns(self, store_with_data):
        store, base = store_with_data
        builder = SentimentFeatureBuilder(store, lookback_hours=2)

        index = pd.date_range(
            start=base + timedelta(hours=3),
            periods=5,
            freq="15min",
            tz=timezone.utc,
        )
        df = builder.build_for_index(index)

        assert list(df.columns) == SENTIMENT_COLS
        assert len(df) == 5

    def test_build_for_index_no_lookahead(self, store_with_data):
        """Candles before any news should have zero features."""
        store, base = store_with_data
        builder = SentimentFeatureBuilder(store, lookback_hours=2)

        # Use timestamps BEFORE any data was inserted
        early_index = pd.date_range(
            start=base - timedelta(hours=10),
            periods=3,
            freq="15min",
            tz=timezone.utc,
        )
        df = builder.build_for_index(early_index)
        assert (df["agg_nis"] == 0.0).all()

    def test_get_latest_returns_dict_with_correct_keys(self, store_with_data):
        store, base = store_with_data
        builder = SentimentFeatureBuilder(store, lookback_hours=2)

        as_of  = base + timedelta(hours=4)
        result = builder.get_latest(as_of=as_of)

        assert set(result.keys()) == set(SENTIMENT_COLS)
        assert all(isinstance(v, float) for v in result.values())

    def test_clip_features_bounds(self):
        raw = {
            "agg_nis":        10.0,   # should clip to 3.0
            "velocity":       -1.0,   # should clip to 0.0
            "momentum":       -5.0,   # should clip to -3.0
            "polarity_ratio":  2.0,   # should clip to 1.0
        }
        clipped = SentimentFeatureBuilder.clip_features(raw)
        assert clipped["agg_nis"]        == pytest.approx(3.0)
        assert clipped["velocity"]       == pytest.approx(0.0)
        assert clipped["momentum"]       == pytest.approx(-3.0)
        assert clipped["polarity_ratio"] == pytest.approx(1.0)

    def test_zero_pad_when_empty_store(self, tmp_path):
        store   = SentimentStore(db_path=str(tmp_path / "empty.db"))
        builder = SentimentFeatureBuilder(store)

        result = builder.get_latest()
        assert result["agg_nis"]        == pytest.approx(0.0)
        assert result["velocity"]       == pytest.approx(0.0)
        assert result["polarity_ratio"] == pytest.approx(0.5)
