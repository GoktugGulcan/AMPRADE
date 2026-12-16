"""Unit tests for SentimentStore — insert, score, query, feature computation."""
import pytest
import tempfile
import os
from datetime import datetime, timezone, timedelta

from data.sentiment_store import SentimentStore, _title_hash


@pytest.fixture
def store(tmp_path):
    db = str(tmp_path / "test.db")
    return SentimentStore(db_path=db)


class TestSentimentStore:

    def test_insert_article_returns_id(self, store):
        pub = datetime.now(timezone.utc)
        row_id = store.insert_article("SOL surges 10%", "coindesk.com", pub)
        assert isinstance(row_id, int)
        assert row_id > 0

    def test_insert_duplicate_returns_none(self, store):
        pub = datetime.now(timezone.utc)
        store.insert_article("SOL surges 10%", "coindesk.com", pub)
        result = store.insert_article("SOL surges 10%", "coindesk.com", pub)
        assert result is None

    def test_get_unprocessed_returns_unscored(self, store):
        pub = datetime.now(timezone.utc)
        row_id = store.insert_article("Bitcoin crashes", "decrypt.co", pub)
        unprocessed = store.get_unprocessed()
        assert any(r["id"] == row_id for r in unprocessed)

    def test_mark_sentiment_removes_from_unprocessed(self, store):
        pub = datetime.now(timezone.utc)
        row_id = store.insert_article("ETH upgrade", "cointelegraph.com", pub)
        store.mark_sentiment(row_id, score=0.8, confidence=0.95)

        unprocessed = store.get_unprocessed()
        assert not any(r["id"] == row_id for r in unprocessed)

    def test_get_features_returns_zero_when_no_news(self, store):
        as_of = datetime.now(timezone.utc)
        window = store.get_features(as_of)
        assert window.agg_nis == 0.0
        assert window.velocity == 0.0
        assert window.momentum == 0.0
        assert window.polarity_ratio == 0.5  # neutral default

    def test_get_features_positive_news_yields_positive_nis(self, store):
        now = datetime.now(timezone.utc)
        pub = now - timedelta(minutes=30)

        for i in range(5):
            row_id = store.insert_article(f"SOL rally headline {i}", "coindesk.com", pub)
            store.mark_sentiment(row_id, score=0.9, confidence=1.0)

        window = store.get_features(now, lookback_hours=2)
        assert window.agg_nis > 0

    def test_get_features_no_lookahead(self, store):
        """Articles published AFTER as_of must not appear in features."""
        now = datetime.now(timezone.utc)
        future_pub = now + timedelta(hours=1)

        row_id = store.insert_article("Future event", "coindesk.com", future_pub)
        store.mark_sentiment(row_id, score=0.9, confidence=1.0)

        window = store.get_features(now, lookback_hours=4)
        assert window.agg_nis == 0.0

    def test_velocity_reflects_article_count(self, store):
        now = datetime.now(timezone.utc)
        for i in range(10):
            pub = now - timedelta(minutes=i * 5)
            store.insert_article(f"News {i}", "decrypt.co", pub)

        window = store.get_features(now, lookback_hours=1)
        assert window.velocity > 0

    def test_article_and_scored_counts(self, store):
        pub = datetime.now(timezone.utc)
        row_id = store.insert_article("Count test", "coindesk.com", pub)
        assert store.article_count() == 1
        assert store.scored_count() == 0

        store.mark_sentiment(row_id, score=0.5)
        assert store.scored_count() == 1

    def test_polarity_ratio_all_positive(self, store):
        now = datetime.now(timezone.utc)
        for i in range(4):
            pub = now - timedelta(minutes=i * 10)
            row_id = store.insert_article(f"Bull {i}", "coindesk.com", pub)
            store.mark_sentiment(row_id, score=0.8)

        window = store.get_features(now, lookback_hours=2)
        assert window.polarity_ratio == pytest.approx(1.0)
