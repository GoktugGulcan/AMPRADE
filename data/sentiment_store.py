"""
SentimentStore — SQLite-backed persistence layer for news articles and
their FinBERT sentiment scores.

Schema
------
articles(id, title_hash, title, source, url, published_at, collected_at)
sentiments(article_id, score, confidence, processed_at)

All timestamps are stored as UTC ISO-8601 strings so they survive
process restarts and are human-readable without extra tooling.
"""

import sqlite3
import hashlib
from datetime import datetime, timezone, timedelta
from typing import Optional
from contextlib import contextmanager
from dataclasses import dataclass

import numpy as np

from config import BASE_DIR, SENTIMENT_DECAY_LAMBDA, SOURCE_WEIGHTS
from utils.logger import get_logger

import os

DB_PATH = os.path.join(BASE_DIR, "news_store.db")
logger = get_logger("sentiment_store")


@dataclass(frozen=True)
class SentimentWindow:
    """Aggregated sentiment features for a single time window."""
    agg_nis:       float   # decay-weighted NIS score
    velocity:      float   # articles per hour (normalised 0-1)
    momentum:      float   # agg_nis delta vs 4 h ago
    polarity_ratio: float  # fraction of positive articles (0-1)


def _title_hash(title: str) -> str:
    return hashlib.sha256(title.strip().lower().encode()).hexdigest()[:16]


def _source_weight(source: str) -> float:
    for domain, w in SOURCE_WEIGHTS.items():
        if domain in source:
            return w
    return SOURCE_WEIGHTS["default"]


class SentimentStore:
    """
    Thread-safe (one connection per call via context manager) SQLite store.
    Provides:
      - insert_article()   : save a raw article (idempotent via title_hash)
      - mark_sentiment()   : save FinBERT result for an article
      - get_unprocessed()  : fetch articles not yet scored
      - get_features()     : compute 4 aggregated sentiment features
    """

    def __init__(self, db_path: str = DB_PATH):
        self.db_path = db_path
        self._init_db()

    # ------------------------------------------------------------------
    # Connection management
    # ------------------------------------------------------------------

    @contextmanager
    def _conn(self):
        conn = sqlite3.connect(self.db_path, timeout=10)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    # ------------------------------------------------------------------
    # Schema
    # ------------------------------------------------------------------

    def _init_db(self) -> None:
        with self._conn() as conn:
            conn.executescript("""
                CREATE TABLE IF NOT EXISTS articles (
                    id           INTEGER PRIMARY KEY AUTOINCREMENT,
                    title_hash   TEXT UNIQUE NOT NULL,
                    title        TEXT NOT NULL,
                    source       TEXT NOT NULL DEFAULT '',
                    url          TEXT NOT NULL DEFAULT '',
                    published_at TEXT NOT NULL,
                    collected_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS sentiments (
                    article_id   INTEGER PRIMARY KEY REFERENCES articles(id),
                    score        REAL NOT NULL,
                    confidence   REAL NOT NULL DEFAULT 1.0,
                    processed_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_articles_published
                    ON articles(published_at);
                CREATE INDEX IF NOT EXISTS idx_articles_hash
                    ON articles(title_hash);
            """)
        logger.info(f"SentimentStore initialised at {self.db_path}")

    # ------------------------------------------------------------------
    # Write operations
    # ------------------------------------------------------------------

    def insert_article(
        self,
        title: str,
        source: str,
        published_at: datetime,
        url: str = "",
    ) -> Optional[int]:
        """
        Inserts an article. Returns the row id, or None if already exists.
        Idempotent: duplicate titles are silently ignored.
        """
        h = _title_hash(title)
        now = datetime.now(timezone.utc).isoformat()
        pub = published_at.astimezone(timezone.utc).isoformat()

        with self._conn() as conn:
            try:
                cur = conn.execute(
                    """INSERT INTO articles
                       (title_hash, title, source, url, published_at, collected_at)
                       VALUES (?,?,?,?,?,?)""",
                    (h, title, source, url, pub, now),
                )
                return cur.lastrowid
            except sqlite3.IntegrityError:
                return None  # duplicate

    def mark_sentiment(
        self,
        article_id: int,
        score: float,
        confidence: float = 1.0,
    ) -> None:
        """Saves FinBERT result. score in [-1, +1]."""
        now = datetime.now(timezone.utc).isoformat()
        with self._conn() as conn:
            conn.execute(
                """INSERT OR REPLACE INTO sentiments
                   (article_id, score, confidence, processed_at)
                   VALUES (?,?,?,?)""",
                (article_id, float(score), float(confidence), now),
            )

    # ------------------------------------------------------------------
    # Read operations
    # ------------------------------------------------------------------

    def get_unprocessed(self, limit: int = 64) -> list[dict]:
        """Returns articles without a sentiment score yet."""
        with self._conn() as conn:
            rows = conn.execute(
                """SELECT a.id, a.title, a.source
                   FROM articles a
                   LEFT JOIN sentiments s ON s.article_id = a.id
                   WHERE s.article_id IS NULL
                   ORDER BY a.published_at DESC
                   LIMIT ?""",
                (limit,),
            ).fetchall()
        return [dict(r) for r in rows]

    def get_features(
        self,
        as_of: datetime,
        lookback_hours: float = 4.0,
        momentum_lag_hours: float = 4.0,
    ) -> SentimentWindow:
        """
        Computes 4 aggregated sentiment features for a time window ending at `as_of`.

        agg_nis        — decay-weighted sum of (score × source_weight)
        velocity       — articles per hour normalised to [0,1] (cap=20/h)
        momentum       — agg_nis(now) - agg_nis(now - momentum_lag)
        polarity_ratio — fraction of positive-scored articles

        Lookahead-safe: only articles with published_at < as_of are included.
        """
        window_start = as_of - timedelta(hours=lookback_hours)
        lag_start    = as_of - timedelta(hours=lookback_hours + momentum_lag_hours)
        lag_end      = as_of - timedelta(hours=momentum_lag_hours)

        current_nis  = self._compute_nis(as_of, window_start, as_of)
        lagged_nis   = self._compute_nis(as_of, lag_start, lag_end)
        velocity     = self._compute_velocity(window_start, as_of, lookback_hours)
        polarity     = self._compute_polarity(window_start, as_of)

        return SentimentWindow(
            agg_nis        = float(np.clip(current_nis, -3.0, 3.0)),
            velocity       = float(np.clip(velocity, 0.0, 1.0)),
            momentum       = float(np.clip(current_nis - lagged_nis, -3.0, 3.0)),
            polarity_ratio = float(polarity),
        )

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _compute_nis(
        self,
        reference_time: datetime,
        start: datetime,
        end: datetime,
    ) -> float:
        ref_iso   = reference_time.astimezone(timezone.utc).isoformat()
        start_iso = start.astimezone(timezone.utc).isoformat()
        end_iso   = end.astimezone(timezone.utc).isoformat()

        with self._conn() as conn:
            rows = conn.execute(
                """SELECT a.source, a.published_at, s.score, s.confidence
                   FROM articles a
                   JOIN sentiments s ON s.article_id = a.id
                   WHERE a.published_at >= ? AND a.published_at < ?
                   ORDER BY a.published_at DESC""",
                (start_iso, end_iso),
            ).fetchall()

        if not rows:
            return 0.0

        total = 0.0
        ref_dt = reference_time.astimezone(timezone.utc).replace(tzinfo=None)

        for row in rows:
            pub_dt  = datetime.fromisoformat(row["published_at"].replace("Z", "+00:00"))
            pub_dt  = pub_dt.replace(tzinfo=None)
            elapsed = max(0.0, (ref_dt - pub_dt).total_seconds() / 60.0)
            decay   = np.exp(-SENTIMENT_DECAY_LAMBDA * elapsed)
            weight  = _source_weight(row["source"])
            total  += row["score"] * row["confidence"] * decay * weight

        return total

    def _compute_velocity(
        self,
        start: datetime,
        end: datetime,
        hours: float,
    ) -> float:
        start_iso = start.astimezone(timezone.utc).isoformat()
        end_iso   = end.astimezone(timezone.utc).isoformat()

        with self._conn() as conn:
            count = conn.execute(
                """SELECT COUNT(*) FROM articles
                   WHERE published_at >= ? AND published_at < ?""",
                (start_iso, end_iso),
            ).fetchone()[0]

        articles_per_hour = count / max(hours, 1e-6)
        return articles_per_hour / 20.0  # 20 articles/hour = 1.0 (normalised)

    def _compute_polarity(self, start: datetime, end: datetime) -> float:
        start_iso = start.astimezone(timezone.utc).isoformat()
        end_iso   = end.astimezone(timezone.utc).isoformat()

        with self._conn() as conn:
            rows = conn.execute(
                """SELECT s.score
                   FROM articles a
                   JOIN sentiments s ON s.article_id = a.id
                   WHERE a.published_at >= ? AND a.published_at < ?""",
                (start_iso, end_iso),
            ).fetchall()

        if not rows:
            return 0.5  # neutral when no data

        scores = [r["score"] for r in rows]
        positive = sum(1 for s in scores if s > 0.1)
        return positive / len(scores)

    def article_count(self) -> int:
        with self._conn() as conn:
            return conn.execute("SELECT COUNT(*) FROM articles").fetchone()[0]

    def scored_count(self) -> int:
        with self._conn() as conn:
            return conn.execute("SELECT COUNT(*) FROM sentiments").fetchone()[0]
