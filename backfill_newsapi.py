"""
backfill_newsapi.py — One-time backfill of 30 days of crypto news via NewsAPI.

Usage
-----
    python backfill_newsapi.py

What it does
------------
1. Queries NewsAPI for the last 30 days of crypto headlines
2. Inserts articles into SentimentStore (deduplication handled automatically)
3. Runs FinBERT sentiment scoring on all new articles
4. After completion, run train_lstm_news.py to retrain with real sentiment data

NewsAPI free tier: 100 req/day, 30-day lookback, 100 articles/page.
Strategy: 4 keyword groups × up to 7 pages each = ~28 requests total.
"""

import asyncio
import os
import time
from datetime import datetime, timezone, timedelta

import requests

from config import NEWS_API_KEY
from data.sentiment_store import SentimentStore
from data.sentiment_processor import SentimentProcessor
from utils.logger import get_logger

logger = get_logger("newsapi_backfill")

_NEWSAPI_URL = "https://newsapi.org/v2/everything"

# Keyword groups — broad enough to get volume, specific enough to be relevant
_QUERIES = [
    "Solana OR SOL crypto",
    "Bitcoin OR BTC price",
    "Ethereum OR ETH crypto",
    "crypto market sentiment",
]

# Source credibility weights reused from config
_SOURCE_WEIGHTS = {
    "coindesk.com":        1.0,
    "cointelegraph.com":   0.9,
    "decrypt.co":          0.85,
    "theblock.co":         0.85,
    "cryptoslate.com":     0.75,
    "ambcrypto.com":       0.70,
    "reuters.com":         0.95,
    "bloomberg.com":       0.95,
    "ft.com":              0.90,
    "wsj.com":             0.90,
    "default":             0.60,
}


def _extract_domain(url: str) -> str:
    try:
        from urllib.parse import urlparse
        return urlparse(url).netloc.replace("www.", "")
    except Exception:
        return "newsapi.org"


def _fetch_page(query: str, from_dt: datetime, to_dt: datetime, page: int) -> dict:
    params = {
        "apiKey":   NEWS_API_KEY,
        "q":        query,
        "language": "en",
        "sortBy":   "publishedAt",
        "pageSize": 100,
        "page":     page,
        "from":     from_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "to":       to_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    resp = requests.get(_NEWSAPI_URL, params=params, timeout=15)
    resp.raise_for_status()
    return resp.json()


def backfill(days: int = 29) -> int:
    """
    Fetches up to `days` days of articles and inserts into SentimentStore.
    Returns total new articles inserted.
    """
    if not NEWS_API_KEY:
        logger.error("NEWS_API_KEY not set in .env — aborting.")
        return 0

    store   = SentimentStore()
    now_utc = datetime.now(timezone.utc)
    from_dt = now_utc - timedelta(days=days)

    total_inserted = 0
    total_requests = 0

    for query in _QUERIES:
        logger.info(f"Query: '{query}'  ({from_dt.date()} to {now_utc.date()})")
        page = 1

        while True:
            try:
                data = _fetch_page(query, from_dt, now_utc, page)
                total_requests += 1
            except requests.HTTPError as e:
                logger.error(f"HTTP error on page {page}: {e}")
                break
            except Exception as e:
                logger.error(f"Request error: {e}")
                break

            status   = data.get("status")
            articles = data.get("articles", [])

            if status != "ok" or not articles:
                break

            inserted_this_page = 0
            for art in articles:
                title = (art.get("title") or "").strip()
                url   = art.get("url", "")
                src   = _extract_domain(url) or art.get("source", {}).get("name", "newsapi.org")

                raw_pub = art.get("publishedAt", "")
                try:
                    pub = datetime.fromisoformat(raw_pub.replace("Z", "+00:00"))
                except Exception:
                    pub = now_utc

                if not title or title == "[Removed]":
                    continue

                row_id = store.insert_article(title, src, pub, url)
                if row_id is not None:
                    inserted_this_page += 1
                    total_inserted += 1

            logger.info(
                f"  Page {page}: {len(articles)} articles fetched, "
                f"{inserted_this_page} new  (total so far: {total_inserted})"
            )

            # NewsAPI free tier: only 100 results per query regardless of pages
            total_results = data.get("totalResults", 0)
            if page * 100 >= min(total_results, 100):
                break

            page += 1
            time.sleep(0.5)  # polite rate limiting

        logger.info(f"  Subtotal after '{query}': {total_inserted} articles in DB")
        time.sleep(1.0)  # between queries

    logger.info(
        f"\nBackfill complete. "
        f"Total new articles: {total_inserted} | API requests used: {total_requests}"
    )
    logger.info(f"DB stats: {store.article_count()} articles, {store.scored_count()} scored")
    return total_inserted


async def score_all():
    """Scores all unprocessed articles with FinBERT."""
    store     = SentimentStore()
    processor = SentimentProcessor(store)
    unscored  = len(store.get_unprocessed())
    if unscored == 0:
        logger.info("No unscored articles — nothing to process.")
        return
    logger.info(f"Scoring {unscored} articles with FinBERT...")
    await processor.process_pending()
    logger.info(
        f"Scoring complete. "
        f"DB stats: {store.article_count()} articles, {store.scored_count()} scored"
    )


if __name__ == "__main__":
    inserted = backfill(days=29)
    if inserted > 0:
        logger.info("Running FinBERT scoring on new articles...")
        asyncio.run(score_all())
    else:
        logger.info("No new articles to score.")

    logger.info(
        "\nNext step: python train_lstm_news.py\n"
        "This will train the LSTM on real price + sentiment data."
    )
