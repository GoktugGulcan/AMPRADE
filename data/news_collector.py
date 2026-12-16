"""
NewsCollector — Async, multi-source crypto news fetcher.

Sources
-------
1. CryptoPanic REST API  (requires CRYPTOPANIC_API_KEY env var)
2. RSS feeds             (CoinDesk, Cointelegraph, Decrypt — no key needed)

Design decisions
----------------
- Every source runs in its own async task so one slow source
  does not block the others.
- Deduplication is delegated to SentimentStore (title_hash UNIQUE).
- Rate-limiting is per-source via per-source sleep intervals.
- If a source fails, it logs the error and retries after backoff;
  it never crashes the whole collector.
"""

import asyncio
import os
from datetime import datetime, timezone, timedelta
from typing import Optional
import xml.etree.ElementTree as ET

import aiohttp

from config import (
    CRYPTOPANIC_RATE_LIMIT_DELAY,
    NEWS_POLL_INTERVAL_SEC,
    RSS_FEEDS,
)
from data.sentiment_store import SentimentStore
from utils.logger import get_logger

logger = get_logger("news_collector")

_CRYPTOPANIC_URL = "https://cryptopanic.com/api/v1/posts/"
_KEYWORDS = ["SOL", "Solana", "BTC", "Bitcoin", "crypto", "ETH", "Ethereum"]


def _is_relevant(title: str) -> bool:
    """Rough relevance filter to avoid storing every unrelated article."""
    title_lower = title.lower()
    return any(kw.lower() in title_lower for kw in _KEYWORDS)


def _parse_rss_date(date_str: str) -> datetime:
    """Parse RFC-2822 dates from RSS feeds into UTC datetime."""
    import email.utils
    try:
        ts = email.utils.parsedate_to_datetime(date_str)
        return ts.astimezone(timezone.utc)
    except Exception:
        return datetime.now(timezone.utc)


class NewsCollector:
    """
    Async news collector. Call `run()` to start continuous polling,
    or `collect_once()` for a single fetch cycle (useful in tests).
    """

    def __init__(self, store: Optional[SentimentStore] = None):
        self.store = store or SentimentStore()
        self.running = False
        # Vault-first via config; falls back to env if config not initialised.
        try:
            import config as _cfg
            self._cryptopanic_key = _cfg.CRYPTOPANIC_API_KEY or os.getenv("CRYPTOPANIC_API_KEY", "")
        except Exception:
            self._cryptopanic_key = os.getenv("CRYPTOPANIC_API_KEY", "")

    # ------------------------------------------------------------------
    # CryptoPanic
    # ------------------------------------------------------------------

    async def _fetch_cryptopanic(self, session: aiohttp.ClientSession) -> int:
        """
        Fetches the latest page of CryptoPanic posts.
        Returns the number of new (non-duplicate) articles inserted.
        """
        if not self._cryptopanic_key:
            return 0

        params = {
            "auth_token": self._cryptopanic_key,
            "kind":       "news",
            "filter":     "hot",
            "public":     "true",
        }

        try:
            async with session.get(
                _CRYPTOPANIC_URL, params=params, timeout=aiohttp.ClientTimeout(total=15)
            ) as resp:
                if resp.status != 200:
                    logger.warning(f"CryptoPanic returned HTTP {resp.status}")
                    return 0
                data = await resp.json()
        except Exception as e:
            logger.error(f"CryptoPanic fetch error: {e}")
            return 0

        inserted = 0
        for item in data.get("results", []):
            title = item.get("title", "").strip()
            if not title or not _is_relevant(title):
                continue

            source = item.get("source", {}).get("domain", "cryptopanic.com")
            url    = item.get("url", "")

            # CryptoPanic uses ISO-8601
            try:
                pub = datetime.fromisoformat(
                    item["created_at"].replace("Z", "+00:00")
                )
            except Exception:
                pub = datetime.now(timezone.utc)

            row_id = self.store.insert_article(title, source, pub, url)
            if row_id is not None:
                inserted += 1

        return inserted

    # ------------------------------------------------------------------
    # RSS feeds
    # ------------------------------------------------------------------

    async def _fetch_rss(self, session: aiohttp.ClientSession, feed_url: str) -> int:
        """Fetches and parses a single RSS feed. Returns new articles inserted."""
        try:
            async with session.get(
                feed_url, timeout=aiohttp.ClientTimeout(total=20)
            ) as resp:
                if resp.status != 200:
                    return 0
                text = await resp.text()
        except Exception as e:
            logger.error(f"RSS fetch error ({feed_url}): {e}")
            return 0

        try:
            root = ET.fromstring(text)
        except ET.ParseError as e:
            logger.error(f"RSS parse error ({feed_url}): {e}")
            return 0

        # Extract domain for source weight lookup
        from urllib.parse import urlparse
        source = urlparse(feed_url).netloc.replace("www.", "")

        inserted = 0
        ns = {"atom": "http://www.w3.org/2005/Atom"}

        # Handle both RSS 2.0 and Atom formats
        items = root.findall(".//item") or root.findall(".//atom:entry", ns)

        for item in items:
            # Title
            title_el = item.find("title") or item.find("atom:title", ns)
            if title_el is None or not title_el.text:
                continue
            title = title_el.text.strip()

            if not _is_relevant(title):
                continue

            # Date
            date_el = (
                item.find("pubDate")
                or item.find("dc:date", {"dc": "http://purl.org/dc/elements/1.1/"})
                or item.find("atom:published", ns)
                or item.find("atom:updated", ns)
            )
            if date_el is not None and date_el.text:
                pub = _parse_rss_date(date_el.text)
            else:
                pub = datetime.now(timezone.utc)

            # URL
            link_el = item.find("link") or item.find("atom:link", ns)
            url = ""
            if link_el is not None:
                url = link_el.text or link_el.get("href", "")

            row_id = self.store.insert_article(title, source, pub, url)
            if row_id is not None:
                inserted += 1

        return inserted

    # ------------------------------------------------------------------
    # Single collection cycle
    # ------------------------------------------------------------------

    async def collect_once(self) -> dict[str, int]:
        """
        Performs one round of fetching from all sources.
        Returns a dict mapping source name → new articles inserted.
        """
        results: dict[str, int] = {}

        async with aiohttp.ClientSession() as session:
            # CryptoPanic (only if key is present)
            if self._cryptopanic_key:
                count = await self._fetch_cryptopanic(session)
                results["cryptopanic"] = count
                if count > 0:
                    logger.info(f"[CryptoPanic] {count} new articles")
                await asyncio.sleep(CRYPTOPANIC_RATE_LIMIT_DELAY)

            # RSS feeds — run concurrently
            tasks = {
                feed: asyncio.create_task(self._fetch_rss(session, feed))
                for feed in RSS_FEEDS
            }
            for feed, task in tasks.items():
                try:
                    count = await task
                    results[feed] = count
                    if count > 0:
                        logger.info(f"[RSS:{feed}] {count} new articles")
                except Exception as e:
                    logger.error(f"RSS task error ({feed}): {e}")
                    results[feed] = 0

        total = sum(results.values())
        if total > 0:
            logger.info(
                f"Collection cycle complete: {total} new articles | "
                f"DB total: {self.store.article_count()}"
            )
        return results

    # ------------------------------------------------------------------
    # Continuous loop
    # ------------------------------------------------------------------

    async def run(self) -> None:
        """Continuously polls all sources. Designed to run as an asyncio task."""
        self.running = True
        logger.info(
            f"NewsCollector started. "
            f"CryptoPanic={'enabled' if self._cryptopanic_key else 'disabled (no key)'} | "
            f"RSS feeds: {len(RSS_FEEDS)}"
        )

        while self.running:
            try:
                await self.collect_once()
            except Exception as e:
                logger.error(f"Collection cycle error: {e}")

            await asyncio.sleep(NEWS_POLL_INTERVAL_SEC)

    def stop(self) -> None:
        self.running = False
