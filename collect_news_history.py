"""
collect_news_history.py — Runs NewsCollector + SentimentProcessor continuously.

This script must run for at least 4 weeks before training NewsAugmentedLSTM
with meaningful sentiment data. Start it now and leave it running.

Progress is printed every cycle so you can monitor accumulation.

Usage
-----
    python collect_news_history.py
"""

import asyncio
from data.news_collector import NewsCollector
from data.sentiment_processor import SentimentProcessor
from data.sentiment_store import SentimentStore
from utils.logger import get_logger

logger = get_logger("collect_news_history", log_file="collect_news.log")


async def main():
    store     = SentimentStore()
    collector = NewsCollector(store)
    processor = SentimentProcessor(store)

    logger.info("Starting news collection and sentiment scoring.")
    logger.info(f"DB stats: {store.article_count()} articles, {store.scored_count()} scored")
    logger.info("Leave this running continuously. Re-run after restart to resume.")

    await asyncio.gather(
        collector.run(),
        processor.run(),
    )


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        logger.info("Collection stopped by user.")
