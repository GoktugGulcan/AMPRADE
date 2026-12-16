"""
SentimentProcessor — Batched FinBERT inference pipeline with SQLite cache.

Design decisions
----------------
- Processes articles in batches (GPU: 32, CPU: 8) to amortise model load cost.
- Cache is write-through: scores are immediately persisted to SentimentStore
  so a crash mid-batch does not lose work.
- Runs as an async background task; CPU-bound inference is offloaded to a
  thread pool executor so it does not block the event loop.
- If FinBERT fails to load (no transformers / no memory), the processor
  falls back to a lexicon-based scorer so the pipeline never fully stalls.
"""

import asyncio
from concurrent.futures import ThreadPoolExecutor
from typing import Optional

import torch

from data.sentiment_store import SentimentStore
from utils.logger import get_logger

logger = get_logger("sentiment_processor")

# How many unscored articles to pull per processing cycle
_BATCH_SIZE_GPU = 32
_BATCH_SIZE_CPU = 8

# ProsusAI/finbert label mapping
_LABEL_MAP = {0: 1.0, 1: -1.0, 2: 0.0}   # Positive, Negative, Neutral

# Simple fallback lexicon (used only when FinBERT unavailable)
_BULLISH_WORDS = {
    "surge", "rally", "gain", "jump", "soar", "high", "record", "bullish",
    "upgrade", "buy", "accumulate", "moon", "launch", "partnership",
    "approval", "adoption", "boost", "support", "recover",
}
_BEARISH_WORDS = {
    "crash", "drop", "fall", "plunge", "ban", "hack", "sell", "bearish",
    "warning", "risk", "fear", "decline", "concern", "loss", "low",
    "exploit", "fraud", "dump", "liquidation",
}


def _lexicon_score(title: str) -> float:
    words = set(title.lower().split())
    bull = len(words & _BULLISH_WORDS)
    bear = len(words & _BEARISH_WORDS)
    if bull + bear == 0:
        return 0.0
    return (bull - bear) / (bull + bear)


class SentimentProcessor:
    """
    Wraps FinBERT and provides a `process_pending()` coroutine that
    scores all unprocessed articles in SentimentStore.
    """

    def __init__(self, store: Optional[SentimentStore] = None):
        self.store    = store or SentimentStore()
        self.running  = False
        self._model   = None
        self._tokenizer = None
        self._device  = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._use_finbert = False
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="finbert")

        self._try_load_finbert()

    # ------------------------------------------------------------------
    # Model loading
    # ------------------------------------------------------------------

    def _try_load_finbert(self) -> None:
        try:
            from transformers import AutoTokenizer, AutoModelForSequenceClassification
            logger.info("Loading FinBERT… (first run may download ~400 MB)")
            self._tokenizer = AutoTokenizer.from_pretrained("ProsusAI/finbert")
            self._model = (
                AutoModelForSequenceClassification
                .from_pretrained("ProsusAI/finbert")
                .to(self._device)
                .eval()
            )
            self._use_finbert = True
            logger.info(f"FinBERT loaded on {self._device}")
        except Exception as e:
            logger.warning(
                f"FinBERT unavailable ({e}). "
                f"Using lexicon fallback. Install transformers to enable FinBERT."
            )
            self._use_finbert = False

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------

    def _score_batch_finbert(self, titles: list[str]) -> list[tuple[float, float]]:
        """
        Returns list of (score, confidence) for each title.
        score in [-1, +1], confidence in [0, 1].
        """
        inputs = self._tokenizer(
            titles,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=128,
        ).to(self._device)

        with torch.no_grad():
            logits = self._model(**inputs).logits
            probs  = torch.softmax(logits, dim=-1).cpu()

        results = []
        for p in probs:
            pred_class  = int(p.argmax().item())
            score       = _LABEL_MAP[pred_class]
            confidence  = float(p[pred_class].item())
            results.append((score, confidence))
        return results

    def _score_batch_lexicon(self, titles: list[str]) -> list[tuple[float, float]]:
        return [(_lexicon_score(t), 0.5) for t in titles]

    def _score_batch(self, titles: list[str]) -> list[tuple[float, float]]:
        if self._use_finbert:
            return self._score_batch_finbert(titles)
        return self._score_batch_lexicon(titles)

    # ------------------------------------------------------------------
    # Processing cycle
    # ------------------------------------------------------------------

    def process_pending_sync(self) -> int:
        """
        Scores all unprocessed articles. Runs synchronously.
        Returns the number of articles scored in this call.
        """
        batch_size = _BATCH_SIZE_GPU if self._device.type == "cuda" else _BATCH_SIZE_CPU
        scored_total = 0

        while True:
            batch = self.store.get_unprocessed(limit=batch_size)
            if not batch:
                break

            titles    = [item["title"] for item in batch]
            ids       = [item["id"]    for item in batch]
            results   = self._score_batch(titles)

            for article_id, (score, confidence) in zip(ids, results):
                self.store.mark_sentiment(article_id, score, confidence)

            scored_total += len(batch)

        return scored_total

    async def process_pending(self) -> int:
        """Async wrapper — offloads CPU-bound inference to thread pool."""
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(
            self._executor, self.process_pending_sync
        )

    # ------------------------------------------------------------------
    # Continuous loop
    # ------------------------------------------------------------------

    async def run(self) -> None:
        """Background task: scores new articles every 60 seconds."""
        self.running = True
        logger.info("SentimentProcessor started.")

        while self.running:
            try:
                n = await self.process_pending()
                if n > 0:
                    logger.info(
                        f"Scored {n} articles | "
                        f"DB total scored: {self.store.scored_count()}"
                    )
            except Exception as e:
                logger.error(f"Sentiment processing error: {e}")

            await asyncio.sleep(60)

    def stop(self) -> None:
        self.running = False
        self._executor.shutdown(wait=False)
