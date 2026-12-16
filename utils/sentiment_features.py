"""
SentimentFeatureBuilder — Aligns sentiment store data to a price DataFrame index.

For each candle timestamp in the index, computes 4 features:
  agg_nis        — decay-weighted NIS score  (float, typically [-2, 2])
  velocity       — normalised articles/hour   (float, [0, 1])
  momentum       — NIS delta vs 4 h ago       (float, typically [-2, 2])
  polarity_ratio — fraction positive articles (float, [0, 1])

Lookahead safety
----------------
All queries use `published_at < candle_timestamp` so future news is
never visible during training or backtest.

Zero-padding
------------
When no news exists for a window the features are:
  agg_nis=0, velocity=0, momentum=0, polarity_ratio=0.5
This encodes "no information" rather than "neutral opinion", which is
what the model should learn to ignore.
"""

import pandas as pd
import numpy as np
from datetime import timezone
from typing import Optional

from data.sentiment_store import SentimentStore
from config import SENTIMENT_LOOKBACK_HOURS
from utils.logger import get_logger

logger = get_logger("sentiment_features")

SENTIMENT_COLS = ["agg_nis", "velocity", "momentum", "polarity_ratio"]

_ZERO_ROW: dict = {
    "agg_nis":        0.0,
    "velocity":       0.0,
    "momentum":       0.0,
    "polarity_ratio": 0.5,
}


class SentimentFeatureBuilder:
    """
    Builds a DataFrame of sentiment features aligned to a price index.

    Usage (training / backtest)
    ---------------------------
    builder = SentimentFeatureBuilder(store)
    sent_df = builder.build_for_index(featured_df.index)
    combined = pd.concat([featured_df, sent_df], axis=1)

    Usage (real-time)
    -----------------
    sent_features = builder.get_latest(as_of=datetime.now(timezone.utc))
    # returns a dict with the 4 keys
    """

    def __init__(
        self,
        store: Optional[SentimentStore] = None,
        lookback_hours: float = SENTIMENT_LOOKBACK_HOURS,
    ):
        self.store = store or SentimentStore()
        self.lookback_hours = lookback_hours

    # ------------------------------------------------------------------
    # Batch (training / backtest)
    # ------------------------------------------------------------------

    def build_for_index(self, index: pd.DatetimeIndex) -> pd.DataFrame:
        """
        Returns a DataFrame with SENTIMENT_COLS, same index as `index`.
        This may be slow for very large indices — use only during training,
        not real-time inference.
        """
        rows = []
        total = len(index)
        logged_pct = 0

        for i, ts in enumerate(index):
            pct = int(i / total * 100)
            if pct >= logged_pct + 10:
                logger.info(f"Building sentiment features: {pct}%")
                logged_pct = pct

            as_of = ts.to_pydatetime()
            if as_of.tzinfo is None:
                as_of = as_of.replace(tzinfo=timezone.utc)

            window = self.store.get_features(
                as_of=as_of,
                lookback_hours=self.lookback_hours,
            )
            rows.append({
                "agg_nis":        window.agg_nis,
                "velocity":       window.velocity,
                "momentum":       window.momentum,
                "polarity_ratio": window.polarity_ratio,
            })

        df = pd.DataFrame(rows, index=index)

        scored = df["agg_nis"].abs().gt(0).sum()
        logger.info(
            f"Sentiment features built: {len(df)} rows | "
            f"{scored} rows with non-zero NIS ({scored/len(df)*100:.1f}%)"
        )
        return df

    # ------------------------------------------------------------------
    # Real-time (single candle)
    # ------------------------------------------------------------------

    def get_latest(self, as_of=None) -> dict:
        """
        Returns the 4 sentiment features for the current moment.
        Safe to call every 15 minutes in the live inference loop.
        """
        from datetime import datetime
        if as_of is None:
            as_of = datetime.now(timezone.utc)
        elif as_of.tzinfo is None:
            as_of = as_of.replace(tzinfo=timezone.utc)

        window = self.store.get_features(
            as_of=as_of,
            lookback_hours=self.lookback_hours,
        )
        return {
            "agg_nis":        window.agg_nis,
            "velocity":       window.velocity,
            "momentum":       window.momentum,
            "polarity_ratio": window.polarity_ratio,
        }

    # ------------------------------------------------------------------
    # Normalisation helpers (for scaler-free feature checks)
    # ------------------------------------------------------------------

    @staticmethod
    def clip_features(features: dict) -> dict:
        """Clips raw features to safe numeric ranges before model input."""
        return {
            "agg_nis":        float(np.clip(features.get("agg_nis", 0.0),        -3.0,  3.0)),
            "velocity":       float(np.clip(features.get("velocity", 0.0),         0.0,  1.0)),
            "momentum":       float(np.clip(features.get("momentum", 0.0),        -3.0,  3.0)),
            "polarity_ratio": float(np.clip(features.get("polarity_ratio", 0.5),   0.0,  1.0)),
        }
