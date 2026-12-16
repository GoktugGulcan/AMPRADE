# Matches news sentiment to candles, only uses news from before each candle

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
    def __init__(
        self,
        store: Optional[SentimentStore] = None,
        lookback_hours: float = SENTIMENT_LOOKBACK_HOURS,
    ):
        self.store = store or SentimentStore()
        self.lookback_hours = lookback_hours

    # slow on big indexes, use for training only
    def build_for_index(self, index: pd.DatetimeIndex) -> pd.DataFrame:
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

    def get_latest(self, as_of=None) -> dict:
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

    @staticmethod
    def clip_features(features: dict) -> dict:
        return {
            "agg_nis":        float(np.clip(features.get("agg_nis", 0.0),        -3.0,  3.0)),
            "velocity":       float(np.clip(features.get("velocity", 0.0),         0.0,  1.0)),
            "momentum":       float(np.clip(features.get("momentum", 0.0),        -3.0,  3.0)),
            "polarity_ratio": float(np.clip(features.get("polarity_ratio", 0.5),   0.0,  1.0)),
        }
