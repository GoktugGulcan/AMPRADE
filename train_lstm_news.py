"""
train_lstm_news.py — Walk-forward training pipeline for NewsAugmentedLSTM.

Usage
-----
    python train_lstm_news.py

What it does
------------
1. Loads SOL/USDT 15m price history from data_cache/
2. Applies FeatureEngineer to produce 28+ technical features
3. Loads sentiment features from news_store.db (zero-pads if DB is empty)
4. Builds CombinedFeatureMatrix: (N, 12) — 8 price + 4 sentiment
5. Runs walk-forward cross-validation (5 folds)
6. Trains final model on the last expanding window
7. Saves model + scalers to saved_models/

Walk-Forward Logic
------------------
  Fold 1: Train [0 → 33%]   Test [33% → 44%]
  Fold 2: Train [0 → 44%]   Test [44% → 55%]
  Fold 3: Train [0 → 55%]   Test [55% → 66%]
  Fold 4: Train [0 → 66%]   Test [66% → 77%]
  Fold 5: Train [0 → 77%]   Test [77% → 88%]
  Final:  Train [0 → 88%]   (held-out 12% never touched)
"""

import sys
import json
import numpy as np
import pandas as pd
from datetime import datetime
from sklearn.metrics import classification_report, confusion_matrix
import torch

from config import (
    STARTING_BALANCE, LSTM_LOOKBACK, MIN_CANDLES_REQUIRED,
    LSTM_CONFIDENCE_THRESHOLD,
)
from data.price_loader import PriceLoader
from data.sentiment_store import SentimentStore
from utils.features import FeatureEngineer
from utils.sentiment_features import SentimentFeatureBuilder, SENTIMENT_COLS as SENTIMENT_FEATURE_COLS
from models.lstm_news_model import NewsAugmentedLSTMModel, PRICE_FEATURE_COLS, ALL_FEATURE_COLS
from utils.logger import get_logger

logger = get_logger("train_lstm_news", log_file="train_lstm_news.log")


# -----------------------------------------------------------------------
# Fold metrics
# -----------------------------------------------------------------------

def evaluate_fold(
    model: NewsAugmentedLSTMModel,
    test_df: pd.DataFrame,
    fold_idx: int,
) -> dict:
    """Runs inference on every row of test_df and reports classification metrics."""
    if len(test_df) < LSTM_LOOKBACK + 20:
        logger.warning(f"Fold {fold_idx}: test set too small ({len(test_df)} rows). Skipping.")
        return {}

    y_true, y_pred = [], []

    for i in range(LSTM_LOOKBACK, len(test_df) - 20):
        window = test_df.iloc[i - LSTM_LOOKBACK: i]
        probs  = model.predict(window)

        pred = int(np.argmax(probs))
        conf = probs[pred]

        if conf < LSTM_CONFIDENCE_THRESHOLD:
            pred = 0  # below confidence → flat

        # True label from next 20 candles using simple triple-barrier
        entry_price = float(test_df.iloc[i]["close"])
        atr         = float(test_df.iloc[i]["atr"])
        future      = test_df.iloc[i: i + 20]

        tp_long   = entry_price + 2 * atr
        sl_long   = entry_price - 1 * atr
        tp_short  = entry_price - 2 * atr
        sl_short  = entry_price + 1 * atr

        label = 0
        for _, bar in future.iterrows():
            if bar["low"] <= sl_long and bar["high"] >= tp_long:
                break
            if bar["high"] >= tp_long:
                label = 1; break
            if bar["low"] <= sl_long:
                break
            if bar["low"] <= tp_short:
                label = 2; break
            if bar["high"] >= sl_short:
                break

        y_true.append(label)
        y_pred.append(pred)

    if not y_true:
        return {}

    report = classification_report(
        y_true, y_pred,
        labels=[0, 1, 2],
        target_names=["Flat", "Long", "Short"],
        output_dict=True,
        zero_division=0,
    )

    logger.info(f"\nFold {fold_idx} results:\n" +
                classification_report(y_true, y_pred,
                                      labels=[0, 1, 2],
                                      target_names=["Flat", "Long", "Short"],
                                      zero_division=0))
    return report


# -----------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------

def main():
    logger.info("=" * 60)
    logger.info("  AMPRADE — NewsAugmentedLSTM Training Pipeline")
    logger.info("=" * 60)

    # ------------------------------------------------------------------
    # 1. Load price data
    # ------------------------------------------------------------------
    logger.info("Loading price data...")
    loader  = PriceLoader()
    df_raw  = loader.fetch_historical_data(limit=10_000, use_cache=True)

    if len(df_raw) < MIN_CANDLES_REQUIRED * 5:
        logger.error(f"Not enough price data ({len(df_raw)} rows). Aborting.")
        sys.exit(1)

    logger.info(f"Price data: {len(df_raw)} candles  {df_raw.index[0]} to {df_raw.index[-1]}")

    # ------------------------------------------------------------------
    # 2. Technical features
    # ------------------------------------------------------------------
    logger.info("Computing technical features...")
    engineer    = FeatureEngineer()
    df_featured = engineer.apply_features(df_raw)
    logger.info(f"After feature engineering: {len(df_featured)} rows")

    # Ensure required price feature columns are present
    missing_price = [c for c in PRICE_FEATURE_COLS if c not in df_featured.columns]
    if missing_price:
        logger.error(f"Missing price feature columns: {missing_price}")
        sys.exit(1)

    # ------------------------------------------------------------------
    # 3. Sentiment features
    # ------------------------------------------------------------------
    store   = SentimentStore()
    builder = SentimentFeatureBuilder(store)

    scored = store.scored_count()
    total  = store.article_count()
    logger.info(f"news_store.db: {total} articles, {scored} scored")

    if scored < 100:
        logger.warning(
            f"Only {scored} scored articles found. "
            f"Sentiment features will be mostly zero-padded. "
            f"Run collect_news_history.py for at least 4 weeks to collect real data."
        )

    logger.info("Building sentiment features (this may take a few minutes)...")
    df_sentiment = builder.build_for_index(df_featured.index)

    # ------------------------------------------------------------------
    # 4. Combined feature matrix
    # ------------------------------------------------------------------
    df_combined = pd.concat([df_featured, df_sentiment], axis=1)
    df_combined.dropna(subset=PRICE_FEATURE_COLS, inplace=True)
    df_combined[SENTIMENT_FEATURE_COLS] = df_combined[SENTIMENT_FEATURE_COLS].fillna(0.0)

    logger.info(f"Combined matrix: {len(df_combined)} rows × {len(ALL_FEATURE_COLS)} features")

    # ------------------------------------------------------------------
    # 5. Walk-forward folds
    # ------------------------------------------------------------------
    n         = len(df_combined)
    fold_defs = [
        (0, int(n * 0.33), int(n * 0.44)),
        (0, int(n * 0.44), int(n * 0.55)),
        (0, int(n * 0.55), int(n * 0.66)),
        (0, int(n * 0.66), int(n * 0.77)),
        (0, int(n * 0.77), int(n * 0.88)),
    ]

    fold_reports = []

    for fold_idx, (train_start, train_end, test_end) in enumerate(fold_defs, 1):
        train_df = df_combined.iloc[train_start: train_end]
        test_df  = df_combined.iloc[train_end:  test_end]

        logger.info(
            f"\nFold {fold_idx}/5 | "
            f"Train: {len(train_df)} rows | Test: {len(test_df)} rows"
        )

        fold_model = NewsAugmentedLSTMModel()

        try:
            val_split  = int(len(train_df) * 0.85)
            train_part = train_df.iloc[:val_split]
            val_part   = train_df.iloc[val_split:]

            fold_model.train(
                train_part,
                epochs=30,
                batch_size=64,
                learning_rate=0.001,
                val_df=val_part,
                patience=7,
            )
            report = evaluate_fold(fold_model, test_df, fold_idx)
            fold_reports.append(report)
        except Exception as e:
            logger.error(f"Fold {fold_idx} failed: {e}", exc_info=True)

    # ------------------------------------------------------------------
    # 6. Summary across folds
    # ------------------------------------------------------------------
    logger.info("\n" + "=" * 60)
    logger.info("  WALK-FORWARD SUMMARY")
    logger.info("=" * 60)

    for metric in ["precision", "recall", "f1-score"]:
        for cls in ["Long", "Short"]:
            values = [
                r[cls][metric] for r in fold_reports
                if r and cls in r
            ]
            if values:
                logger.info(
                    f"  {cls} {metric}: "
                    f"mean={np.mean(values):.3f}  std={np.std(values):.3f}"
                )

    # ------------------------------------------------------------------
    # 7. Final model — train on first 88%, hold out last 12%
    # ------------------------------------------------------------------
    logger.info("\nTraining final model on 88% of data...")
    final_train = df_combined.iloc[: int(n * 0.88)]
    val_split   = int(len(final_train) * 0.9)

    final_model = NewsAugmentedLSTMModel()
    final_model.train(
        final_train.iloc[:val_split],
        epochs=50,
        batch_size=64,
        learning_rate=0.001,
        val_df=final_train.iloc[val_split:],
        patience=10,
    )

    logger.info("Final model saved to saved_models/lstm_news.pth")
    logger.info("Training complete.")

    # Save training metadata
    meta = {
        "trained_at":    datetime.utcnow().isoformat(),
        "n_rows":        n,
        "scored_articles": scored,
        "folds":         len(fold_reports),
        "price_features": PRICE_FEATURE_COLS,
        "sentiment_features": SENTIMENT_FEATURE_COLS,
    }
    import os
    with open(os.path.join("saved_models", "lstm_news_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)


if __name__ == "__main__":
    main()
