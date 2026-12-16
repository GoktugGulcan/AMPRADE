# Generates signals from the LSTM model every 15 minutes

import asyncio
import numpy as np
import pandas as pd
from datetime import datetime, timezone

from config import (
    PRIMARY_ASSET, TF_SIGNAL, LSTM_LOOKBACK, MIN_CANDLES_REQUIRED,
    LSTM_CONFIDENCE_THRESHOLD, LSTM_ENABLED, LSTM_MIN_ARTICLES,
)
from data.sentiment_store import SentimentStore
from engines.state_controller import state_controller
from utils.features import FeatureEngineer
from utils.sentiment_features import SentimentFeatureBuilder, SENTIMENT_COLS as SENTIMENT_FEATURE_COLS
from models.lstm_news_model import NewsAugmentedLSTMModel, PRICE_FEATURE_COLS
from strategy.exhaustion_strategy import ExhaustionStrategy
from utils.logger import get_logger

logger = get_logger("lstm_engine")

CONSENSUS_BOOST = 1.3  # bigger size when both signals agree
_SIGNAL_INTERVAL = 15 * 60


class LSTMEngine:
    def __init__(
        self,
        market_engine,
        portfolio_engine,
        execution_queue: asyncio.Queue,
        risk_engine,
    ):
        self.market_engine    = market_engine
        self.portfolio_engine = portfolio_engine
        self.execution_queue  = execution_queue
        self.risk_engine      = risk_engine
        self.running          = False
        self._sent_store     = SentimentStore()

        self._model          = NewsAugmentedLSTMModel()
        self._model_loaded   = False
        self._feature_eng    = FeatureEngineer()
        self._exhaustion     = ExhaustionStrategy()
        self._sent_builder   = SentimentFeatureBuilder()

        self._try_load_model()

    def _try_load_model(self) -> None:
        try:
            self._model.load()
            self._model_loaded = True
            logger.info("NewsAugmentedLSTM loaded successfully.")
        except FileNotFoundError:
            logger.warning(
                "lstm_news.pth not found. "
                "Run train_lstm_news.py after collecting 4+ weeks of news. "
                "LSTMEngine will remain idle until model is available."
            )

    async def _build_combined_df(self) -> pd.DataFrame | None:
        # extra rows because the features drop some NaNs
        df_raw = self.market_engine.get_ohlcv_dataframe(PRIMARY_ASSET, TF_SIGNAL)

        if len(df_raw) < MIN_CANDLES_REQUIRED:
            logger.info(
                f"[LSTM] Buffer too small ({len(df_raw)} rows, "
                f"need {MIN_CANDLES_REQUIRED}). Waiting..."
            )
            return None

        try:
            df_feat = self._feature_eng.apply_features(df_raw)
        except Exception as e:
            logger.error(f"[LSTM] Feature engineering failed: {e}")
            return None

        if len(df_feat) < LSTM_LOOKBACK:
            logger.warning(
                f"[LSTM] After feature engineering only {len(df_feat)} rows remain "
                f"(need {LSTM_LOOKBACK}). Raw buffer: {len(df_raw)}."
            )
            return None

        logger.info(f"[LSTM] DataFrame ready: {len(df_feat)} rows. Running inference...")

        as_of = datetime.now(timezone.utc)
        sent  = self._sent_builder.get_latest(as_of=as_of)
        sent  = SentimentFeatureBuilder.clip_features(sent)

        # live mode only has the current value
        for col in SENTIMENT_FEATURE_COLS:
            df_feat[col] = sent[col]

        required = PRICE_FEATURE_COLS + SENTIMENT_FEATURE_COLS
        missing  = [c for c in required if c not in df_feat.columns]
        if missing:
            logger.error(f"[LSTM] Missing columns for inference: {missing}")
            return None

        return df_feat

    async def _generate_signal(self) -> dict | None:
        df = await self._build_combined_df()
        if df is None:
            return None

        probs      = self._model.predict(df)
        p_flat, p_long, p_short = probs

        best_dir = "long" if p_long >= p_short else "short"
        best_prob = p_long if best_dir == "long" else p_short

        if best_prob < LSTM_CONFIDENCE_THRESHOLD:
            logger.info(
                f"[LSTM] P_long={p_long:.3f}  P_short={p_short:.3f}  "
                f"P_flat={p_flat:.3f} — below threshold {LSTM_CONFIDENCE_THRESHOLD}"
            )
            return None

        last_bar    = df.iloc[-1]
        price       = float(last_bar["close"])
        atr         = float(last_bar.get("atr", price * 0.02))
        sl_dist     = atr * 1.0
        tp_dist     = atr * 2.0

        if best_dir == "long":
            tp = price + tp_dist
            sl = price - sl_dist
        else:
            tp = price - tp_dist
            sl = price + sl_dist

        size_mult = 1.0
        try:
            exhaustion_sig = self._exhaustion.generate_signal(df)
            if exhaustion_sig["action"] == best_dir:
                size_mult = CONSENSUS_BOOST
                logger.info(
                    f"[LSTM] Consensus with ExhaustionStrategy ({best_dir.upper()})! "
                    f"Size boost ×{CONSENSUS_BOOST}"
                )
        except Exception:
            pass

        logger.info(
            f"[LSTM] Signal: {best_dir.upper()} | "
            f"P={best_prob:.3f} | Price={price:.4f} | "
            f"TP={tp:.4f} SL={sl:.4f} | SizeMult={size_mult}"
        )

        return {
            "action":     best_dir,
            "confidence": best_prob,
            "tp":         tp,
            "sl":         sl,
            "ml_prob":    best_prob,
            "size_mult":  size_mult,
            "price":      price,
            "atr":        atr,
        }

    async def run(self) -> None:
        self.running = True

        await self._publish_readiness()

        if not LSTM_ENABLED:
            logger.warning(
                "LSTMEngine is DISABLED via config.LSTM_ENABLED. "
                "Falling back to rule-based ExhaustionStrategy. "
                f"Re-enable after collecting >= {LSTM_MIN_ARTICLES} articles."
            )
            while self.running:
                await asyncio.sleep(_SIGNAL_INTERVAL)
                await self._publish_readiness()
            return

        logger.info("LSTMEngine started.")

        while self.running:
            await asyncio.sleep(_SIGNAL_INTERVAL)
            await self._publish_readiness()

            # not enough news yet, don't trade on noise
            try:
                article_count = self._sent_store.article_count()
            except Exception:
                article_count = 0
            if article_count < LSTM_MIN_ARTICLES:
                logger.info(
                    f"[LSTM] WAITING_FOR_NEWS: {article_count}/{LSTM_MIN_ARTICLES} "
                    f"articles. Falling through to rule-based fallback this bar."
                )
                continue

            if not self._model_loaded:
                # training may have finished since the last check
                self._try_load_model()
                if not self._model_loaded:
                    continue

            try:
                state_check = await state_controller.check_execution_allowed()
                if not state_check["allowed"]:
                    logger.info(
                        f"[LSTM] Execution blocked: {state_check['reason']}"
                    )
                    continue

                signal = await self._generate_signal()
                if signal is None:
                    continue

                entry_ok = await self.portfolio_engine.approve_entry(PRIMARY_ASSET)
                if not entry_ok:
                    logger.info("[LSTM] Entry denied by portfolio limits.")
                    continue

                ml_eval = {
                    "size_multiplier": signal["size_mult"],
                    "confidence":      signal["confidence"],
                    "ml_prob":         signal["ml_prob"],
                }
                market_data = {"close": signal["price"], "atr": signal["atr"]}

                size = await self.portfolio_engine.calculate_capital_efficient_size(
                    ml_eval, market_data
                )

                if size <= 0:
                    logger.warning("[LSTM] Calculated size is zero. Skipping.")
                    continue

                action_str = "BUY" if signal["action"] == "long" else "SELL"
                order = {
                    "asset":    PRIMARY_ASSET,
                    "action":   action_str,
                    "size":     size,
                    "price":    signal["price"],
                    "is_maker": False,
                    "ml_prob":  signal["ml_prob"],
                    "tp":       signal["tp"],
                    "sl":       signal["sl"],
                }

                try:
                    self.execution_queue.put_nowait(order)
                    logger.info(
                        f"[LSTM] Order queued: {action_str} {size:.4f} "
                        f"{PRIMARY_ASSET} @ {signal['price']:.4f}"
                    )
                except asyncio.QueueFull:
                    logger.warning("[LSTM] Execution queue full. Order dropped.")

            except Exception as e:
                logger.error(f"[LSTM] Signal loop error: {e}", exc_info=True)

    def stop(self) -> None:
        self.running = False

    async def _publish_readiness(self) -> None:
        try:
            article_count = self._sent_store.article_count()
        except Exception:
            article_count = 0

        if not LSTM_ENABLED:
            status = "DISABLED"
        elif article_count < LSTM_MIN_ARTICLES:
            status = "WAITING_FOR_NEWS"
        elif not self._model_loaded:
            status = "MODEL_NOT_TRAINED"
        else:
            status = "READY"

        progress = min(1.0, article_count / max(LSTM_MIN_ARTICLES, 1))
        await state_controller.update_state(
            "lstm_readiness",
            {
                "status":         status,
                "article_count":  int(article_count),
                "required":       int(LSTM_MIN_ARTICLES),
                "progress":       round(progress, 4),
                "model_loaded":   bool(self._model_loaded),
                "enabled":        bool(LSTM_ENABLED),
            },
            source="lstm_engine",
        )
