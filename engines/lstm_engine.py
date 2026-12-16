"""
LSTMEngine — Layer 3 replacement / augmentation that generates trading
signals from the NewsAugmentedLSTM model.

Signal flow (every 15 minutes)
-------------------------------
1. Fetch last LSTM_LOOKBACK + buffer candles from MarketEngine
2. Apply FeatureEngineer → technical features
3. Fetch latest sentiment features from SentimentStore
4. Build CombinedFeatureMatrix (60, 12)
5. NewsAugmentedLSTM.predict() → [P_flat, P_long, P_short]
6. If max(P_long, P_short) >= LSTM_CONFIDENCE_THRESHOLD → emit signal
7. StateController P1→P3 priority checks
8. PortfolioEngine sizing → ExecutionEngine

Consensus boost
---------------
If the LSTM signal and the ExhaustionStrategy agree on direction,
position size is multiplied by CONSENSUS_BOOST (1.3×).
"""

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

CONSENSUS_BOOST = 1.3   # size multiplier when LSTM + exhaustion agree
_SIGNAL_INTERVAL = 15 * 60  # seconds — matches candle TF


class LSTMEngine:
    """
    Async engine that wraps the NewsAugmentedLSTM for live signal generation.
    Instantiated by AmpradeAgent and given references to:
      - market_engine      : for OHLCV buffer
      - portfolio_engine   : for position sizing
      - execution_queue    : for order dispatch
      - risk_engine        : for equity / probation state
    """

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

    # ------------------------------------------------------------------
    # Signal generation
    # ------------------------------------------------------------------

    async def _build_combined_df(self) -> pd.DataFrame | None:
        """
        Fetches market buffer, applies features, appends sentiment.
        Returns combined DataFrame or None if insufficient data.
        """
        # Need more rows than LSTM_LOOKBACK to survive feature engineering NaN drops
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

        # Sentiment features for the last LSTM_LOOKBACK rows
        as_of = datetime.now(timezone.utc)
        sent  = self._sent_builder.get_latest(as_of=as_of)
        sent  = SentimentFeatureBuilder.clip_features(sent)

        # Broadcast latest sentiment to all rows in the window
        # (real-time: we only have one current value, not history per row)
        for col in SENTIMENT_FEATURE_COLS:
            df_feat[col] = sent[col]

        # Verify all required columns are present
        required = PRICE_FEATURE_COLS + SENTIMENT_FEATURE_COLS
        missing  = [c for c in required if c not in df_feat.columns]
        if missing:
            logger.error(f"[LSTM] Missing columns for inference: {missing}")
            return None

        return df_feat

    async def _generate_signal(self) -> dict | None:
        """
        Returns a signal dict with keys: action, confidence, tp, sl, ml_prob
        or None if no actionable signal.
        """
        df = await self._build_combined_df()
        if df is None:
            return None

        # LSTM prediction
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

        # ATR-based TP/SL from last bar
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

        # Consensus boost: check ExhaustionStrategy on same data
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

    # ------------------------------------------------------------------
    # Main loop
    # ------------------------------------------------------------------

    async def run(self) -> None:
        """
        Runs every SIGNAL_INTERVAL seconds (15 min by default).
        Exits gracefully when self.running = False.
        """
        self.running = True

        # Publish initial readiness state so the UI can show progress
        # immediately, even when the engine is disabled.
        await self._publish_readiness()

        if not LSTM_ENABLED:
            logger.warning(
                "LSTMEngine is DISABLED via config.LSTM_ENABLED. "
                "Falling back to rule-based ExhaustionStrategy. "
                f"Re-enable after collecting >= {LSTM_MIN_ARTICLES} articles."
            )
            # Keep updating readiness so the UI progress bar stays live.
            while self.running:
                await asyncio.sleep(_SIGNAL_INTERVAL)
                await self._publish_readiness()
            return

        logger.info("LSTMEngine started.")

        while self.running:
            await asyncio.sleep(_SIGNAL_INTERVAL)
            await self._publish_readiness()

            # Hard data-quantity gate: do not run inference if the news
            # store is below the minimum article threshold. This prevents
            # the LSTM from emitting low-confidence noise as real signals.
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
                # Try loading again in case training just finished
                self._try_load_model()
                if not self._model_loaded:
                    continue

            try:
                # P1→P3 state check
                state_check = await state_controller.check_execution_allowed()
                if not state_check["allowed"]:
                    logger.info(
                        f"[LSTM] Execution blocked: {state_check['reason']}"
                    )
                    continue

                signal = await self._generate_signal()
                if signal is None:
                    continue

                # Portfolio entry approval
                entry_ok = await self.portfolio_engine.approve_entry(PRIMARY_ASSET)
                if not entry_ok:
                    logger.info("[LSTM] Entry denied by portfolio limits.")
                    continue

                # Sizing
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

                # Enqueue order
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

    # ------------------------------------------------------------------
    # Readiness publishing — drives the UI progress bar
    # ------------------------------------------------------------------

    async def _publish_readiness(self) -> None:
        """Publish news/LSTM readiness so the UI can show 'collecting X/2000'."""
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
