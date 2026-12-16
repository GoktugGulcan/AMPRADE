import asyncio
import psutil
import time
from datetime import datetime
from typing import Optional
import os
import pandas as pd

from utils.logger import get_logger
from utils.features import FeatureEngineer
from engines.state_controller import state_controller
from engines.market_engine import MarketEngine
from engines.ml_engine import AdaptiveMLEngine
from engines.risk_engine import RiskEngine
from engines.portfolio_engine import PortfolioEngine
from engines.executor import ExecutionEngine
from engines.governance_monitor import GovernanceMonitor
from engines.lstm_engine import LSTMEngine
from data.news_collector import NewsCollector
from data.sentiment_processor import SentimentProcessor
from data.sentiment_store import SentimentStore
from strategy.exhaustion_strategy import ExhaustionStrategy
from config import (
    PRIMARY_ASSET, TF_SIGNAL, ACTIVE_ASSETS, MIN_CANDLES_REQUIRED, ML_GATE_ENABLED,
    validate_config,
)

logger       = get_logger("amprade_core")
trade_logger = get_logger("trade_audit",      log_file="trades.log")
risk_logger  = get_logger("risk_governance",  log_file="risk.log")
shock_logger = get_logger("shock_events",     log_file="shocks.log")


class AmpradeAgent:
    """
    Main Async Orchestrator for the 4-Layer Enterprise Architecture.
    Handles component lifecycles, global event cues, and basic telemetry.
    """

    def __init__(self):
        self.running = False

        # Async queues
        self.market_event_queue  = asyncio.Queue(maxsize=100)
        self.execution_queue     = asyncio.Queue(maxsize=20)

        # Engines
        self.market_engine   = MarketEngine(self.market_event_queue)
        self.ml_engine       = AdaptiveMLEngine()
        self.feature_engineer = FeatureEngineer()
        # Per-asset strategy cache: each asset uses its own validated params.
        # Populated lazily via _get_strategy(asset).
        self._strategies: dict[str, ExhaustionStrategy] = {}

        # Signal-frequency telemetry: lets the UI display "last signal X ago"
        # and average cadence so users do not assume the bot is broken when
        # it is simply waiting for a clean exhaustion setup.
        self._signal_history: list[dict] = []   # {ts, asset, action}
        self._scan_count: int = 0
        self._first_scan_ts: Optional[str] = None

        # Layer 4
        self.risk_engine     = RiskEngine()
        self.portfolio_engine = PortfolioEngine(self.risk_engine)
        self.execution_engine = ExecutionEngine(
            self.execution_queue, self.risk_engine, self.ml_engine
        )

        # Late-bind executor into portfolio so it can read real position count
        self.portfolio_engine.set_execution_engine(self.execution_engine)

        self.governance_monitor = GovernanceMonitor(self)

        # News infrastructure — shared SQLite store
        self._news_store     = SentimentStore()
        self.news_collector  = NewsCollector(self._news_store)
        self.news_processor  = SentimentProcessor(self._news_store)

        # LSTM inference engine (replaces rule-based signal loop as primary)
        self.lstm_engine = LSTMEngine(
            market_engine    = self.market_engine,
            portfolio_engine = self.portfolio_engine,
            execution_queue  = self.execution_queue,
            risk_engine      = self.risk_engine,
        )

        self.tasks: list[asyncio.Task] = []

    # ------------------------------------------------------------------
    # Telemetry
    # ------------------------------------------------------------------

    async def _telemetry_loop(self):
        process = psutil.Process(os.getpid())

        while self.running:
            try:
                mem_mb  = process.memory_info().rss / (1024 * 1024)
                state   = await state_controller.get_state()
                kill_sw = state.get("kill_switch_active", False)
                shock   = state.get("shock_mode_active", False)
                regime  = state.get("current_regime", "UNKNOWN")
                version = state.get("state_version", 0)

                logger.info(
                    f"[HEARTBEAT] Mem={mem_mb:.1f}MB | State v{version} | "
                    f"Regime={regime} | KillSwitch={kill_sw} | ShockMode={shock}"
                )

                if mem_mb > 4096:
                    risk_logger.critical(
                        f"MEMORY LEAK DETECTED: {mem_mb:.1f}MB exceeds 4GB limit. Shutting down."
                    )
                    self.stop()

            except Exception as e:
                logger.error(f"Telemetry loop error: {e}")

            await asyncio.sleep(60)

    # ------------------------------------------------------------------
    # Queue backpressure monitor
    # ------------------------------------------------------------------

    async def _event_queue_monitor(self):
        while self.running:
            mq = self.market_event_queue.qsize()
            xq = self.execution_queue.qsize()
            if mq > 80:
                logger.warning(f"Market Queue Backpressure: {mq}/100.")
            if xq > 15:
                logger.warning(f"Execution Queue Backpressure: {xq}/20.")
            await asyncio.sleep(5)

    # ------------------------------------------------------------------
    # Faz 2: Real Exhaustion Signal Loop
    # ------------------------------------------------------------------

    def _get_strategy(self, asset: str) -> ExhaustionStrategy:
        """Lazy per-asset strategy. Raises if asset is not validated."""
        if asset not in self._strategies:
            self._strategies[asset] = ExhaustionStrategy(asset=asset)
            logger.info(
                f"[STRATEGY:{asset}] z={self._strategies[asset].z_threshold} "
                f"rsi={self._strategies[asset].rsi_threshold} "
                f"lookback={self._strategies[asset].lookback} "
                f"tp={self._strategies[asset].tp_mult} sl={self._strategies[asset].sl_mult}"
            )
        return self._strategies[asset]

    def invalidate_strategy_cache(self, asset: Optional[str] = None) -> None:
        """Drop cached strategies so a config patch takes effect on next bar."""
        if asset is None:
            self._strategies.clear()
        else:
            self._strategies.pop(asset, None)

    async def _scan_asset_for_signal(self, asset: str) -> None:
        """
        Run one bar's signal pipeline for a single asset.
        Pipeline: OHLCV buffer -> features -> ExhaustionStrategy -> (optional MLGate)
                  -> portfolio approval -> sizing -> execution queue.
        """
        signal_tf = TF_SIGNAL

        df_raw = self.market_engine.get_ohlcv_dataframe(asset, signal_tf)
        if len(df_raw) < MIN_CANDLES_REQUIRED:
            logger.info(
                f"[EXHAUSTION:{asset}] Buffer too small "
                f"({len(df_raw)}/{MIN_CANDLES_REQUIRED} candles). Waiting..."
            )
            return

        df_featured = self.feature_engineer.apply_features(df_raw)
        if df_featured.empty:
            logger.warning(f"[EXHAUSTION:{asset}] Feature engineering returned empty DataFrame.")
            return

        try:
            strategy = self._get_strategy(asset)
        except ValueError as exc:
            logger.warning(f"[EXHAUSTION:{asset}] Skipping — {exc}")
            return

        signal = strategy.generate_signal(df_featured)
        current_bar = df_featured.iloc[-1]

        # Always publish per-asset diagnostics so the UI can show why
        # there's no signal (Z too small, regime wrong, etc.)
        await state_controller.update_state(
            f"diagnostic_{asset}",
            {
                "action":  signal["action"],
                "price":   float(current_bar["close"]),
                "z":       float(current_bar.get("close_z_score", 0.0)),
                "rsi":     float(current_bar.get("rsi", 0.0)),
                "atr_pct": float(current_bar.get("atr_percentile", 0.0)),
                "adx":     float(current_bar.get("adx", 0.0)),
                "ts":      datetime.utcnow().isoformat(),
            },
            source="exhaustion",
        )

        if signal["action"] == "flat":
            return

        # Track signal cadence so the UI can show "last signal: 3h ago"
        self._signal_history.append({
            "ts":     datetime.utcnow().isoformat(),
            "asset":  asset,
            "action": signal["action"],
        })
        # Cap history at 200 to keep memory bounded
        if len(self._signal_history) > 200:
            self._signal_history = self._signal_history[-200:]
        await self._publish_signal_stats()

        current_price = float(current_bar["close"])
        atr = float(current_bar.get("atr", current_price * 0.02))

        logger.info(
            f"[EXHAUSTION:{asset}] {signal['action'].upper()} | "
            f"Z={current_bar.get('close_z_score', 0):.2f} "
            f"RSI={current_bar.get('rsi', 0):.1f} "
            f"Price={current_price:.4f}"
        )

        # ML Gate (only when enabled — currently off, see config.ML_GATE_ENABLED)
        if ML_GATE_ENABLED:
            ml_eval = await self.ml_engine.evaluate_signal(
                current_bar.to_dict(), action=signal["action"]
            )
            if not ml_eval["approved"]:
                logger.info(f"[ML GATE:{asset}] Rejected: {ml_eval['explainability']}")
                return
        else:
            # Passthrough: rule-based signal IS the edge
            ml_eval = {
                "approved": True,
                "ml_prob": signal.get("confidence", 1.0),
                "size_multiplier": 1.0,
            }

        if not await self.portfolio_engine.approve_entry(asset):
            logger.info(f"[PORTFOLIO:{asset}] Entry denied (limits).")
            return

        size = await self.portfolio_engine.calculate_capital_efficient_size(
            ml_eval, {"close": current_price, "atr": atr}
        )
        if size <= 0:
            logger.warning(f"[PORTFOLIO:{asset}] Calculated size is zero. Skipping.")
            return

        action_str = "BUY" if signal["action"] == "long" else "SELL"
        order = {
            "asset":    asset,
            "action":   action_str,
            "size":     size,
            "price":    current_price,
            "is_maker": False,
            "ml_prob":  ml_eval["ml_prob"],
            "tp":       signal["tp"],
            "sl":       signal["sl"],
        }

        try:
            self.execution_queue.put_nowait(order)
            trade_logger.info(
                f"ORDER QUEUED | {action_str} {size:.4f} {asset} "
                f"@ {current_price:.4f} | TP={signal['tp']:.4f} SL={signal['sl']:.4f} "
                f"| MLProb={ml_eval['ml_prob']:.2f}"
            )
        except asyncio.QueueFull:
            logger.warning(f"[EXECUTOR:{asset}] Execution queue full. Order dropped.")

    async def _exhaustion_signal_loop(self):
        """
        Periodically checks every active asset for exhaustion signals.
        Reads ACTIVE_ASSETS from state_controller each iteration so the
        UI/API can hot-swap assets without restart.

        Scans run every 60s (price polling cadence) so the UI's last_scan
        timestamp updates often enough to look alive. The strategy itself
        only generates a signal when a fresh 15m bar closes with the right
        microstructure — typical cadence ~1 trade per 5 days on SOL/USDT.
        """
        SCAN_INTERVAL_SEC = 60
        # Give the market engine a moment to warm up its first buffer
        await asyncio.sleep(20)

        while self.running:
            scan_started = datetime.utcnow().isoformat()
            if self._first_scan_ts is None:
                self._first_scan_ts = scan_started
            self._scan_count += 1
            active = await state_controller.get_flag("active_assets") or list(ACTIVE_ASSETS)
            scanned: list[str] = []

            for asset in active:
                try:
                    await self.market_engine.ensure_asset_tracked(asset)
                    await self._scan_asset_for_signal(asset)
                    scanned.append(asset)
                except Exception as e:
                    logger.error(f"Signal scan failed for {asset}: {e}", exc_info=True)

            await state_controller.update_state(
                "last_scan",
                {"ts": scan_started, "assets": scanned, "count": self._scan_count},
                source="amprade_agent",
            )
            await self._publish_signal_stats()
            await self._publish_warmup_progress()

            await asyncio.sleep(SCAN_INTERVAL_SEC)

    async def _publish_signal_stats(self) -> None:
        """Push signal-cadence telemetry to state for the UI."""
        last = self._signal_history[-1] if self._signal_history else None
        # Average gap (hours) between signals over the last ~50
        recent = self._signal_history[-50:]
        avg_gap_hours: float = 0.0
        if len(recent) >= 2:
            from datetime import datetime as _dt
            ts = [_dt.fromisoformat(s["ts"]) for s in recent]
            deltas = [(ts[i] - ts[i - 1]).total_seconds() for i in range(1, len(ts))]
            if deltas:
                avg_gap_hours = sum(deltas) / len(deltas) / 3600.0
        await state_controller.update_state(
            "signal_stats",
            {
                "last_signal":     last,
                "total_signals":   len(self._signal_history),
                "avg_gap_hours":   round(avg_gap_hours, 2),
                "scans":           self._scan_count,
                "first_scan_ts":   self._first_scan_ts,
            },
            source="amprade_agent",
        )

    async def _publish_warmup_progress(self) -> None:
        """Per-asset warmup % so the UI can show a real progress bar."""
        progress: dict[str, dict] = {}
        active = await state_controller.get_flag("active_assets") or list(ACTIVE_ASSETS)
        for asset in active:
            try:
                df = self.market_engine.get_ohlcv_dataframe(asset, TF_SIGNAL)
                have = len(df)
            except Exception:
                have = 0
            need = MIN_CANDLES_REQUIRED
            pct = min(1.0, have / max(need, 1))
            if have == 0:
                state = "NO_DATA"
            elif have < need:
                state = "WARMING_UP"
            else:
                state = "READY"
            progress[asset] = {
                "have":     have,
                "need":     need,
                "progress": round(pct, 4),
                "state":    state,
            }
        await state_controller.update_state(
            "warmup_progress", progress, source="amprade_agent"
        )

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    async def start(self):
        cfg_status = validate_config()
        logger.info(
            f"Starting AMPRADE [{cfg_status['mode'].upper()}] | "
            f"ACTIVE={cfg_status['active_assets']} | "
            f"VALIDATED={cfg_status['validated_assets']} | "
            f"MLGate={cfg_status['ml_gate_enabled']} | LSTM={cfg_status['lstm_enabled']}"
        )
        for w in cfg_status["warnings"]:
            logger.warning(f"[CONFIG] {w}")

        self.running = True
        await state_controller.update_state("agent_running", True, source="amprade_agent")

        self.tasks = [
            asyncio.create_task(self._telemetry_loop()),
            asyncio.create_task(self._event_queue_monitor()),
            asyncio.create_task(self.market_engine.run()),
            # News infrastructure (real data, replaces fake news_engine)
            asyncio.create_task(self.news_collector.run()),
            asyncio.create_task(self.news_processor.run()),
            # ML layers
            asyncio.create_task(self.ml_engine.run()),
            asyncio.create_task(self.risk_engine.run()),
            asyncio.create_task(self.execution_engine.run()),
            asyncio.create_task(self.governance_monitor.run()),
            # Primary signal: LSTM + news (runs when model is trained)
            asyncio.create_task(self.lstm_engine.run()),
            # Secondary signal: exhaustion rule (runs always as fallback)
            asyncio.create_task(self._exhaustion_signal_loop()),
        ]

        logger.info("Agent started. Awaiting engine events...")

        try:
            await asyncio.gather(*self.tasks)
        except asyncio.CancelledError:
            logger.info("Agent tasks cancelled.")
        except Exception as e:
            logger.critical(f"FATAL AGENT CRASH: {e}")
            self.stop()

    async def stop(self) -> None:
        """Graceful async shutdown — cancels tasks and closes exchange."""
        logger.info("Initiating graceful shutdown...")
        self.running = False
        try:
            await state_controller.update_state(
                "agent_running", False, source="amprade_agent"
            )
        except Exception as exc:
            logger.warning(f"State flush failed during shutdown: {exc}")

        for task in self.tasks:
            task.cancel()

        try:
            await self.market_engine.stop()
        except Exception as exc:
            logger.warning(f"Market engine close failed: {exc}")


async def _main() -> None:
    agent = AmpradeAgent()
    try:
        await agent.start()
    except KeyboardInterrupt:
        await agent.stop()
    except Exception as exc:
        logger.critical(f"Top-level crash: {exc}", exc_info=True)
        await agent.stop()


if __name__ == "__main__":
    asyncio.run(_main())
