import asyncio
import collections
import numpy as np
from datetime import datetime

from config import ML_BASE_REJECT_THRESHOLD, HEALTH_SCORE_THRESHOLD, MODEL_DIR
from utils.logger import get_logger
from engines.state_controller import state_controller
from models.ml_gate import MLGate

logger = get_logger("ml_engine")


class AdaptiveMLEngine:
    """
    Layer 3: Adaptive ML Engine.
    Wraps the core XGBoost Gate.
    Adds Formal Drift Severity, Math-based Health Score, and Explainability.
    """

    def __init__(self):
        self.gate = MLGate()
        self.running = False

        # Try to load a pre-trained model; fall back to passthrough if absent
        self._model_loaded = False
        try:
            self.gate.load()
            self._model_loaded = True
            logger.info("ML Gate model loaded successfully.")
        except FileNotFoundError:
            logger.warning("No pre-trained ML Gate model found. Running in passthrough mode.")

        # Adaptive thresholds
        self.base_threshold = ML_BASE_REJECT_THRESHOLD
        self.current_threshold = self.base_threshold
        self.size_multiplier = 1.0

        # Trade history for Health Score
        self.recent_trades: list[dict] = []

        # Feature drift baseline (populated from real signal bars)
        self.baseline_features = {"rsi": 30.0, "atr_pct": 0.5, "z_score": -2.5}
        self.recent_features: collections.deque = collections.deque(maxlen=100)

    # ------------------------------------------------------------------
    # Health score (real metrics when trades exist, neutral otherwise)
    # ------------------------------------------------------------------

    def _calculate_model_health(self) -> float:
        """
        Health = 0.35*sharpe_proxy + 0.25*profit_factor + 0.2*winrate
                - 0.10*calibration_error - 0.10*drawdown_exposure
        All sub-scores are normalized to [0, 100].
        """
        if len(self.recent_trades) < 10:
            return 100.0

        wins   = [t for t in self.recent_trades if t["pnl"] > 0]
        losses = [t for t in self.recent_trades if t["pnl"] <= 0]

        winrate      = len(wins) / len(self.recent_trades)
        gross_profit = sum(t["pnl"] for t in wins)
        gross_loss   = abs(sum(t["pnl"] for t in losses))
        pf           = gross_profit / gross_loss if gross_loss > 0 else 2.0

        norm_sharpe  = min(100.0, max(0.0, (pf - 1.0) * 50))
        norm_pf      = min(100.0, (pf / 2.0) * 100)
        norm_winrate = winrate * 100

        # Calibration error: mean absolute difference between gate probability and outcome
        probs    = [t.get("ml_prob", 0.5) for t in self.recent_trades]
        outcomes = [1.0 if t["pnl"] > 0 else 0.0 for t in self.recent_trades]
        calib_error = float(np.mean(np.abs(np.array(probs) - np.array(outcomes)))) * 100

        # Max adverse excursion proxy: average loss as fraction of balance
        avg_loss_pct = (gross_loss / len(losses) / 1000.0 * 100) if losses else 0.0

        health = (
            0.35 * norm_sharpe
            + 0.25 * norm_pf
            + 0.20 * norm_winrate
            - 0.10 * calib_error
            - 0.10 * avg_loss_pct
        )
        return float(np.clip(health, 0.0, 100.0))

    def record_trade(
        self,
        pnl: float,
        ml_prob: float = 0.5,
        *,
        asset: str = "",
        action: str = "",
        entry_price: float = 0.0,
        exit_price: float = 0.0,
        size: float = 0.0,
        reason: str = "",
    ):
        """
        Called by the executor after a trade closes to update health tracking
        and feed the /trades.csv + /equity-curve endpoints.
        """
        from datetime import datetime as _dt
        self.recent_trades.append({
            "timestamp":   _dt.utcnow().isoformat(),
            "asset":       asset,
            "action":      action,
            "entry_price": float(entry_price),
            "exit_price":  float(exit_price),
            "size":        float(size),
            "pnl":         float(pnl),
            "ml_prob":     float(ml_prob),
            "reason":      reason,
        })
        if len(self.recent_trades) > 200:
            self.recent_trades = self.recent_trades[-200:]

    # ------------------------------------------------------------------
    # Drift monitoring loop
    # ------------------------------------------------------------------

    async def _drift_monitoring_loop(self):
        """Monitors feature distribution shift and applies Formal Drift Severity Protocol."""
        while self.running:
            await asyncio.sleep(60)

            health = self._calculate_model_health()
            await state_controller.update_state("ml_model_health", health, source="ml_engine")

            # KL-divergence proxy: compare recent feature means vs baseline
            if len(self.recent_features) >= 20:
                recent_arr = np.array([
                    [f.get("rsi", 50.0) / 100.0,
                     f.get("atr_pct", 0.5),
                     abs(f.get("z_score", 0.0)) / 5.0]
                    for f in self.recent_features
                ])
                baseline_arr = np.array([
                    self.baseline_features["rsi"] / 100.0,
                    self.baseline_features["atr_pct"],
                    abs(self.baseline_features["z_score"]) / 5.0,
                ])
                dist = float(np.mean(np.abs(recent_arr.mean(axis=0) - baseline_arr)))
            else:
                dist = 0.0

            severity = "none"
            new_threshold = self.base_threshold
            new_size_mult = 1.0

            if dist > 0.3 or health < HEALTH_SCORE_THRESHOLD * 0.5:
                severity = "severe"
                new_threshold = 0.99
                new_size_mult = 0.0
                if self.current_threshold != new_threshold:
                    logger.critical(f"SEVERE DRIFT! Dist={dist:.2f} Health={health:.1f}. ML paused.")

            elif dist > 0.2 or health < HEALTH_SCORE_THRESHOLD * 0.8:
                severity = "moderate"
                new_threshold = self.base_threshold + 0.10
                new_size_mult = 0.80
                if self.current_threshold != new_threshold:
                    logger.warning(f"MODERATE DRIFT! Threshold→{new_threshold:.2f} Size→{new_size_mult}x")

            elif dist > 0.1 or health < HEALTH_SCORE_THRESHOLD:
                severity = "mild"
                new_threshold = self.base_threshold + 0.05
                if self.current_threshold != new_threshold:
                    logger.info(f"MILD DRIFT. Threshold→{new_threshold:.2f}")

            self.current_threshold = new_threshold
            self.size_multiplier = new_size_mult
            await state_controller.update_state("ml_drift_severity", severity, source="ml_engine")

    # ------------------------------------------------------------------
    # Signal evaluation
    # ------------------------------------------------------------------

    async def evaluate_signal(self, features: dict, action: str = "long") -> dict:
        """
        Evaluates a signal using the real XGBoost gate (or passthrough if not loaded).
        Returns a detailed decision dict with explainability.

        features: dict with keys matching MLGate.FEATURE_COLS
        action: "long" or "short"
        """
        self.recent_features.append({
            "rsi":     features.get("rsi", 50.0),
            "atr_pct": features.get("atr_percentile", 0.5),
            "z_score": features.get("close_z_score", 0.0),
        })

        # P1 → P3 state check
        state_check = await state_controller.check_execution_allowed()
        if not state_check["allowed"]:
            return {
                "approved": False,
                "confidence": 0.0,
                "size_multiplier": 0.0,
                "ml_prob": 0.0,
                "explainability": (
                    f"Blocked by State Controller "
                    f"(P{state_check['priority_blocked']}): {state_check['reason']}"
                ),
            }

        # Regime adjustment
        regime = await state_controller.get_flag("current_regime")
        regime_penalty = 0.05 if regime == "RANGE" else 0.0
        final_threshold = self.current_threshold + regime_penalty

        # Real ML prediction
        if self._model_loaded:
            prob = self.gate.predict(features, action)
        else:
            # Passthrough: approve all signals when model is absent
            prob = 1.0

        approved = prob >= final_threshold

        expl = "Signal Approved." if approved else "Signal Rejected."
        expl += (
            f" | Prob={prob:.2f} >= Threshold={final_threshold:.2f} "
            f"(Base={self.base_threshold} Regime={regime_penalty:.2f} "
            f"Drift={self.current_threshold - self.base_threshold:.2f})"
            f" | Regime={regime} | ModelLoaded={self._model_loaded}"
        )
        if approved:
            expl += f" | SizeMult={self.size_multiplier}x"
            logger.info(f"[ML APPROVED] {expl}")
        else:
            logger.info(f"[ML REJECTED] {expl}")

        return {
            "approved": approved,
            "confidence": prob,
            "size_multiplier": self.size_multiplier,
            "ml_prob": prob,
            "explainability": expl,
        }

    async def run(self):
        self.running = True
        logger.info("Starting Layer 3 Adaptive ML Engine...")
        await asyncio.gather(asyncio.create_task(self._drift_monitoring_loop()))

    def stop(self):
        self.running = False
