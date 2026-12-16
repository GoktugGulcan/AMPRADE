import asyncio
from datetime import datetime

from config import STARTING_BALANCE, BASE_RISK_PCT, MAX_CONCURRENT_POSITIONS, MAX_POS_SIZE_MULTIPLIER, MAX_LEVERAGE
from utils.logger import get_logger
from engines.state_controller import state_controller

logger = get_logger("portfolio_engine")


class PortfolioEngine:
    """
    Layer 4: Execution Sizer & Capital Efficiency Intelligence.
    Determines actual position size based on confidence, correlation, and funding regimes.
    Delegates open-position count to ExecutionEngine to avoid state duplication.
    """

    def __init__(self, risk_engine, execution_engine=None):
        self.risk_engine = risk_engine
        self._execution_engine = execution_engine  # set after executor is created
        self.available_margin = self.risk_engine.current_equity
        self.used_margin = 0.0

    def set_execution_engine(self, execution_engine) -> None:
        """Late-bind the executor so PortfolioEngine can read live position count."""
        self._execution_engine = execution_engine

    # ------------------------------------------------------------------
    # Sizing
    # ------------------------------------------------------------------

    async def calculate_capital_efficient_size(self, ml_eval: dict, market_data: dict) -> float:
        """
        Calculates position size factoring in:
        1. Base Risk
        2. ML Confidence & Size Multiplier (up to 1.5x)
        3. Probation Penalty (Drawdown Recovery)
        4. Weekend Liquidity Thinning
        5. Volatility / ATR-adjusted leverage cap
        """
        equity = self.risk_engine.current_equity
        base_size = equity * BASE_RISK_PCT

        ml_multiplier = min(MAX_POS_SIZE_MULTIPLIER, ml_eval.get("size_multiplier", 1.0))
        size = base_size * ml_multiplier

        if self.risk_engine.recovery_mode == "PROBATION":
            size *= 0.50
            logger.info(
                f"Sizing reduced 50% (Risk Probation). "
                f"Remaining trades: {self.risk_engine.probation_trades_left}"
            )

        if datetime.now().weekday() >= 5:
            size *= 0.70

        price = market_data.get("close", 100.0)
        atr   = market_data.get("atr", price * 0.02)

        atr_pct = atr / price if price > 0 else 0.02
        vol_adjusted_leverage = min(MAX_LEVERAGE, 0.10 / atr_pct) if atr_pct > 0 else MAX_LEVERAGE
        max_notional = equity * vol_adjusted_leverage

        final_notional = min(size * price, max_notional)

        if final_notional < (0.001 * price):
            logger.warning("Calculated size too small to execute.")
            return 0.0

        return final_notional / price

    # ------------------------------------------------------------------
    # Entry approval
    # ------------------------------------------------------------------

    async def approve_entry(self, asset: str) -> bool:
        """
        Checks max concurrent position limits using real executor state.
        Enforces both:
          - Global cap: total open positions <= MAX_CONCURRENT_POSITIONS
          - Per-asset cap: at most 1 open position per asset
        Falls back to 0 open positions when executor not yet bound.
        """
        open_positions = (
            self._execution_engine.get_open_positions()
            if self._execution_engine is not None
            else {}
        )

        if len(open_positions) >= MAX_CONCURRENT_POSITIONS:
            logger.warning(
                f"Entry denied for {asset}: "
                f"Global cap reached ({len(open_positions)}/{MAX_CONCURRENT_POSITIONS})."
            )
            return False

        if asset in open_positions:
            logger.info(f"Entry denied for {asset}: already holding a position.")
            return False

        self.available_margin = self.risk_engine.current_equity
        margin_util_pct = self.used_margin / self.available_margin if self.available_margin > 0 else 1.0
        if margin_util_pct > 0.50:
            logger.warning("Entry denied: Cross-margin utilization exceeds 50%.")
            return False

        return True
