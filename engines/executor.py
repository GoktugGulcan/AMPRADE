import asyncio
import numpy as np
from datetime import datetime

from config import FEE_TAKER, FEE_MAKER, SLIPPAGE
from utils.alerts import fire_and_forget
from utils.logger import get_logger

logger = get_logger("executor")


class ExecutionEngine:
    """
    Layer 4: Real Execution Engine.
    Simulates actual exchange mechanics:
    - Partial fills
    - Slippage modeling
    - Taker vs Maker fees
    - WebSocket disconnection & retry handling
    - PNL reporting to RiskEngine on position close
    """

    def __init__(self, execution_queue: asyncio.Queue, risk_engine, ml_engine=None):
        self.execution_queue = execution_queue
        self.risk_engine = risk_engine
        self.ml_engine = ml_engine  # optional: for trade recording
        self.running = False

        self.ws_connected = True
        self.exchange_latency_ms = 50

        # Open position tracking: asset -> position dict
        self._open_positions: dict[str, dict] = {}

    # ------------------------------------------------------------------
    # Position access (used by PortfolioEngine)
    # ------------------------------------------------------------------

    def get_open_positions(self) -> dict[str, dict]:
        return self._open_positions.copy()

    def position_count(self) -> int:
        return len(self._open_positions)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _apply_fill(self, price: float, size: float, action: str, is_maker: bool) -> tuple[float, float]:
        """Returns (fill_price, fill_size) with slippage and optional partial fill."""
        fill_price = price
        fill_size = size
        fee_rate = FEE_MAKER if is_maker else FEE_TAKER

        if not is_maker:
            slippage_impact = price * SLIPPAGE
            fill_price = price + slippage_impact if action == "BUY" else price - slippage_impact

            if np.random.random() < 0.10:
                fill_pct = np.random.uniform(0.5, 0.9)
                fill_size = size * fill_pct
                logger.warning(
                    f"[PARTIAL FILL] {fill_pct*100:.1f}% filled "
                    f"({fill_size:.4f}/{size:.4f})"
                )

        return fill_price, fill_size

    def _compute_pnl(self, position: dict, exit_price: float) -> float:
        action    = position["action"]
        entry     = position["entry_price"]
        fill_size = position["fill_size"]

        if action == "BUY":
            raw_pnl = (exit_price - entry) * fill_size
        else:
            raw_pnl = (entry - exit_price) * fill_size

        entry_fee = entry * fill_size * (FEE_MAKER if position["is_maker"] else FEE_TAKER)
        exit_fee  = exit_price * fill_size * FEE_TAKER
        return raw_pnl - entry_fee - exit_fee

    # ------------------------------------------------------------------
    # WS simulation
    # ------------------------------------------------------------------

    async def _simulate_exchange_connection(self):
        """Randomly simulates WS disconnects and failovers."""
        while self.running:
            await asyncio.sleep(np.random.randint(600, 3600))
            logger.warning("[EXCHANGE] WebSocket Disconnected! Attempting failover...")
            self.ws_connected = False
            await asyncio.sleep(np.random.uniform(1.0, 5.0))
            self.ws_connected = True
            logger.info("[EXCHANGE] Failover successful. Connection restored.")

    # ------------------------------------------------------------------
    # Main execution loop
    # ------------------------------------------------------------------

    async def _execution_loop(self):
        """Processes execution requests from the async queue."""
        while self.running:
            try:
                order = await self.execution_queue.get()

                asset    = order.get("asset")
                action   = order.get("action")   # BUY or SELL
                size     = order.get("size", 0.0)
                price    = order.get("price", 0.0)
                is_maker = order.get("is_maker", False)
                ml_prob  = order.get("ml_prob", 0.5)
                close_position = order.get("close_position", False)

                logger.info(
                    f"Submitting Order: {action} {size:.4f} {asset} "
                    f"@ {price:.2f} (Maker={is_maker})"
                )

                # Wait for reconnect
                retry_count = 0
                while not self.ws_connected:
                    retry_count += 1
                    if retry_count > 3:
                        logger.error("Order dropped after 3 retries (WS disconnect).")
                        self.execution_queue.task_done()
                        break
                    logger.warning(f"Connection down. Retry {retry_count}/3 in 2s...")
                    await asyncio.sleep(2)

                if not self.ws_connected:
                    continue

                # Network latency
                await asyncio.sleep(self.exchange_latency_ms / 1000.0)

                fill_price, fill_size = self._apply_fill(price, size, action, is_maker)
                notional = fill_size * fill_price
                fee      = notional * (FEE_MAKER if is_maker else FEE_TAKER)

                logger.info(
                    f"[EXECUTED] {action} {fill_size:.4f} {asset} "
                    f"@ {fill_price:.2f} | Fee=${fee:.4f}"
                )

                if close_position and asset in self._open_positions:
                    # --- Close existing position, compute PNL ---
                    position = self._open_positions.pop(asset)
                    pnl = self._compute_pnl(position, fill_price)

                    logger.info(f"[POSITION CLOSED] {asset} PNL=${pnl:.4f}")

                    # Report to risk engine (P1 kill-switch relies on this)
                    self.risk_engine.update_pnl(pnl)

                    # Report to ML engine health tracker — pass enriched
                    # fields so /trades.csv export and equity-curve work.
                    if self.ml_engine is not None:
                        self.ml_engine.record_trade(
                            pnl=pnl,
                            ml_prob=ml_prob,
                            asset=asset,
                            action=position.get("action", action),
                            entry_price=position.get("entry_price", fill_price),
                            exit_price=fill_price,
                            size=position.get("fill_size", fill_size),
                            reason=order.get("reason", "MANUAL"),
                        )

                    fire_and_forget(
                        f"🔚 *CLOSE* `{asset}` "
                        f"pnl=`${pnl:+.2f}` "
                        f"entry=`{position.get('entry_price', 0):.4f}` "
                        f"exit=`{fill_price:.4f}` "
                        f"reason=`{order.get('reason', 'MANUAL')}`"
                    )

                elif not close_position:
                    # --- Open new position tracking ---
                    self._open_positions[asset] = {
                        "action":      action,
                        "entry_price": fill_price,
                        "fill_size":   fill_size,
                        "is_maker":    is_maker,
                        "ml_prob":     ml_prob,
                        "opened_at":   datetime.utcnow().isoformat(),
                    }
                    fire_and_forget(
                        f"🟢 *OPEN* `{action}` `{asset}` "
                        f"size=`{fill_size:.4f}` "
                        f"price=`{fill_price:.4f}` "
                        f"prob=`{ml_prob:.2f}`"
                    )

                self.execution_queue.task_done()

            except Exception as e:
                logger.error(f"Execution Loop Error: {e}")

    async def run(self):
        self.running = True
        logger.info("Starting Layer 4 Execution Engine...")
        await asyncio.gather(
            asyncio.create_task(self._simulate_exchange_connection()),
            asyncio.create_task(self._execution_loop()),
        )

    def stop(self):
        self.running = False
