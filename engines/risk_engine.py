import asyncio
import numpy as np
from datetime import datetime, timezone

from utils.logger import get_logger
from engines.state_controller import state_controller

logger = get_logger("risk_engine")

class RiskEngine:
    def __init__(self):
        self.running = False

        self.daily_pnl = 0.0
        self.max_equity = 1000.0
        self.current_equity = 1000.0
        self.consecutive_sls = 0

        self.recovery_mode = "NORMAL"  # NORMAL, COOLDOWN, PROBATION
        self.probation_trades_left = 0
        
    async def _monitor_hard_limits(self):
        while self.running:
            await asyncio.sleep(5)
            
            s_dict = await state_controller.get_state()
            if s_dict.get("kill_switch_active"):
                continue

            if self.current_equity > self.max_equity:
                self.max_equity = self.current_equity
                
            dd_pct = (self.max_equity - self.current_equity) / self.max_equity

            trigger_reason = None
            if dd_pct >= 0.15:
                trigger_reason = f"Max DD Hit: {dd_pct*100:.1f}% >= 15%"
            elif self.consecutive_sls >= 5:
                trigger_reason = f"Consecutive SLs hit max: {self.consecutive_sls}"
                
            if trigger_reason:
                await state_controller.update_state("kill_switch_active", True, source="risk_engine")
                logger.critical(f"KILL-SWITCH ACTIVATED! {trigger_reason}")

                asyncio.create_task(self._drawdown_recovery_protocol())
                continue

            daily_loss_pct = abs(min(0, self.daily_pnl)) / self.max_equity
            if daily_loss_pct >= 0.02:
                if not s_dict.get("risk_engine_blocked"):
                    await state_controller.update_state("risk_engine_blocked", True, source="risk_engine")
                    logger.warning(f"DAILY LOSS LIMIT HIT ({daily_loss_pct*100:.1f}%). Trading blocked for today.")
            elif s_dict.get("risk_engine_blocked") and self.recovery_mode == "NORMAL":
                await state_controller.update_state("risk_engine_blocked", False, source="risk_engine")

    async def _drawdown_recovery_protocol(self):
        self.recovery_mode = "COOLDOWN"
        logger.info("Entering Drawdown Recovery: Step 1 COOLDOWN (24 Hours)")

        await asyncio.sleep(86400)  # 24h

        self.recovery_mode = "PROBATION"
        self.probation_trades_left = 5
        self.consecutive_sls = 0
        await state_controller.update_state("kill_switch_active", False, source="risk_engine")
        logger.info("Drawdown Recovery: Step 2 PROBATION. Size reduced by 50% for next 5 trades.")

    def update_pnl(self, trade_pnl: float):
        self.current_equity += trade_pnl
        self.daily_pnl += trade_pnl

        # peak is needed for the drawdown calculation
        if self.current_equity > self.max_equity:
            self.max_equity = self.current_equity

        if trade_pnl < 0:
            self.consecutive_sls += 1
        else:
            self.consecutive_sls = 0
            
        if self.recovery_mode == "PROBATION":
            self.probation_trades_left -= 1
            if self.probation_trades_left <= 0:
                self.recovery_mode = "NORMAL"
                logger.info("Probation finished. Full risk restored.")

    async def run(self):
        self.running = True
        logger.info("Starting Layer 4 Risk Governance Engine...")
        
        tasks = [
            asyncio.create_task(self._monitor_hard_limits())
        ]
        await asyncio.gather(*tasks)

    def stop(self):
        self.running = False
