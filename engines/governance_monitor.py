import asyncio
import time
from datetime import datetime

from utils.logger import get_logger
from engines.state_controller import state_controller
from config import LATENCY_MARKET_LOOP_MS, LATENCY_ML_INFERENCE_MS, LATENCY_NEWS_PARSE_MS

logger = get_logger("governance_monitor")

class GovernanceMonitor:
    """
    Layer 4: Telemetry & Health Dashboard.
    Tracks module latencies, GC tracking, and prints periodic system reports.
    """
    def __init__(self, amprade_agent):
        self.agent = amprade_agent
        self.running = False
        
        # Latency tracking
        self.market_latencies = []
        self.ml_latencies = []
        self.news_latencies = []

    def record_latency(self, module: str, latency_ms: float):
        """Records latency for strictly budgeted loops."""
        if module == "market":
            self.market_latencies.append(latency_ms)
        elif module == "ml":
            self.ml_latencies.append(latency_ms)
        elif module == "news":
            self.news_latencies.append(latency_ms)

    async def _latency_budget_monitor(self):
        """Monitors running averages against Strict Latency Budgets."""
        while self.running:
            await asyncio.sleep(60) # Check every minute
            
            # Simple moving average of last 100 samples
            avg_market = sum(self.market_latencies[-100:]) / 100 if len(self.market_latencies) >= 100 else 0
            avg_ml = sum(self.ml_latencies[-100:]) / 100 if len(self.ml_latencies) >= 100 else 0
            avg_news = sum(self.news_latencies[-100:]) / 100 if len(self.news_latencies) >= 100 else 0
            
            status_degraded = False
            
            if avg_market > LATENCY_MARKET_LOOP_MS:
                logger.warning(f"[LATENCY] Market loop ({avg_market:.1f}ms) exceeds {LATENCY_MARKET_LOOP_MS}ms budget!")
                status_degraded = True
                
            if avg_ml > LATENCY_ML_INFERENCE_MS:
                logger.warning(f"[LATENCY] ML Inference ({avg_ml:.1f}ms) exceeds {LATENCY_ML_INFERENCE_MS}ms budget!")
                status_degraded = True
                
            if avg_news > LATENCY_NEWS_PARSE_MS:
                logger.warning(f"[LATENCY] News Parser ({avg_news:.1f}ms) exceeds {LATENCY_NEWS_PARSE_MS}ms budget!")
                status_degraded = True
                
            # Update Global State
            current_degraded = await state_controller.get_flag("modules_degraded")
            if status_degraded != current_degraded:
                await state_controller.update_state("modules_degraded", status_degraded, source="governance_monitor")
                
                if status_degraded:
                    logger.critical("SYSTEM DEGRADED: Disabling non-critical modules (News Parsing suspended).")
                else:
                    logger.info("Latency normalized. Full operations restored.")

    async def _dashboard_report_loop(self):
        """Prints the Enterprise Telemetry Dashboard."""
        while self.running:
            await asyncio.sleep(300) # Every 5 minutes
            
            state = await state_controller.get_state()
            
            # Formatting the report
            report = "\n" + "="*50 + "\n"
            report += "  AMPRADE ENTERPRISE TELEMETRY DASHBOARD\n"
            report += "="*50 + "\n"
            
            # State
            report += f"  System Version : {state.get('state_version')}\n"
            report += f"  Market Regime  : {state.get('current_regime')}\n"
            
            # Hard Limit Check
            ks = "ACTIVE (BLOCKED)" if state.get("kill_switch_active") else "Clear"
            shock = "ACTIVE (PANIC)" if state.get("shock_mode_active") else "Clear"
            risk = "BLOCKED" if state.get("risk_engine_blocked") else "Clear"
            
            report += f"\n  [P1] Kill-Switch : {ks}\n"
            report += f"  [P2] Shock-Mode  : {shock}\n"
            report += f"  [P3] Risk Engine : {risk}\n"
            
            # Model & News
            report += f"\n  [ML] Health Score  : {state.get('ml_model_health', 100.0):.1f}/100\n"
            report += f"  [ML] Drift Severity: {state.get('ml_drift_severity', 'Unknown').upper()}\n"
            
            # Latencies
            avg_market = sum(self.market_latencies[-10:]) / 10 if len(self.market_latencies) >= 10 else 0
            avg_ml = sum(self.ml_latencies[-10:]) / 10 if len(self.ml_latencies) >= 10 else 0
            
            report += f"\n  [Latency] Market Loop: {avg_market:.1f}ms\n"
            report += f"  [Latency] ML Infer   : {avg_ml:.1f}ms\n"
            report += "="*50
            
            logger.info(report)

    async def run(self):
        self.running = True
        logger.info("Starting Layer 4 Governance & Telemetry Monitor...")
        
        tasks = [
            asyncio.create_task(self._latency_budget_monitor()),
            asyncio.create_task(self._dashboard_report_loop())
        ]
        await asyncio.gather(*tasks)

    def stop(self):
        self.running = False
