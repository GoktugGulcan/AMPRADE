import asyncio
from typing import Dict, Any, Optional
from datetime import datetime
from utils.logger import get_logger

logger = get_logger("state_controller")

class SystemStateController:
    _instance = None
    _lock = asyncio.Lock()
    
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super(SystemStateController, cls).__new__(cls)
            cls._instance._init_state()
        return cls._instance
        
    def _init_state(self):
        from config import ACTIVE_ASSETS

        self.state_version = 0
        self.last_updated = datetime.now()

        self.state = {
            "kill_switch_active": False,
            "shock_mode_active": False,
            "panic_amplification": False,
            "false_panic_suppression": False,

            "ml_model_health": 100.0,
            "ml_drift_severity": "none",  # none, mild, moderate, severe

            "risk_engine_blocked": False,
            "modules_degraded": False,

            "current_regime": "TREND",  # TREND, RANGE, PANIC, RECOVERY

            "ws_connected": False,

            "active_assets": list(ACTIVE_ASSETS),
            "agent_running": False,

            "last_scan": None,
        }
    
    async def get_state(self) -> Dict[str, Any]:
        async with self._lock:
            return self.state.copy()
            
    async def get_flag(self, key: str) -> Any:
        async with self._lock:
            return self.state.get(key)
            
    async def update_state(self, key: str, value: Any, source: str = "unknown") -> int:
        async with self._lock:
            old_value = self.state.get(key)

            if old_value != value:
                self.state[key] = value
                self.state_version += 1
                self.last_updated = datetime.now()

                log_msg = f"STATE TRANSITION [v{self.state_version}] | {key}: {old_value} -> {value} | Source: {source}"
                if key in ["kill_switch_active", "shock_mode_active", "risk_engine_blocked"] and value is True:
                    logger.critical(log_msg)
                else:
                    logger.info(log_msg)
                    
            return self.state_version

    # checked in priority order
    async def check_execution_allowed(self) -> Dict[str, Any]:
        async with self._lock:
            s = self.state

            if s.get("kill_switch_active"):
                return {"allowed": False, "reason": "KILL_SWITCH_ACTIVE", "priority_blocked": 1}

            if s.get("shock_mode_active"):
                return {"allowed": False, "reason": "SHOCK_MODE_ACTIVE", "priority_blocked": 2}

            if s.get("risk_engine_blocked"):
                return {"allowed": False, "reason": "RISK_LIMIT_VIOLATED", "priority_blocked": 3}

            if s.get("ml_drift_severity") == "severe":
                return {"allowed": False, "reason": "SEVERE_FEATURE_DRIFT", "priority_blocked": 3}

            return {"allowed": True, "reason": "PASS", "priority_blocked": 0}

state_controller = SystemStateController()
