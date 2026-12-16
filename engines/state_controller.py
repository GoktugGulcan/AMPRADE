import asyncio
from typing import Dict, Any, Optional
from datetime import datetime
from utils.logger import get_logger

logger = get_logger("state_controller")

class SystemStateController:
    """
    Global Atomic State Controller (Singleton).
    Single source of truth for the entire AMPRADE agent.
    Prevents race conditions, double execution, and state desyncs.
    """
    _instance = None
    _lock = asyncio.Lock()
    
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super(SystemStateController, cls).__new__(cls)
            cls._instance._init_state()
        return cls._instance
        
    def _init_state(self):
        """Initializes the baseline state map."""
        from config import ACTIVE_ASSETS

        self.state_version = 0
        self.last_updated = datetime.now()

        # Core flags
        self.state = {
            "kill_switch_active": False,
            "shock_mode_active": False,
            "panic_amplification": False,
            "false_panic_suppression": False,

            # Sub-module health
            "ml_model_health": 100.0,
            "ml_drift_severity": "none",  # none | mild | moderate | severe

            # Module operational status
            "risk_engine_blocked": False,
            "modules_degraded": False,    # Latency budget blown

            # Regimes
            "current_regime": "TREND",    # TREND | RANGE | PANIC | RECOVERY

            # Connectivity
            "ws_connected": False,

            # Multi-asset trading control
            "active_assets": list(ACTIVE_ASSETS),
            "agent_running": False,

            # Last signal scan (UI uses this to show "alive" indicator)
            "last_scan": None,
        }
    
    async def get_state(self) -> Dict[str, Any]:
        """Returns a snapshot of the current state."""
        async with self._lock:
            return self.state.copy()
            
    async def get_flag(self, key: str) -> Any:
        """Returns a specific state flag safely."""
        async with self._lock:
            return self.state.get(key)
            
    async def update_state(self, key: str, value: Any, source: str = "unknown") -> int:
        """
        Atomically updates a state flag and increments version.
        Logs critical state transitions.
        Returns the new state version.
        """
        async with self._lock:
            old_value = self.state.get(key)
            
            # Only update and log if actual change
            if old_value != value:
                self.state[key] = value
                self.state_version += 1
                self.last_updated = datetime.now()
                
                # Critical logging
                log_msg = f"STATE TRANSITION [v{self.state_version}] | {key}: {old_value} -> {value} | Source: {source}"
                if key in ["kill_switch_active", "shock_mode_active", "risk_engine_blocked"] and value is True:
                    logger.critical(log_msg)
                else:
                    logger.info(log_msg)
                    
            return self.state_version

    async def check_execution_allowed(self) -> Dict[str, Any]:
        """
        Enforces the Hardcoded Event Priority Hierarchy (P1 -> P4).
        Returns { "allowed": bool, "reason": str, "priority_blocked": int }
        """
        async with self._lock:
            s = self.state
            
            # P1: Kill Switch
            if s.get("kill_switch_active"):
                return {"allowed": False, "reason": "KILL_SWITCH_ACTIVE", "priority_blocked": 1}
                
            # P2: Shock Mode
            if s.get("shock_mode_active"):
                return {"allowed": False, "reason": "SHOCK_MODE_ACTIVE", "priority_blocked": 2}
                
            # P3: Risk Constraints
            if s.get("risk_engine_blocked"):
                return {"allowed": False, "reason": "RISK_LIMIT_VIOLATED", "priority_blocked": 3}
                
            # P3.5: Severe Drift
            if s.get("ml_drift_severity") == "severe":
                return {"allowed": False, "reason": "SEVERE_FEATURE_DRIFT", "priority_blocked": 3}
                
            # Allowed for P4 (ML Gate)
            return {"allowed": True, "reason": "PASS", "priority_blocked": 0}

# Global singleton instance
state_controller = SystemStateController()
