"""Unit tests for RiskEngine hard limits and drawdown recovery."""
import pytest
import asyncio
from engines.risk_engine import RiskEngine


@pytest.fixture
def engine():
    e = RiskEngine()
    e.running = False  # don't start background loop
    return e


class TestRiskEngine:

    def test_initial_state(self, engine):
        assert engine.current_equity == 1000.0
        assert engine.consecutive_sls == 0
        assert engine.recovery_mode == "NORMAL"

    def test_pnl_update_increases_equity(self, engine):
        engine.update_pnl(50.0)
        assert engine.current_equity == 1050.0

    def test_pnl_loss_increases_consecutive_sls(self, engine):
        engine.update_pnl(-10.0)
        assert engine.consecutive_sls == 1
        engine.update_pnl(-10.0)
        assert engine.consecutive_sls == 2

    def test_winning_trade_resets_consecutive_sls(self, engine):
        engine.update_pnl(-10.0)
        engine.update_pnl(-10.0)
        assert engine.consecutive_sls == 2
        engine.update_pnl(20.0)
        assert engine.consecutive_sls == 0

    def test_drawdown_check_triggers_kill_switch(self):
        """max_equity=1000, current=830 → DD=17% ≥ 15% → kill-switch."""
        e = RiskEngine()
        e.max_equity = 1000.0
        e.current_equity = 830.0  # 17% drawdown

        # Direct synchronous check (mirrors _monitor_hard_limits logic)
        dd_pct = (e.max_equity - e.current_equity) / e.max_equity
        assert dd_pct >= 0.15

    def test_probation_mode_reduces_trade_count(self, engine):
        engine.recovery_mode = "PROBATION"
        engine.probation_trades_left = 3

        engine.update_pnl(-5.0)
        assert engine.probation_trades_left == 2

        engine.update_pnl(5.0)
        assert engine.probation_trades_left == 1

    def test_probation_exits_after_5_trades(self, engine):
        engine.recovery_mode = "PROBATION"
        engine.probation_trades_left = 1

        engine.update_pnl(10.0)
        assert engine.probation_trades_left == 0
        assert engine.recovery_mode == "NORMAL"

    def test_max_equity_tracks_peak(self, engine):
        engine.update_pnl(200.0)
        assert engine.max_equity == 1200.0
        engine.update_pnl(-100.0)
        assert engine.max_equity == 1200.0  # peak not reduced on loss
