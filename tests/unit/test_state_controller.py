"""Unit tests for SystemStateController singleton and priority logic."""
import pytest
import asyncio
from engines.state_controller import SystemStateController


@pytest.fixture
def ctrl():
    """Each test gets a fresh (non-singleton) controller instance."""
    c = SystemStateController.__new__(SystemStateController)
    c._init_state()
    return c


class TestStateController:

    def test_initial_flags_are_safe(self, ctrl):
        state = asyncio.run(ctrl.get_state())
        assert state["kill_switch_active"] is False
        assert state["shock_mode_active"] is False
        assert state["risk_engine_blocked"] is False

    def test_update_state_increments_version(self, ctrl):
        version = asyncio.run(ctrl.update_state("shock_mode_active", True, source="test"))
        assert version == 1

    def test_update_state_no_change_does_not_increment(self, ctrl):
        asyncio.run(ctrl.update_state("shock_mode_active", False, source="test"))
        v1 = asyncio.run(ctrl.update_state("shock_mode_active", False, source="test"))
        assert v1 == 0  # no real change → version stays 0

    def test_get_flag_returns_value(self, ctrl):
        asyncio.run(ctrl.update_state("current_regime", "RANGE", source="test"))
        regime = asyncio.run(ctrl.get_flag("current_regime"))
        assert regime == "RANGE"

    def test_execution_allowed_when_all_clear(self, ctrl):
        result = asyncio.run(ctrl.check_execution_allowed())
        assert result["allowed"] is True
        assert result["priority_blocked"] == 0

    def test_kill_switch_blocks_execution(self, ctrl):
        asyncio.run(ctrl.update_state("kill_switch_active", True, source="test"))
        result = asyncio.run(ctrl.check_execution_allowed())
        assert result["allowed"] is False
        assert result["priority_blocked"] == 1

    def test_shock_mode_blocks_execution(self, ctrl):
        asyncio.run(ctrl.update_state("shock_mode_active", True, source="test"))
        result = asyncio.run(ctrl.check_execution_allowed())
        assert result["allowed"] is False
        assert result["priority_blocked"] == 2

    def test_risk_engine_blocked_blocks_execution(self, ctrl):
        asyncio.run(ctrl.update_state("risk_engine_blocked", True, source="test"))
        result = asyncio.run(ctrl.check_execution_allowed())
        assert result["allowed"] is False
        assert result["priority_blocked"] == 3

    def test_severe_drift_blocks_execution(self, ctrl):
        asyncio.run(ctrl.update_state("ml_drift_severity", "severe", source="test"))
        result = asyncio.run(ctrl.check_execution_allowed())
        assert result["allowed"] is False

    def test_kill_switch_has_higher_priority_than_shock(self, ctrl):
        asyncio.run(ctrl.update_state("kill_switch_active", True, source="test"))
        asyncio.run(ctrl.update_state("shock_mode_active", True, source="test"))
        result = asyncio.run(ctrl.check_execution_allowed())
        assert result["priority_blocked"] == 1
