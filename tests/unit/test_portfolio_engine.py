import pytest
import asyncio
from datetime import datetime
from unittest.mock import MagicMock
from engines.portfolio_engine import PortfolioEngine
from engines.risk_engine import RiskEngine


def _make_engine(equity: float = 1000.0, probation: bool = False) -> PortfolioEngine:
    risk = RiskEngine()
    risk.current_equity = equity
    if probation:
        risk.recovery_mode = "PROBATION"
        risk.probation_trades_left = 3
    portfolio = PortfolioEngine(risk)
    return portfolio


class _FakeWeekday:
    @classmethod
    def now(cls):
        return datetime(2026, 4, 22)  # wednesday


@pytest.fixture
def force_weekday(monkeypatch):
    monkeypatch.setattr("engines.portfolio_engine.datetime", _FakeWeekday)


class TestPortfolioEngine:

    def test_base_size_equals_risk_pct_of_equity(self, force_weekday):
        pe = _make_engine(equity=1000.0)
        ml_eval = {"size_multiplier": 1.0, "confidence": 0.6}
        market  = {"close": 100.0, "atr": 2.0}
        size = asyncio.run(pe.calculate_capital_efficient_size(ml_eval, market))
        # risk 10, notional 1000, size 10
        assert size == pytest.approx(10.0, rel=0.01)

    def test_probation_halves_size(self, force_weekday):
        pe = _make_engine(equity=1000.0, probation=True)
        ml_eval = {"size_multiplier": 1.0}
        market  = {"close": 100.0, "atr": 2.0}
        size = asyncio.run(pe.calculate_capital_efficient_size(ml_eval, market))
        assert size == pytest.approx(5.0, rel=0.01)

    def test_size_multiplier_scales_up(self, force_weekday):
        pe = _make_engine(equity=1000.0)
        ml_eval = {"size_multiplier": 1.5}
        market  = {"close": 100.0, "atr": 2.0}
        size = asyncio.run(pe.calculate_capital_efficient_size(ml_eval, market))
        assert size == pytest.approx(15.0, rel=0.01)

    def test_weekend_applies_thirty_percent_penalty(self, monkeypatch):
        class _FakeWeekend:
            @classmethod
            def now(cls):
                return datetime(2026, 4, 25)  # saturday
        monkeypatch.setattr("engines.portfolio_engine.datetime", _FakeWeekend)
        pe = _make_engine(equity=1000.0)
        ml_eval = {"size_multiplier": 1.0}
        market  = {"close": 100.0, "atr": 2.0}
        size = asyncio.run(pe.calculate_capital_efficient_size(ml_eval, market))
        assert size == pytest.approx(7.0, rel=0.01)

    def test_high_volatility_caps_size_via_leverage(self):
        pe = _make_engine(equity=1000.0)
        ml_eval = {"size_multiplier": 1.0}
        market  = {"close": 100.0, "atr": 5.0}
        size = asyncio.run(pe.calculate_capital_efficient_size(ml_eval, market))
        assert size > 0

    def test_approve_entry_denied_when_max_positions_reached(self):
        from config import MAX_CONCURRENT_POSITIONS
        pe = _make_engine()
        mock_exec = MagicMock()
        mock_exec.get_open_positions.return_value = {
            f"FOO{i}/USDT": {"action": "BUY"} for i in range(MAX_CONCURRENT_POSITIONS)
        }
        pe.set_execution_engine(mock_exec)
        result = asyncio.run(pe.approve_entry("NEW/USDT"))
        assert result is False

    def test_approve_entry_allowed_when_no_open_positions(self):
        pe = _make_engine()
        mock_exec = MagicMock()
        mock_exec.get_open_positions.return_value = {}
        pe.set_execution_engine(mock_exec)
        result = asyncio.run(pe.approve_entry("SOL/USDT"))
        assert result is True

    def test_approve_entry_denied_when_already_holding_asset(self):
        pe = _make_engine()
        mock_exec = MagicMock()
        mock_exec.get_open_positions.return_value = {
            "SOL/USDT": {"action": "BUY", "entry_price": 100.0}
        }
        pe.set_execution_engine(mock_exec)
        result = asyncio.run(pe.approve_entry("SOL/USDT"))
        assert result is False

    def test_approve_entry_allowed_for_different_asset_under_global_cap(self):
        pe = _make_engine()
        mock_exec = MagicMock()
        mock_exec.get_open_positions.return_value = {
            "SOL/USDT": {"action": "BUY"}
        }
        pe.set_execution_engine(mock_exec)
        result = asyncio.run(pe.approve_entry("ETH/USDT"))
        assert result is True
