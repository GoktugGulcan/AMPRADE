from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock, MagicMock

import pytest

import amprade_agent
from amprade_agent import AmpradeAgent


@pytest.fixture
def agent(monkeypatch: pytest.MonkeyPatch) -> AmpradeAgent:
    state = MagicMock()
    state.update_state = AsyncMock()
    state.get_state = AsyncMock(return_value={})
    monkeypatch.setattr(amprade_agent, "state_controller", state)
    monkeypatch.setattr(
        amprade_agent,
        "validate_config",
        lambda: {
            "mode": "paper",
            "active_assets": [],
            "validated_assets": [],
            "ml_gate_enabled": False,
            "lstm_enabled": False,
            "warnings": [],
        },
    )

    async def idle() -> None:
        await asyncio.sleep(3600)

    # skip __init__ so no exchange or database is opened
    a = AmpradeAgent.__new__(AmpradeAgent)
    a.running = False
    a.tasks = []
    for name in (
        "market_engine", "news_collector", "news_processor", "ml_engine",
        "risk_engine", "execution_engine", "governance_monitor", "lstm_engine",
    ):
        setattr(a, name, MagicMock(run=idle))
    a.market_engine.stop = AsyncMock()
    a._event_queue_monitor = idle
    a._exhaustion_signal_loop = idle
    return a


async def _assert_stopped(a: AmpradeAgent) -> None:
    await asyncio.sleep(0)
    assert a.running is False
    assert all(t.done() for t in a.tasks)
    a.market_engine.stop.assert_awaited_once()


@pytest.mark.unit
async def test_crash_stops_everything(agent: AmpradeAgent) -> None:
    async def crash() -> None:
        raise RuntimeError("boom")

    agent._telemetry_loop = AsyncMock()
    agent.risk_engine.run = crash
    await asyncio.wait_for(agent.start(), timeout=5)
    await _assert_stopped(agent)


@pytest.mark.unit
async def test_memory_limit_stops_everything(
    agent: AmpradeAgent, monkeypatch: pytest.MonkeyPatch
) -> None:
    process = MagicMock()
    process.memory_info.return_value.rss = 5000 * 1024 * 1024
    monkeypatch.setattr(amprade_agent.psutil, "Process", lambda _pid: process)
    await asyncio.wait_for(agent.start(), timeout=5)
    await _assert_stopped(agent)
