"""
AgentRuntime — singleton holder + lifecycle manager for the AmpradeAgent.

Decouples FastAPI request lifecycle from the long-running asyncio agent so
that requests can stop/start the agent without restarting the web server.
"""
from __future__ import annotations

import asyncio
from typing import Optional

from amprade_agent import AmpradeAgent
from utils.logger import get_logger

logger = get_logger("agent_runtime")


class AgentRuntime:
    """
    Wraps the AmpradeAgent in a controllable lifecycle.

    Usage from a FastAPI startup event:
        runtime = AgentRuntime.instance()
        await runtime.start()

    The AmpradeAgent is created lazily so importing this module does not
    spin up exchange clients.
    """

    _instance: Optional["AgentRuntime"] = None

    def __init__(self) -> None:
        self.agent: Optional[AmpradeAgent] = None
        self._task: Optional[asyncio.Task] = None
        self._lock = asyncio.Lock()

    @classmethod
    def instance(cls) -> "AgentRuntime":
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    @property
    def is_running(self) -> bool:
        return self.agent is not None and self.agent.running

    async def start(self) -> dict:
        async with self._lock:
            if self.is_running:
                return {"ok": False, "msg": "Agent already running"}

            self.agent = AmpradeAgent()
            self._task = asyncio.create_task(
                self._run_safe(),
                name="amprade-agent-main",
            )
            logger.info("AgentRuntime: agent started")
            return {"ok": True, "msg": "Agent started"}

    async def _run_safe(self) -> None:
        """Wrapper around agent.start() that swallows CancelledError gracefully."""
        try:
            await self.agent.start()  # type: ignore[union-attr]
        except asyncio.CancelledError:
            logger.info("AgentRuntime: agent task cancelled")
        except Exception as exc:
            logger.critical(f"AgentRuntime: agent crashed: {exc}", exc_info=True)

    async def stop(self) -> dict:
        async with self._lock:
            if not self.is_running or self.agent is None:
                return {"ok": False, "msg": "Agent not running"}

            try:
                await self.agent.stop()
            except Exception as exc:
                logger.warning(f"AgentRuntime: stop() raised {exc}")

            if self._task is not None:
                self._task.cancel()
                try:
                    await asyncio.wait_for(self._task, timeout=5.0)
                except (asyncio.TimeoutError, asyncio.CancelledError):
                    pass
                self._task = None

            self.agent = None
            logger.info("AgentRuntime: agent stopped")
            return {"ok": True, "msg": "Agent stopped"}

    def get_agent(self) -> Optional[AmpradeAgent]:
        return self.agent
