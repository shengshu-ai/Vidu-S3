from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator
from typing import Protocol

from director.qwen_omni import ConversationTurns, QwenEvent, UserSpeechStarted
from director.recap.runtime import RecapEvent, RecapRuntime

from .recap_observer import RecapTurnObserver

logger = logging.getLogger(__name__)


class FatalPluginError(RuntimeError):
    """An adapter cannot continue the session without losing accepted input."""

    def __init__(self, message: str, *, source: str) -> None:
        super().__init__(message)
        self.source = source


class EventPlugin(Protocol):
    async def on_event(self, event: object) -> None: ...


class OmniConversationClient(Protocol):
    async def connect(self) -> None: ...

    async def close(self) -> None: ...

    async def events(self) -> AsyncIterator[QwenEvent]: ...

    async def create_response(self, *, turn_id: int | None = None) -> None: ...


async def publish_to_plugins(
    plugins: list[EventPlugin],
    event: object,
    *,
    fail_fast: bool = False,
) -> None:
    if not plugins:
        return
    results = await asyncio.gather(
        *(plugin.on_event(event) for plugin in plugins),
        return_exceptions=not fail_fast,
    )
    if fail_fast:
        return
    for plugin, result in zip(plugins, results):
        if isinstance(result, FatalPluginError):
            raise result
        if isinstance(result, BaseException):
            logger.error(
                "plugin %s failed for %s",
                type(plugin).__name__,
                type(event).__name__,
                exc_info=(type(result), result, result.__traceback__),
            )


class EventOutput(Protocol):
    async def on_event(self, event: RecapEvent) -> None: ...


class RecapDispatchGate:
    """Serialize Recap event fan-out against session termination so an in-flight event completes before
    freeze discards subsequent events."""

    def __init__(self) -> None:
        self._lock = asyncio.Lock()
        self._frozen = False

    async def dispatch(
        self,
        event: RecapEvent,
        output: EventOutput,
        plugins: list[EventPlugin],
    ) -> bool:
        async with self._lock:
            if self._frozen:
                return False
            await asyncio.gather(
                output.on_event(event),
                publish_to_plugins(plugins, event),
            )
            return True

    async def freeze(self) -> None:
        """Wait for accepted fan-out to finish, then reject all future events."""
        async with self._lock:
            self._frozen = True


async def bridge(
    qwen: OmniConversationClient,
    recap: RecapRuntime,
    plugins: list[EventPlugin],
) -> None:
    turns = ConversationTurns(RecapTurnObserver(recap), qwen)
    async for event in qwen.events():
        if isinstance(event, UserSpeechStarted):
            await turns.handle(event)
            await publish_to_plugins(plugins, event)
        else:
            await publish_to_plugins(plugins, event)
            await turns.handle(event)


async def forward_recap(
    recap: RecapRuntime,
    output: EventOutput,
    plugins: list[EventPlugin],
    *,
    gate: RecapDispatchGate | None = None,
) -> None:
    gate = gate or RecapDispatchGate()
    async for event in recap.events():
        await gate.dispatch(event, output, plugins)


async def run_service(
    qwen: OmniConversationClient,
    recap: RecapRuntime,
    output: EventOutput,
    plugins: list[EventPlugin] | None = None,
) -> None:
    plugins = plugins or []
    await recap.start()
    bridge_task: asyncio.Task[None] | None = None
    forward_task: asyncio.Task[None] | None = None
    try:
        await qwen.connect()
        bridge_task = asyncio.create_task(bridge(qwen, recap, plugins))
        forward_task = asyncio.create_task(forward_recap(recap, output, plugins))
        done, _ = await asyncio.wait(
            {bridge_task, forward_task},
            return_when=asyncio.FIRST_COMPLETED,
        )
        for task in done:
            task.result()
    finally:
        await qwen.close()
        await recap.close()
        tasks = [task for task in (bridge_task, forward_task) if task is not None]
        if tasks:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
