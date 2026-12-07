from __future__ import annotations

import asyncio
import time
from collections.abc import Awaitable, Callable
from contextlib import suppress
from typing import Protocol


class TurnSequencer:
    """Allow only results newer than the latest emitted turn."""

    def __init__(self) -> None:
        self._latest = 0

    @property
    def latest(self) -> int:
        return self._latest

    def admit(self, turn_id: int) -> bool:
        if turn_id <= self._latest:
            return False
        self._latest = turn_id
        return True


class Clock(Protocol):
    def monotonic(self) -> float: ...

    async def sleep(self, seconds: float) -> None: ...


class SystemClock:
    def monotonic(self) -> float:
        return time.monotonic()

    async def sleep(self, seconds: float) -> None:
        await asyncio.sleep(seconds)


class RepeatingIdleTimer:
    def __init__(
        self,
        *,
        interval: float,
        repeat: bool,
        callback: Callable[[float], Awaitable[None]],
        clock: Clock,
    ) -> None:
        self._interval = interval
        self._repeat = repeat
        self._callback = callback
        self._clock = clock
        self._generation = 0
        self._task: asyncio.Task[None] | None = None
        self._closed = False

    def reset(self) -> None:
        if self._closed:
            raise RuntimeError("idle timer is closed")
        self._generation += 1
        if self._task is not None:
            self._task.cancel()
        generation = self._generation
        self._task = asyncio.create_task(
            self._run(generation),
            name="recap-idle",
        )

    async def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._generation += 1
        task, self._task = self._task, None
        if task is not None:
            task.cancel()
            with suppress(asyncio.CancelledError):
                await task

    async def _run(self, generation: int) -> None:
        while True:
            await self._clock.sleep(self._interval)
            if self._closed or generation != self._generation:
                return
            await self._callback(self._clock.monotonic())
            if not self._repeat:
                return
