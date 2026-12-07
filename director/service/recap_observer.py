"""Forward Qwen speech and transcript turn events to the Recap runtime."""

from __future__ import annotations

from director.recap.runtime import RecapRuntime


class RecapTurnObserver:
    """Observer that forwards Qwen speech and transcript turn events to a Recap
    runtime.
    """

    def __init__(self, recap: RecapRuntime) -> None:
        self._recap = recap

    async def on_speech_started(self, *, turn_id: int) -> None:
        await self._recap.notify_speech_started(turn_id=turn_id)

    async def on_user_turn(self, *, turn_id: int, text: str) -> None:
        await self._recap.submit_transcript(turn_id=turn_id, text=text)


__all__ = ["RecapTurnObserver"]
