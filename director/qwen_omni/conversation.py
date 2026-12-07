from __future__ import annotations

import asyncio
import logging
from typing import Protocol

from .events import (
    QwenEvent,
    UserSpeechStarted,
    UserTranscript,
)

logger = logging.getLogger(__name__)


class TurnObserver(Protocol):
    """Protocol for downstream consumers of completed conversation turns."""

    async def on_speech_started(self, *, turn_id: int) -> None: ...

    async def on_user_turn(self, *, turn_id: int, text: str) -> None: ...


class SpokenReplies(Protocol):
    async def create_response(self, *, turn_id: int) -> None: ...


class ConversationTurns:
    """Join Qwen user speech events into coherent conversation turns."""

    def __init__(self, observer: TurnObserver, spoken_replies: SpokenReplies) -> None:
        self._observer = observer
        self._spoken_replies = spoken_replies
        self._latest_turn_id = 0
        self._completed_user_turns: set[int] = set()

    async def handle(self, event: QwenEvent) -> None:
        if isinstance(event, UserSpeechStarted):
            self._latest_turn_id = max(self._latest_turn_id, event.turn_id)
            await self._observer.on_speech_started(turn_id=event.turn_id)
        elif isinstance(event, UserTranscript) and event.final:
            if event.turn_id < self._latest_turn_id or event.turn_id in self._completed_user_turns:
                return
            self._latest_turn_id = event.turn_id
            self._completed_user_turns.add(event.turn_id)
            observer_call = self._observer.on_user_turn(
                turn_id=event.turn_id,
                text=event.text,
            )
            if event.text.strip():
                reply_result, observer_result = await asyncio.gather(
                    self._spoken_replies.create_response(turn_id=event.turn_id),
                    observer_call,
                    return_exceptions=True,
                )
            else:
                (observer_result,) = await asyncio.gather(
                    observer_call,
                    return_exceptions=True,
                )
                reply_result = None
            if isinstance(observer_result, asyncio.CancelledError):
                raise observer_result
            if isinstance(observer_result, Exception):
                logger.error(
                    "Turn observer failed for turn %s",
                    event.turn_id,
                    exc_info=(
                        type(observer_result),
                        observer_result,
                        observer_result.__traceback__,
                    ),
                )
            if isinstance(reply_result, BaseException):
                raise reply_result
