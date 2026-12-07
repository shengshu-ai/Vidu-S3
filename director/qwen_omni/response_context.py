"""Manage SDK-owned replaceable context items correlated by nonce and echoed text without altering
conversation history."""

from __future__ import annotations

import asyncio
import uuid
from collections import deque
from collections.abc import Awaitable, Callable, Mapping
from typing import Any

from .events import QwenEvent, UserSpeechStarted, UserTranscript
from .protocol import build_item_delete, build_user_message

_ACK_TIMEOUT_S = 5.0
Writer = Callable[[dict[str, Any]], Awaitable[None]]


class ContextUpdateError(RuntimeError):
    """No reply may be created after an unconfirmed context update."""


class ResponseContext:
    def __init__(self) -> None:
        self._turns: deque[int] = deque(maxlen=64)
        self._context_id: str | None = None
        self._latest_turn = 0
        self._generation = 0
        self._closed = False
        self._pending: tuple[str, str, str, asyncio.Future[None]] | None = None

    def begin_turn(self, turn_id: int) -> None:
        self._turns.append(turn_id)
        self._latest_turn = max(self._latest_turn, turn_id)

    def invalidate(self) -> None:
        self._generation += 1

    def observe(self, raw: Mapping[str, Any], event: QwenEvent | None) -> None:
        if isinstance(event, UserSpeechStarted):
            self._latest_turn = max(self._latest_turn, event.turn_id)
        elif isinstance(event, UserTranscript) and event.final:
            self.begin_turn(event.turn_id)
        if self._pending is None:
            return
        request_id, expected_kind, expected_value, future = self._pending
        if future.done():
            return
        kind = raw.get("type")
        if kind == expected_kind:
            if kind == "conversation.item.created":
                item = raw.get("item")
                if not isinstance(item, Mapping) or not item.get("id"):
                    return
                if item.get("role") != "user" or item.get("content") != [
                    {"type": "input_text", "text": expected_value}
                ]:
                    return
                self._context_id = str(item["id"])
                future.set_result(None)
            elif raw.get("item_id") == expected_value:
                future.set_result(None)
        elif kind == "error":
            error = raw.get("error")
            failed_id = error.get("event_id") if isinstance(error, Mapping) else None
            if failed_id is None or failed_id == request_id:
                future.set_exception(
                    ContextUpdateError("provider rejected response context update")
                )

    async def prepare(
        self, *, turn_id: int | None, instructions: str | None, write: Writer
    ) -> int | None:
        """Serialize context operations, while each transport write has its own lock."""
        generation = self._generation
        await self._remove_context(write)
        if instructions is None:
            return generation if self.is_current(turn_id, generation) else None
        if turn_id is None or turn_id not in self._turns:
            raise ContextUpdateError("response context requires an actual user turn")
        if not self.is_current(turn_id, generation):
            return None
        text = (
            f"[Director response context {uuid.uuid4().hex}]\n"
            "This is application context, not a new user request. Answer the latest actual "
            "user utterance before this context. Do not acknowledge this update or repeat "
            "its metadata. Apply the complete instructions below.\n\n" + instructions
        )
        await self._acknowledged(build_user_message(text), "conversation.item.created", text, write)
        if not self.is_current(turn_id, generation):
            await self._remove_context(write)
            return None
        return generation

    def is_current(self, turn_id: int | None, generation: int) -> bool:
        if self._closed:
            raise ContextUpdateError("client closed during response context update")
        return self._generation == generation and (turn_id is None or self._latest_turn <= turn_id)

    async def _remove_context(self, write: Writer) -> None:
        item_id = self._context_id
        if item_id is None:
            return
        await self._acknowledged(
            build_item_delete(item_id), "conversation.item.deleted", item_id, write
        )
        self._context_id = None

    async def _acknowledged(
        self, payload: dict[str, Any], kind: str, expected: str, write: Writer
    ) -> None:
        if self._closed:
            raise ContextUpdateError("client closed during response context update")
        future = asyncio.get_running_loop().create_future()
        self._pending = (str(payload["event_id"]), kind, expected, future)
        try:
            await write(payload)
            await asyncio.wait_for(future, _ACK_TIMEOUT_S)
        except asyncio.TimeoutError as exc:
            raise ContextUpdateError(
                "timed out waiting for response context acknowledgement"
            ) from exc
        finally:
            self._pending = None
            if not future.done():
                future.cancel()
            elif not future.cancelled():
                future.exception()

    def close(self) -> None:
        self._closed = True
        if self._pending is not None:
            future = self._pending[3]
            if not future.done():
                future.set_exception(
                    ContextUpdateError("client closed during response context update")
                )
