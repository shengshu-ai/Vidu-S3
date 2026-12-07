from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from contextlib import suppress
from typing import cast

from .config import QwenOmniConfig
from .events import ProviderError, QwenEvent, UserSpeechStarted, UserTranscript
from .prompts import compose_instructions
from .protocol import (
    ProtocolMapper,
    build_audio_append,
    build_cancel,
    build_commit,
    build_image_append,
    build_input_audio_clear,
    build_response_create,
    build_session_update,
    build_truncate,
    build_user_message,
)
from .response_context import ContextUpdateError, ResponseContext
from .transport import QwenTransport, TransportClosed, WebSocketTransport

_END = object()


class QwenOmniClient:
    def __init__(
        self,
        config: QwenOmniConfig,
        *,
        transport: QwenTransport | None = None,
    ) -> None:
        self._config = config
        self._transport = transport or WebSocketTransport()
        self._mapper = ProtocolMapper()
        self._events: asyncio.Queue[QwenEvent | object] | None = None
        self._send_lock: asyncio.Lock | None = None
        self._response_lock: asyncio.Lock | None = None
        self._receiver: asyncio.Task[None] | None = None
        self._connected = False
        self._ever_connected = False
        self._stream_finished = False
        self._audio_appended = False
        self._failure: ProviderError | None = None
        self._response_instructions: dict[int, str] = {}
        self._context = (
            ResponseContext() if config.response_context_mode == "conversation-item" else None
        )

    @property
    def config(self) -> QwenOmniConfig:
        return self._config

    @property
    def failure(self) -> ProviderError | None:
        """Return the error that terminated the event stream, or `None` if the stream closed cleanly."""
        return self._failure

    async def connect(self) -> None:
        if self._connected:
            return
        if self._ever_connected:
            raise RuntimeError("a closed client cannot be reconnected; create a new client")
        headers = {"Authorization": f"Bearer {self._config.api_key}"}
        if self._config.disable_data_inspection:
            headers["X-DashScope-DataInspection"] = '{"input":"disable", "output":"disable"}'
        await self._transport.connect(self._config.websocket_url, headers)
        try:
            await self._transport.send_json(build_session_update(self._config))
        except BaseException:
            await self._transport.close()
            raise
        self._connected = True
        self._ever_connected = True
        self._receiver = asyncio.create_task(self._receive_loop(), name="qwen-omni-receiver")

    async def update(self, config: QwenOmniConfig) -> None:
        if not self._connected:
            if self._ever_connected:
                raise RuntimeError("client is closed")
            self._config = config
            self._context = (
                ResponseContext() if config.response_context_mode == "conversation-item" else None
            )
            return
        connection_fields = (
            "api_key",
            "model",
            "region",
            "disable_data_inspection",
            "response_context_mode",
        )
        changed = [
            name
            for name in connection_fields
            if getattr(config, name) != getattr(self._config, name)
        ]
        if changed:
            names = ", ".join(changed)
            raise ValueError(f"cannot update connection-scoped fields while connected: {names}")
        await self._send(build_session_update(config))
        self._config = config

    async def send_audio(self, pcm16: bytes) -> None:
        if not pcm16:
            raise ValueError("pcm16 cannot be empty")
        if len(pcm16) % 2:
            raise ValueError("PCM16 payload length must be even")
        await self._send(build_audio_append(pcm16))
        self._audio_appended = True

    async def send_image(self, jpeg: bytes) -> None:
        if not jpeg:
            raise ValueError("jpeg cannot be empty")
        if not self._audio_appended:
            raise RuntimeError("Qwen image input requires preceding audio in the current buffer")
        await self._send(build_image_append(jpeg))

    async def clear_input_audio(self) -> None:
        """Clear buffered provider input audio that has not yet been committed to a turn to prevent
        stale audio tails from being re-segmented."""
        await self._send(build_input_audio_clear())
        self._audio_appended = False

    async def commit(self) -> None:
        commit, create_response = build_commit()
        if self._context is None:
            async with self._send_lock_instance():
                self._require_connected()
                await self._write(commit)
                await self._write(create_response)
        else:
            async with self._response_lock_instance():
                generation = await self._prepare_context(turn_id=None, instructions=None)
                async with self._send_lock_instance():
                    self._require_connected()
                    if generation is None or not self._context.is_current(None, generation):
                        return
                    await self._write(commit)
                    await self._write(create_response)
        self._audio_appended = False

    async def create_user_message(self, text: str) -> None:
        normalized = text.strip()
        if not normalized:
            raise ValueError("text cannot be empty")
        await self._send(build_user_message(normalized))

    async def send_text(self, text: str) -> int:
        """Submit a typed user turn through the normal conversation event stream."""
        normalized = text.strip()
        if not normalized:
            raise ValueError("text cannot be empty")
        async with self._send_lock_instance():
            self._require_connected()
            turn_id = self._mapper.begin_local_turn(expect_response=True)
            if self._context is not None:
                self._context.begin_turn(turn_id)
            await self._write(build_user_message(normalized))
            await self._event_queue().put(UserSpeechStarted(turn_id))
            await self._event_queue().put(UserTranscript(normalized, True, turn_id))
        return turn_id

    def reserve_local_turn(self) -> int:
        """Reserve a turn id for app-local consumers such as direct Recap input."""
        self._require_connected()
        return self._mapper.begin_local_turn(expect_response=False)

    def stage_response_instructions(self, *, turn_id: int, instructions: str) -> None:
        """Stage full response instructions and policy for the next explicit response via the default
        override or a replaceable context item."""

        self._require_connected()
        if isinstance(turn_id, bool) or not isinstance(turn_id, int):
            raise TypeError("turn_id must be an integer")
        if turn_id <= 0:
            raise ValueError("turn_id must be positive")
        normalized = str(instructions or "").strip()
        if not normalized:
            raise ValueError("response instructions cannot be blank")
        self._response_instructions[turn_id] = normalized

    async def create_response(self, *, turn_id: int | None = None) -> None:
        routed_instructions = (
            self._response_instructions.pop(turn_id, None) if turn_id is not None else None
        )
        provider_instructions = (
            compose_instructions(
                routed_instructions,
                self._config.policy_text,
            )
            if routed_instructions is not None
            else None
        )
        payload = build_response_create(provider_instructions if self._context is None else None)
        request_event_id = str(payload["event_id"])
        if turn_id is not None:
            self._mapper.expect_response_for_turn(request_event_id, turn_id)
        try:
            if self._context is None:
                await self._send(payload)
            else:
                async with self._response_lock_instance():
                    self._require_connected()
                    generation = await self._prepare_context(
                        turn_id=turn_id, instructions=provider_instructions
                    )
                    async with self._send_lock_instance():
                        self._require_connected()
                        if generation is None or not self._context.is_current(turn_id, generation):
                            self._mapper.discard_response_request(request_event_id)
                            return
                        await self._write(payload)
        except ContextUpdateError:
            self._mapper.discard_response_request(request_event_id)
            raise
        except BaseException:
            self._mapper.discard_response_request(request_event_id)
            if turn_id is not None and routed_instructions is not None:
                self._response_instructions.setdefault(turn_id, routed_instructions)
            raise

    async def _prepare_context(
        self, *, turn_id: int | None, instructions: str | None
    ) -> int | None:
        if self._context is None:
            return 0
        try:
            return await self._context.prepare(
                turn_id=turn_id, instructions=instructions, write=self._send
            )
        except ContextUpdateError as exc:
            if self._connected:
                await self._fail(ProviderError(code="context_update_failed", message=str(exc)))
                await self.close()
            raise

    async def cancel_response(self) -> None:
        if self._context is not None:
            self._context.invalidate()
        await self._send(build_cancel())

    async def truncate_response(self, *, item_id: str, audio_end_ms: int) -> None:
        if not item_id.strip():
            raise ValueError("item_id cannot be empty")
        if audio_end_ms < 0:
            raise ValueError("audio_end_ms cannot be negative")
        await self._send(build_truncate(item_id=item_id, audio_end_ms=audio_end_ms))

    async def events(self) -> AsyncIterator[QwenEvent]:
        if not self._ever_connected:
            raise RuntimeError("connect() must be called before events()")
        events = self._event_queue()
        while True:
            event = await events.get()
            if event is _END:
                break
            yield cast(QwenEvent, event)

    async def close(self) -> None:
        if not self._ever_connected:
            return
        self._connected = False
        if self._context is not None:
            self._context.close()
        receiver, self._receiver = self._receiver, None
        if receiver is not None and receiver is not asyncio.current_task():
            receiver.cancel()
            with suppress(asyncio.CancelledError):
                await receiver
        await self._transport.close()
        self._finish_stream()

    async def _send(self, payload: dict[str, object]) -> None:
        async with self._send_lock_instance():
            self._require_connected()
            await self._write(payload)

    async def _write(self, payload: dict[str, object]) -> None:
        """Write to the transport under lock, recording connection failures and terminating the stream
        consistently with read failures."""
        try:
            await self._transport.send_json(payload)
        except TransportClosed as exc:
            if self._connected:
                self._connected = False
                await self._fail(ProviderError(code="connection_closed", message=str(exc)))
                self._finish_stream()
            raise

    def _require_connected(self) -> None:
        if not self._connected:
            raise RuntimeError("client is not connected")

    async def _receive_loop(self) -> None:
        try:
            while self._connected:
                raw = await self._transport.receive_json()
                event = self._mapper.map(raw)
                if self._context is not None:
                    self._context.observe(raw, event)
                if event is not None:
                    await self._event_queue().put(event)
        except asyncio.CancelledError:
            raise
        except TransportClosed as exc:
            if self._connected:
                await self._fail(ProviderError(code="connection_closed", message=str(exc)))
        except Exception as exc:
            if self._connected:
                await self._fail(ProviderError(code="transport_error", message=str(exc)))
        finally:
            self._connected = False
            self._finish_stream()

    async def _fail(self, error: ProviderError) -> None:
        self._failure = error
        await self._event_queue().put(error)

    def _finish_stream(self) -> None:
        if self._context is not None:
            self._context.close()
        if not self._stream_finished:
            self._stream_finished = True
            self._event_queue().put_nowait(_END)

    def _event_queue(self) -> asyncio.Queue[QwenEvent | object]:
        if self._events is None:
            self._events = asyncio.Queue()
        return self._events

    def _send_lock_instance(self) -> asyncio.Lock:
        if self._send_lock is None:
            self._send_lock = asyncio.Lock()
        return self._send_lock

    def _response_lock_instance(self) -> asyncio.Lock:
        if self._response_lock is None:
            self._response_lock = asyncio.Lock()
        return self._response_lock

    async def __aenter__(self) -> QwenOmniClient:
        await self.connect()
        return self

    async def __aexit__(self, *_: object) -> None:
        await self.close()
