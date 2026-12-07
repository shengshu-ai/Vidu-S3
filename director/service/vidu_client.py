from __future__ import annotations

import asyncio
import json
import logging
import math
import os
import ssl
from collections import OrderedDict
from collections.abc import AsyncIterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal, Union
from uuid import uuid4

import websockets
from director.recap.reference.references import (
    DEFAULT_R2V_MAIN_CACHE_POLICY,
    R2VMainCachePolicy,
    validate_r2v_main_cache_policy,
)
from websockets.exceptions import ConnectionClosed

from .burst_audio_timeline import BurstAudioTimeline

REALTIME_PROTOCOL = "vidu.realtime-inference"
REALTIME_VERSION = 1
_MEDIA_TYPES = {"media.audio", "media.video"}
_PROMPT_QUEUE_HISTORY_LIMIT = 256
_ENGINE_INPUT_QUANTUM_MS = 500
DEFAULT_REFERENCE_ACK_TIMEOUT_S = 120.0
logger = logging.getLogger(__name__)


class ViduProtocolError(RuntimeError):
    """The inference engine sent a malformed or invalidly ordered message."""


class ViduReferenceAckTimeout(TimeoutError):
    """Raised when the inference engine fails to acknowledge a reference boundary within the timeout,
    after the client has closed the connection."""

    def __init__(self, revision: int, timeout_s: float) -> None:
        self.revision = revision
        self.timeout_s = timeout_s
        super().__init__(
            f"timed out waiting for reference revision {revision}: no Vidu "
            f"acknowledgement within {timeout_s:g} s; the inference connection was closed"
        )


def _validate_reference_ack_timeout(value: object) -> None:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value <= 0
    ):
        raise ValueError("reference_ack_timeout_s must be positive and finite")


@dataclass(frozen=True)
class ViduReferenceImage:
    content_type: str
    data: bytes

    def __post_init__(self) -> None:
        if not self.content_type.startswith("image/"):
            raise ValueError("reference image content_type must start with image/")
        if not self.data:
            raise ValueError("reference image data cannot be empty")


@dataclass(frozen=True)
class ViduReferenceQueueAppend:
    reference_id: str
    reference_kind: Literal["object", "garment", "background"]
    image: ViduReferenceImage

    def __post_init__(self) -> None:
        if not self.reference_id.strip():
            raise ValueError("reference id cannot be blank")


@dataclass(frozen=True)
class ViduReferenceQueuePop:
    reference_id: str

    def __post_init__(self) -> None:
        if not self.reference_id.strip():
            raise ValueError("reference id cannot be blank")


ViduReferenceQueueMutation = Union[ViduReferenceQueueAppend, ViduReferenceQueuePop]


@dataclass(frozen=True)
class ViduMessage:
    kind: Literal["audio", "video"]
    epoch: int
    pts_ms: int
    payload: bytes
    queue_revision: int | None = None
    seq: int | None = None
    frame_index: int | None = None
    queue_revision_inferred: bool | None = None


@dataclass(frozen=True)
class ViduPromptApplied:
    revision: int
    epoch: int
    chunk_seq: int
    queue_revision: int | None = None
    boundary_pts_ms: int | None = None


@dataclass(frozen=True)
class ViduPromptFailed:
    revision: int
    epoch: int
    fallback_revision: int
    fallback_chunk_seq: int
    reason: Mapping[str, Any]
    queue_revision: int | None = None


ViduPromptOutcome = Union[ViduPromptApplied, ViduPromptFailed]


@dataclass(frozen=True)
class ViduReferenceApplied:
    revision: int
    action: Literal["replace", "clear", "batch"]
    mode: Literal["i2v", "r2v"]
    epoch: int
    chunk_seq: int
    reference_id: str | None = None
    queue_revision: int | None = None
    active_reference_ids: tuple[str, ...] = ()
    evicted_reference_ids: tuple[str, ...] = ()
    boundary_pts_ms: int | None = None


@dataclass(frozen=True)
class ViduReferenceFailed:
    revision: int
    mode: Literal["i2v", "r2v"]
    reason: Mapping[str, Any]
    reference_id: str | None = None


ViduReferenceOutcome = Union[ViduReferenceApplied, ViduReferenceFailed]


class ViduInferenceClient:
    """Transport adapter for protocol v1 with optional client-owned timing."""

    def __init__(
        self,
        url: str,
        *,
        close_timeout_s: float = 15.0,
        connect_timeout_s: float = 15.0,
        operation_timeout_s: float | None | Literal["inherit"] = "inherit",
        input_mode: Literal["live", "burst"] = "live",
        headers: Mapping[str, str] | None = None,
        reference_ack_timeout_s: float | Literal["inherit"] = "inherit",
    ) -> None:
        self.url = url
        self.close_timeout_s = close_timeout_s
        self.connect_timeout_s = connect_timeout_s
        if input_mode not in ("live", "burst"):
            raise ValueError("input_mode must be live or burst")
        self.input_mode = input_mode
        self._burst_timeline: BurstAudioTimeline | None = None
        if operation_timeout_s != "inherit" and operation_timeout_s is not None:
            if (
                isinstance(operation_timeout_s, bool)
                or not isinstance(operation_timeout_s, (int, float))
                or not math.isfinite(operation_timeout_s)
                or operation_timeout_s <= 0
            ):
                raise ValueError("operation_timeout_s must be positive and finite, or None")
        self.operation_timeout_s = (
            close_timeout_s if operation_timeout_s == "inherit" else operation_timeout_s
        )
        self._accept_timeout_s = (
            connect_timeout_s if operation_timeout_s == "inherit" else operation_timeout_s
        )
        if reference_ack_timeout_s != "inherit":
            _validate_reference_ack_timeout(reference_ack_timeout_s)
            self.reference_ack_timeout_s = float(reference_ack_timeout_s)
        elif self.operation_timeout_s is not None:
            self.reference_ack_timeout_s = float(self.operation_timeout_s)
        else:
            self.reference_ack_timeout_s = DEFAULT_REFERENCE_ACK_TIMEOUT_S
        self._headers = dict(headers or {})
        self._websocket: Any = None
        self._last_written_prompt_revision: int | None = None
        self._write_lock: asyncio.Lock | None = None
        self._interrupt_lock: asyncio.Lock | None = None
        self._messages: asyncio.Queue[ViduMessage | BaseException | None] | None = None
        self._prompt_outcomes: asyncio.Queue[ViduPromptOutcome | BaseException | None] | None = None
        self._media_ready = False
        self._reference_waiters: dict[int, asyncio.Future[ViduReferenceOutcome]] = {}
        self._reference_preparations: dict[str, asyncio.Future[dict[str, Any]]] = {}
        self.reference_preparation = False
        self._prompt_queue_revisions: OrderedDict[int, int] = OrderedDict()
        self._prompt_history_started = False
        self._reader_task: asyncio.Task[None] | None = None
        self._accepted: asyncio.Event | None = None
        self._interrupted: asyncio.Event | None = None
        self._completed: asyncio.Event | None = None
        self._media_drained: asyncio.Event | None = None
        self._remote_closed: asyncio.Event | None = None
        self._ack_waiters: dict[int, asyncio.Event] = {}
        self._seen_acks: set[int] = set()
        self._pending_media = 0
        self._current_epoch = 0
        self._reference_queue_revision = 0
        self._next_seq = 0
        self._audio_input_positions: dict[int, tuple[int, int]] = {}
        self._epoch_input_origin_ms: dict[int, int] = {}
        self._closing = False
        self._finished = False
        self._ready_error: BaseException | None = None
        self._connection_id = 0
        self._closing_connection: asyncio.Event | None = None

    @property
    def media_ready(self) -> bool:
        return self._media_ready

    @property
    def last_written_prompt_revision(self) -> int | None:
        """Last complete Prompt envelope written, independent of engine acknowledgement."""
        return self._last_written_prompt_revision

    async def connect(
        self,
        *,
        session_id: str,
        reference_image: ViduReferenceImage,
        initial_prompt: Mapping[str, Any],
    ) -> None:
        if self._closing_connection is not None:
            await self._closing_connection.wait()
        if self._websocket is not None:
            raise RuntimeError("Vidu inference client is already connected")
        self._connection_id += 1
        self._last_written_prompt_revision = None
        connection_id = self._connection_id
        self._messages = asyncio.Queue()
        self._prompt_outcomes = asyncio.Queue()
        self._media_ready = False
        self._ready_error = None
        self._current_epoch = 0
        self._next_seq = 0
        self._audio_input_positions = {}
        self._epoch_input_origin_ms = {}
        self._closing = False
        self._finished = False
        self._ack_waiters = {}
        self._seen_acks = set()
        self._reference_waiters = {}
        self._reference_preparations = {}
        self.reference_preparation = False
        self._pending_media = 0
        self._reference_queue_revision = 0
        self._prompt_queue_revisions = OrderedDict()
        self._prompt_history_started = False
        self._accepted = asyncio.Event()
        self._interrupted = asyncio.Event()
        self._completed = asyncio.Event()
        self._media_drained = asyncio.Event()
        self._media_drained.set()
        self._remote_closed = asyncio.Event()
        self._write_lock = asyncio.Lock()
        self._interrupt_lock = asyncio.Lock()
        connect_options: dict[str, Any] = {
            "max_size": None,
            "open_timeout": self.connect_timeout_s,
            "ping_timeout": max(20.0, self.connect_timeout_s),
        }
        if self._headers:
            connect_options["additional_headers"] = self._headers
        if self.url.startswith("wss://") and os.environ.get(
            "DIRECTOR_VIDU_SSL_INSECURE", ""
        ).strip().lower() in {"1", "true", "yes", "on"}:
            connect_options["ssl"] = ssl._create_unverified_context()
        self._websocket = await websockets.connect(self.url, **connect_options)
        self._reader_task = asyncio.create_task(
            self._read_messages(),
            name=f"vidu-inference-reader-{session_id}",
        )
        try:
            await self._send_envelope(
                {
                    "type": "session.create",
                    "input_mode": self.input_mode,
                    "prompt": dict(initial_prompt),
                    "image": {
                        "content_type": reference_image.content_type,
                        "byte_length": len(reference_image.data),
                    },
                    "metadata": {"session_id": session_id},
                },
                reference_image.data,
            )
            self._last_written_prompt_revision = 0
            await asyncio.wait_for(
                self._wait_until_accepted(),
                timeout=self._accept_timeout_s,
            )
            if self.input_mode == "burst":
                self._burst_timeline = BurstAudioTimeline(
                    self._push_timestamped_pcm, on_error=self._burst_failed
                )
                await self._burst_timeline.start()
        except asyncio.TimeoutError as exc:
            await self._abort(connection_id=connection_id)
            raise TimeoutError("timed out waiting for Vidu session acceptance") from exc
        except BaseException:
            await self._abort(connection_id=connection_id)
            raise

    async def push_pcm(self, pcm24k_s16le: bytes) -> None:
        if len(pcm24k_s16le) % 2:
            raise ValueError("PCM16 payload length must be even")
        if not pcm24k_s16le:
            return
        self._require_connected()
        if self._burst_timeline is not None:
            await self._burst_timeline.append(pcm24k_s16le)
        else:
            await self._push_pcm(pcm24k_s16le)

    async def wait_for_audio_playback(self) -> None:
        """Wait for accepted burst speech to reach the media consumer."""
        self._require_connected()
        if self._burst_timeline is not None:
            await self._burst_timeline.wait_for_playback()

    async def _push_timestamped_pcm(self, pts_ms: int, payload: bytes) -> None:
        await self._push_pcm(payload, pts_ms=pts_ms)

    async def _push_pcm(self, pcm24k_s16le: bytes, *, pts_ms: int | None = None) -> None:
        self._require_connected()
        connection_id = self._connection_id
        ack_waiters = self._ack_waiters
        seen_acks = self._seen_acks
        seq = self._next_seq
        self._next_seq += 1
        ack = asyncio.Event()
        ack_waiters[seq] = ack
        if pts_ms is not None:
            self._audio_input_positions[seq] = (self._current_epoch, pts_ms)
        try:
            await self._send_envelope(
                {
                    "type": "audio.append",
                    "seq": seq,
                    **({"pts_ms": pts_ms} if pts_ms is not None else {}),
                },
                pcm24k_s16le,
            )
            if seq in seen_acks:
                seen_acks.remove(seq)
                return
            await self._wait_for_event(ack, connection_id=connection_id)
        finally:
            ack_waiters.pop(seq, None)

    async def update_prompt(self, revision: int, prompt: Mapping[str, Any]) -> None:
        if revision <= 0:
            raise ValueError("prompt revision must be greater than zero")
        websocket = self._require_connected()
        connection_id = self._connection_id
        prompt_queue_revisions = self._prompt_queue_revisions
        assert self._write_lock is not None
        encoded = json.dumps(
            {"type": "prompt.update", "revision": revision, "prompt": dict(prompt)},
            ensure_ascii=False,
            separators=(",", ":"),
        )
        async with self._write_lock:
            self._require_connected(connection_id=connection_id)
            self._prompt_history_started = True
            prompt_queue_revisions[revision] = self._reference_queue_revision
            prompt_queue_revisions.move_to_end(revision)
            if len(prompt_queue_revisions) > _PROMPT_QUEUE_HISTORY_LIMIT:
                prompt_queue_revisions.popitem(last=False)
            try:
                await websocket.send(encoded)
                self._last_written_prompt_revision = revision
            except BaseException:
                prompt_queue_revisions.pop(revision, None)
                raise

    async def replace_reference(
        self,
        revision: int,
        *,
        reference_id: str,
        reference_kind: str,
        reference_image: ViduReferenceImage,
        prompt: Mapping[str, Any],
        main_cache_policy: R2VMainCachePolicy = DEFAULT_R2V_MAIN_CACHE_POLICY,
    ) -> ViduReferenceOutcome:
        main_cache_policy = validate_r2v_main_cache_policy(main_cache_policy)
        if not reference_id.strip():
            raise ValueError("reference id cannot be blank")
        if reference_kind not in {"object", "garment", "background"}:
            raise ValueError(f"unsupported reference kind: {reference_kind!r}")
        return await self._send_reference_control(
            revision,
            {
                "type": "reference.replace",
                "reference": {
                    "id": reference_id,
                    "kind": reference_kind,
                    "image": {
                        "content_type": reference_image.content_type,
                        "byte_length": len(reference_image.data),
                    },
                },
                "prompt": dict(prompt),
                "main_cache_policy": main_cache_policy,
            },
            payload=reference_image.data,
        )

    async def clear_reference(
        self,
        revision: int,
        *,
        prompt: Mapping[str, Any],
        main_cache_policy: R2VMainCachePolicy = DEFAULT_R2V_MAIN_CACHE_POLICY,
    ) -> ViduReferenceOutcome:
        main_cache_policy = validate_r2v_main_cache_policy(main_cache_policy)
        return await self._send_reference_control(
            revision,
            {
                "type": "reference.clear",
                "prompt": dict(prompt),
                "main_cache_policy": main_cache_policy,
            },
        )

    async def mutate_reference_queue(
        self,
        revision: int,
        *,
        mutations: Sequence[ViduReferenceQueueMutation],
        prompt: Mapping[str, Any],
        main_cache_policy: R2VMainCachePolicy = DEFAULT_R2V_MAIN_CACHE_POLICY,
        base_queue_revision: int | None = None,
        expected_queue_revision: int | None = None,
    ) -> ViduReferenceOutcome:
        """Send one atomic append/pop batch and its combined prompt boundary."""

        main_cache_policy = validate_r2v_main_cache_policy(main_cache_policy)
        if not mutations:
            raise ValueError("reference queue batch cannot be empty")
        if base_queue_revision is None and expected_queue_revision is not None:
            raise ValueError("expected_queue_revision requires base_queue_revision")
        if base_queue_revision is not None and (
            base_queue_revision < 0 or expected_queue_revision != base_queue_revision + 1
        ):
            raise ValueError("reference queue batch revisions must advance by exactly one")
        headers = []
        payload_parts = []
        byte_offset = 0
        for mutation in mutations:
            if isinstance(mutation, ViduReferenceQueueAppend):
                data = mutation.image.data
                headers.append(
                    {
                        "type": "reference.append",
                        "reference": {
                            "id": mutation.reference_id,
                            "kind": mutation.reference_kind,
                            "image": {
                                "content_type": mutation.image.content_type,
                                "byte_offset": byte_offset,
                                "byte_length": len(data),
                            },
                        },
                    }
                )
                payload_parts.append(data)
                byte_offset += len(data)
            elif isinstance(mutation, ViduReferenceQueuePop):
                headers.append(
                    {
                        "type": "reference.pop",
                        "reference_id": mutation.reference_id,
                    }
                )
            else:
                raise TypeError(
                    "queue mutations must be ViduReferenceQueueAppend or ViduReferenceQueuePop"
                )
        return await self._send_reference_control(
            revision,
            {
                "type": "reference.batch",
                "mutations": headers,
                "prompt": dict(prompt),
                "main_cache_policy": main_cache_policy,
                **(
                    {
                        "base_queue_revision": base_queue_revision,
                        "expected_queue_revision": expected_queue_revision,
                    }
                    if base_queue_revision is not None
                    else {}
                ),
            },
            payload=b"".join(payload_parts) or None,
        )

    async def interrupt(self) -> None:
        self._require_connected()
        assert self._interrupted is not None
        connection_id = self._connection_id
        interrupted = self._interrupted
        async with self._interrupt_lock:
            self._require_connected(connection_id=connection_id)
            timeline = self._burst_timeline
            try:
                if timeline is not None:
                    await timeline.pause()
                interrupted.clear()
                await self._send_json({"type": "session.interrupt"})
                await self._wait_for_event(interrupted, connection_id=connection_id)
                if timeline is not None:
                    await timeline.resume(epoch=self._current_epoch)
            except BaseException:
                if timeline is not None:
                    await self._abort(connection_id=connection_id)
                raise

    async def finish(self) -> None:
        self._require_connected()
        assert self._completed is not None
        assert self._media_drained is not None
        connection_id = self._connection_id
        completed, media_drained = self._completed, self._media_drained
        try:
            if self._burst_timeline is not None:
                await self._burst_timeline.finish()
            await self._send_json({"type": "session.finish"})
            await self._wait_for_event(completed, connection_id=connection_id)
            await asyncio.wait_for(
                media_drained.wait(),
                timeout=self.close_timeout_s,
            )
        except asyncio.TimeoutError as exc:
            await self._abort(connection_id=connection_id)
            raise TimeoutError("timed out waiting for Vidu media drain") from exc
        except BaseException:
            await self._abort(connection_id=connection_id)
            raise
        if connection_id == self._connection_id:
            self._finished = True
        await self._abort(connection_id=connection_id)

    async def close(self) -> None:
        if self._closing_connection is not None:
            await self._closing_connection.wait()
            return
        if self._websocket is None:
            return
        connection_id = self._connection_id
        if not self._closing and not self._finished:
            self._closing = True
            try:
                await self._send_json({"type": "session.cancel"})
            except (ConnectionError, ConnectionClosed, RuntimeError):
                pass
        await self._abort(connection_id=connection_id)

    async def messages(self) -> AsyncIterator[ViduMessage]:
        messages = self._messages
        connection_id = self._connection_id
        if messages is None:
            raise RuntimeError("Vidu inference client is not connected")
        while True:
            message = await messages.get()
            if message is None:
                return
            if isinstance(message, BaseException):
                raise message
            try:
                yield message
            finally:
                try:
                    if (
                        message.kind == "audio"
                        and self._burst_timeline is not None
                        and connection_id == self._connection_id
                    ):
                        try:
                            await self._burst_timeline.observe_audio(
                                epoch=message.epoch,
                                pts_ms=message.pts_ms,
                                samples=len(message.payload) // 4,
                            )
                        except ValueError as exc:
                            error = ViduProtocolError("invalid burst media timeline")
                            self._ready_error = error
                            await self._abort(connection_id=connection_id)
                            raise error from exc
                finally:
                    self._media_delivered(connection_id=connection_id)

    def _burst_failed(self, error: Exception) -> None:
        self._ready_error = error
        if self._messages is not None:
            self._messages.put_nowait(error)
        if self._prompt_outcomes is not None:
            self._prompt_outcomes.put_nowait(error)
        if self._reader_task is not None:
            self._reader_task.cancel()

    async def prompt_outcomes(self) -> AsyncIterator[ViduPromptOutcome]:
        outcomes = self._prompt_outcomes
        if outcomes is None:
            raise RuntimeError("Vidu inference client is not connected")
        while True:
            outcome = await outcomes.get()
            if outcome is None:
                return
            if isinstance(outcome, BaseException):
                raise outcome
            yield outcome

    def _media_delivered(self, *, connection_id: int) -> None:
        if connection_id != self._connection_id:
            return
        if self._media_drained is None:
            return
        self._pending_media -= 1
        if self._pending_media <= 0:
            self._pending_media = 0
            self._media_drained.set()

    async def _wait_until_accepted(self) -> None:
        assert self._accepted is not None
        await self._wait_for_event(
            self._accepted,
            timeout_s=self._accept_timeout_s,
        )
        if self._ready_error is not None:
            raise self._ready_error

    async def _wait_for_event(
        self,
        event: asyncio.Event,
        *,
        timeout_s: float | None | Literal["inherit"] = "inherit",
        connection_id: int | None = None,
    ) -> None:
        if connection_id is not None and connection_id != self._connection_id:
            raise ConnectionError("Vidu inference session was replaced")
        assert self._remote_closed is not None
        if event.is_set():
            return
        event_task = asyncio.create_task(event.wait())
        closed_task = asyncio.create_task(self._remote_closed.wait())
        try:
            done, _ = await asyncio.wait(
                (event_task, closed_task),
                timeout=self.operation_timeout_s if timeout_s == "inherit" else timeout_s,
                return_when=asyncio.FIRST_COMPLETED,
            )
            if not done:
                raise TimeoutError("timed out waiting for Vidu inference event")
            if closed_task in done and not event.is_set():
                raise self._ready_error or ConnectionError("Vidu inference connection closed")
        finally:
            for task in (event_task, closed_task):
                if not task.done():
                    task.cancel()
            await asyncio.gather(event_task, closed_task, return_exceptions=True)

    async def _send_json(self, payload: dict[str, Any]) -> None:
        await self._send(json.dumps(payload, ensure_ascii=False, separators=(",", ":")))

    async def prepare_reference(self, ref_id: str, image: ViduReferenceImage) -> None:
        self._require_connected()
        if not self.reference_preparation:
            raise ValueError("The inference server does not support reference preparation")
        preparation_id = uuid4().hex
        future = asyncio.get_running_loop().create_future()
        waiters = self._reference_preparations
        waiters[preparation_id] = future
        try:
            await self._send_envelope({
                "type": "reference.prepare", "preparation_id": preparation_id,
                "reference_id": ref_id, "content_type": image.content_type,
            }, image.data)
            result = await asyncio.wait_for(future, timeout=45)
            if not result.get("ok"):
                raise ValueError(result.get("error", "Reference preparation failed"))
        finally:
            waiters.pop(preparation_id, None)

    async def discard_prepared_reference(self, ref_id: str) -> None:
        if self.reference_preparation:
            await self._send_json({"type": "reference.discard", "reference_id": ref_id})

    async def _send_reference_control(
        self,
        revision: int,
        header: dict[str, Any],
        *,
        payload: bytes | None = None,
    ) -> ViduReferenceOutcome:
        if revision <= 0:
            raise ValueError("reference revision must be greater than zero")
        self._require_connected()
        connection_id = self._connection_id
        reference_waiters = self._reference_waiters
        if revision in reference_waiters:
            raise ValueError(f"reference revision {revision} is already pending")
        future = asyncio.get_running_loop().create_future()
        reference_waiters[revision] = future
        header = {**header, "revision": revision}
        try:
            if payload is None:
                await self._send_json(header)
            else:
                await self._send_envelope(header, payload)
            self._last_written_prompt_revision = revision
            return await asyncio.wait_for(
                asyncio.shield(future),
                timeout=self.reference_ack_timeout_s,
            )
        except BaseException as exc:
            future.cancel()
            timed_out = (
                ViduReferenceAckTimeout(revision, self.reference_ack_timeout_s)
                if isinstance(exc, asyncio.TimeoutError)
                else None
            )
            if timed_out is not None and connection_id == self._connection_id:
                for consumer in (self._messages, self._prompt_outcomes):
                    if consumer is not None:
                        consumer.put_nowait(timed_out)
            try:
                await self._abort(connection_id=connection_id)
            except Exception:
                logger.exception("Vidu reference transport cleanup failed")
            if timed_out is not None:
                raise timed_out from exc
            raise
        finally:
            reference_waiters.pop(revision, None)

    async def _send_envelope(self, header: dict[str, Any], payload: bytes) -> None:
        websocket = self._require_connected()
        connection_id = self._connection_id
        assert self._write_lock is not None
        encoded = json.dumps(header, ensure_ascii=False, separators=(",", ":"))
        async with self._write_lock:
            self._require_connected(connection_id=connection_id)
            await websocket.send(encoded)
            await websocket.send(payload)

    async def _send(self, payload: str | bytes) -> None:
        websocket = self._require_connected()
        connection_id = self._connection_id
        assert self._write_lock is not None
        async with self._write_lock:
            self._require_connected(connection_id=connection_id)
            await websocket.send(payload)

    def _require_connected(self, *, connection_id: int | None = None) -> Any:
        if connection_id is not None and connection_id != self._connection_id:
            raise ConnectionError("Vidu inference session was replaced")
        websocket = self._websocket
        if websocket is None:
            raise RuntimeError("Vidu inference client is not connected")
        if self._remote_closed is not None and self._remote_closed.is_set():
            raise self._ready_error or ConnectionError("Vidu inference connection closed")
        return websocket

    async def _read_messages(self) -> None:
        pending_header: dict[str, Any] | None = None
        try:
            websocket = self._require_connected()
            async for raw_message in websocket:
                if isinstance(raw_message, str):
                    if pending_header is not None:
                        raise ViduProtocolError(
                            "received JSON header before pending binary payload"
                        )
                    event = self._decode_json(raw_message)
                    self._validate_protocol(event)
                    if event.get("type") in _MEDIA_TYPES:
                        self._payload_length(event)
                        pending_header = event
                    else:
                        await self._handle_control(event)
                    continue

                if pending_header is None:
                    raise ViduProtocolError("received binary payload without a media header")
                payload = bytes(raw_message)
                expected = self._payload_length(pending_header)
                if len(payload) != expected:
                    raise ViduProtocolError(
                        f"binary payload length {len(payload)} does not match {expected}"
                    )
                if (
                    self.input_mode == "burst"
                    and pending_header["type"] == "media.audio"
                    and len(payload) % 4
                ):
                    raise ViduProtocolError("burst media.audio must contain whole 24k samples")
                epoch = self._integer(pending_header, "epoch")
                if epoch >= self._current_epoch:
                    self._current_epoch = epoch
                    assert self._messages is not None
                    self._pending_media += 1
                    assert self._media_drained is not None
                    self._media_drained.clear()
                    await self._messages.put(
                        ViduMessage(
                            kind=("audio" if pending_header["type"] == "media.audio" else "video"),
                            epoch=epoch,
                            pts_ms=self._integer(pending_header, "pts_ms"),
                            payload=payload,
                            queue_revision=(
                                self._integer(pending_header, "queue_revision")
                                if "queue_revision" in pending_header
                                else self._reference_queue_revision
                            ),
                            seq=(
                                self._integer(pending_header, "seq")
                                if "seq" in pending_header
                                else None
                            ),
                            frame_index=(
                                self._integer(pending_header, "frame_index")
                                if "frame_index" in pending_header
                                else None
                            ),
                            queue_revision_inferred="queue_revision" not in pending_header,
                        )
                    )
                pending_header = None

            if pending_header is not None:
                raise ViduProtocolError("connection closed before pending binary payload")
        except asyncio.CancelledError:
            raise
        except BaseException as exc:
            expected_close = isinstance(exc, ConnectionClosed) and (
                self._closing
                or self._finished
                or self._closing_connection is not None
                or (self._completed is not None and self._completed.is_set())
            )
            if not expected_close:
                self._ready_error = exc
                if self._messages is not None:
                    await self._messages.put(exc)
                if self._prompt_outcomes is not None:
                    await self._prompt_outcomes.put(exc)
        finally:
            if self._burst_timeline is not None:
                await self._burst_timeline.close(
                    error=self._ready_error or ConnectionError("Vidu inference connection closed")
                )
            if self._accepted is not None and not self._accepted.is_set():
                self._ready_error = self._ready_error or ViduProtocolError(
                    "connection closed before session was accepted"
                )
            for waiter in (*self._reference_waiters.values(), *self._reference_preparations.values()):
                if not waiter.done():
                    waiter.set_exception(
                        self._ready_error or ConnectionError("Vidu inference connection closed")
                    )
            if self._remote_closed is not None:
                self._remote_closed.set()
            if self._accepted is not None:
                self._accepted.set()
            if self._messages is not None:
                await self._messages.put(None)
            if self._prompt_outcomes is not None:
                await self._prompt_outcomes.put(None)

    def _boundary_pts_ms(self, epoch: int, chunk_seq: int) -> int | None:
        origin = self._epoch_input_origin_ms.get(epoch)
        if origin is None:
            return None
        return origin + _ENGINE_INPUT_QUANTUM_MS * chunk_seq

    async def _handle_control(self, event: dict[str, Any]) -> None:
        event_type = event.get("type")
        if event_type == "session.accepted":
            self._media_ready = True
            self.reference_preparation = event.get("reference_preparation") is True
            assert self._accepted is not None
            self._accepted.set()
        elif event_type == "audio.ack":
            seq = self._integer(event, "seq")
            position = self._audio_input_positions.pop(seq, None)
            if position is not None:
                self._epoch_input_origin_ms.setdefault(*position)
            waiter = self._ack_waiters.get(seq)
            if waiter is not None:
                waiter.set()
            elif seq >= self._next_seq:
                self._seen_acks.add(seq)
        elif event_type == "session.interrupted":
            epoch = self._integer(event, "epoch")
            if epoch < self._current_epoch:
                raise ViduProtocolError("session.interrupted epoch went backwards")
            self._current_epoch = epoch
            assert self._interrupted is not None
            self._interrupted.set()
        elif event_type == "session.failed":
            raise RuntimeError(str(event.get("reason") or "Vidu inference session failed"))
        elif event_type == "session.completed":
            assert self._completed is not None
            self._completed.set()
        elif event_type == "prompt.applied":
            assert self._prompt_outcomes is not None
            revision = self._integer(event, "revision")
            await self._prompt_outcomes.put(
                ViduPromptApplied(
                    revision=revision,
                    epoch=self._integer(event, "epoch"),
                    chunk_seq=self._integer(event, "chunk_seq"),
                    queue_revision=(
                        self._prompt_queue_revisions.get(revision)
                        if self._prompt_history_started
                        else self._reference_queue_revision
                    ),
                    boundary_pts_ms=self._boundary_pts_ms(
                        self._integer(event, "epoch"), self._integer(event, "chunk_seq")
                    ),
                )
            )
        elif event_type == "prompt.failed":
            reason = event.get("reason")
            if not isinstance(reason, Mapping):
                raise ViduProtocolError("prompt.failed reason must be an object")
            assert self._prompt_outcomes is not None
            revision = self._integer(event, "revision")
            await self._prompt_outcomes.put(
                ViduPromptFailed(
                    revision=revision,
                    epoch=self._integer(event, "epoch"),
                    fallback_revision=self._integer(event, "fallback_revision"),
                    fallback_chunk_seq=self._integer(event, "fallback_chunk_seq"),
                    reason=dict(reason),
                    queue_revision=(
                        self._prompt_queue_revisions.get(revision)
                        if self._prompt_history_started
                        else self._reference_queue_revision
                    ),
                )
            )
        elif event_type == "reference.prepared":
            waiter = self._reference_preparations.get(event.get("preparation_id"))
            if waiter is not None and not waiter.done():
                waiter.set_result(event)
        elif event_type in {"reference.applied", "reference.failed"}:
            revision = self._integer(event, "revision")
            waiter = self._reference_waiters.get(revision)
            if waiter is None or waiter.done():
                raise ViduProtocolError(
                    f"received {event_type} for unknown reference revision {revision}"
                )
            mode = event.get("mode")
            if mode not in {"i2v", "r2v"}:
                raise ViduProtocolError(f"{event_type} mode must be 'i2v' or 'r2v'")
            reference_id = event.get("reference_id")
            if reference_id is not None and not isinstance(reference_id, str):
                raise ViduProtocolError(f"{event_type} reference_id must be a string or null")
            if event_type == "reference.applied":
                action = event.get("action")
                if action not in {"replace", "clear", "batch"}:
                    raise ViduProtocolError(
                        "reference.applied action must be 'replace', 'clear', or 'batch'"
                    )
                queue_revision = None
                active_reference_ids: tuple[str, ...] = ()
                evicted_reference_ids: tuple[str, ...] = ()
                if action == "batch":
                    queue_revision = self._integer(event, "queue_revision")
                    active_reference_ids = self._reference_id_list(
                        event,
                        "active_reference_ids",
                    )
                    evicted_reference_ids = self._reference_id_list(
                        event,
                        "evicted_reference_ids",
                    )
                    self._reference_queue_revision = queue_revision
                applied = ViduReferenceApplied(
                    revision=revision,
                    action=action,
                    mode=mode,
                    epoch=self._integer(event, "epoch"),
                    chunk_seq=self._integer(event, "chunk_seq"),
                    reference_id=reference_id,
                    queue_revision=queue_revision,
                    active_reference_ids=active_reference_ids,
                    evicted_reference_ids=evicted_reference_ids,
                    boundary_pts_ms=self._boundary_pts_ms(
                        self._integer(event, "epoch"), self._integer(event, "chunk_seq")
                    ),
                )
                waiter.set_result(applied)
                if self._prompt_outcomes is not None:
                    await self._prompt_outcomes.put(
                        ViduPromptApplied(
                            revision=applied.revision,
                            epoch=applied.epoch,
                            chunk_seq=applied.chunk_seq,
                            queue_revision=(
                                applied.queue_revision
                                if applied.queue_revision is not None
                                else self._reference_queue_revision
                            ),
                            boundary_pts_ms=applied.boundary_pts_ms,
                        )
                    )
            else:
                reason = event.get("reason")
                if not isinstance(reason, Mapping):
                    raise ViduProtocolError("reference.failed reason must be an object")
                waiter.set_result(
                    ViduReferenceFailed(
                        revision=revision,
                        mode=mode,
                        reason=dict(reason),
                        reference_id=reference_id,
                    )
                )

        if event_type in {
            "prompt.applied",
            "prompt.failed",
            "reference.applied",
            "reference.failed",
        }:
            logger.info(
                "vidu control received type=%s revision=%d",
                event_type,
                self._integer(event, "revision"),
            )

    @staticmethod
    def _decode_json(message: str) -> dict[str, Any]:
        try:
            event = json.loads(message)
        except json.JSONDecodeError as exc:
            raise ViduProtocolError("received invalid JSON") from exc
        if not isinstance(event, dict):
            raise ViduProtocolError("JSON message must be an object")
        return event

    @staticmethod
    def _reference_id_list(
        event: Mapping[str, Any],
        name: str,
    ) -> tuple[str, ...]:
        value = event.get(name)
        if not isinstance(value, list) or not all(
            isinstance(item, str) and item.strip() for item in value
        ):
            raise ViduProtocolError(f"{name} must be a list of non-empty strings")
        if len(set(value)) != len(value):
            raise ViduProtocolError(f"{name} cannot contain duplicate ids")
        return tuple(value)

    @staticmethod
    def _validate_protocol(event: Mapping[str, Any]) -> None:
        if event.get("protocol") != REALTIME_PROTOCOL or event.get("version") != REALTIME_VERSION:
            raise ViduProtocolError("unexpected Vidu inference protocol header")

    @staticmethod
    def _integer(event: Mapping[str, Any], field: str) -> int:
        value = event.get(field)
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ViduProtocolError(f"{field} must be a non-negative integer")
        return value

    @classmethod
    def _payload_length(cls, header: Mapping[str, Any]) -> int:
        if header.get("type") not in _MEDIA_TYPES:
            raise ViduProtocolError("binary payload header must be media.audio or media.video")
        return cls._positive_integer(header, "byte_length")

    @staticmethod
    def _positive_integer(header: Mapping[str, Any], field: str) -> int:
        value = header.get(field)
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ViduProtocolError(f"{field} must be a positive integer")
        return value

    async def _abort(self, *, connection_id: int | None = None) -> None:
        if connection_id is not None and connection_id != self._connection_id:
            return
        if self._closing_connection is not None:
            await self._closing_connection.wait()
            return
        closing = asyncio.Event()
        self._closing_connection = closing
        websocket, self._websocket = self._websocket, None
        try:
            try:
                timeline, self._burst_timeline = self._burst_timeline, None
                if timeline is not None:
                    await timeline.close()
                if websocket is not None:
                    await websocket.close()
            finally:
                reader, self._reader_task = self._reader_task, None
                if reader is not None and reader is not asyncio.current_task():
                    if not reader.done():
                        reader.cancel()
                    await asyncio.gather(reader, return_exceptions=True)
                for waiter in (*self._reference_waiters.values(), *self._reference_preparations.values()):
                    if not waiter.done():
                        waiter.cancel()
                self._reference_waiters.clear()
                self._reference_preparations.clear()
                self._prompt_queue_revisions.clear()
                self._prompt_history_started = False
        finally:
            self._closing_connection = None
            closing.set()


__all__ = [
    "DEFAULT_REFERENCE_ACK_TIMEOUT_S",
    "ViduInferenceClient",
    "ViduMessage",
    "ViduReferenceAckTimeout",
    "ViduReferenceApplied",
    "ViduReferenceFailed",
    "ViduProtocolError",
    "ViduReferenceImage",
    "ViduReferenceOutcome",
    "ViduReferenceQueueAppend",
    "ViduReferenceQueueMutation",
    "ViduReferenceQueuePop",
]
