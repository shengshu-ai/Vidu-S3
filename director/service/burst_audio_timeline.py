"""Bounded caller-owned PCM timeline for the engine's existing burst protocol."""

from __future__ import annotations

import asyncio
import logging
import math
from collections import deque
from collections.abc import Awaitable, Callable

_SAMPLES_PER_MS = 24
_SAMPLE_RATE = 24_000
_BYTES_PER_SAMPLE = 2
logger = logging.getLogger(__name__)


class BurstTimelineClosed(ConnectionError):
    """The owning transport has closed this timeline."""


class BurstTimelineInterrupted(RuntimeError):
    """An explicit interrupt retired this speech generation."""


class BurstAudioTimeline:
    """Pace speech and silence against media credit within a bounded wall-clock lead, binding to the
    running event loop on `start` for a single connection."""

    def __init__(
        self,
        send: Callable[[int, bytes], Awaitable[None]],
        *,
        on_error: Callable[[Exception], None] | None = None,
        lead_ms: int = 1100,
        packet_ms: int = 100,
        capacity_bytes: int = 960_000,
        clock: Callable[[], float] | None = None,
    ) -> None:
        if isinstance(lead_ms, bool) or not isinstance(lead_ms, int) or lead_ms < 600:
            raise ValueError("burst lead must cover at least 600 ms of engine lookahead")
        if (
            isinstance(packet_ms, bool)
            or not isinstance(packet_ms, int)
            or not 0 < packet_ms <= lead_ms
        ):
            raise ValueError("burst packet duration must be positive and within the lead")
        phase_step = math.gcd(packet_ms, 500)
        smallest_positive_phase = (600 - 1) % phase_step + 1
        required_lead = 600 + packet_ms - smallest_positive_phase
        if lead_ms < required_lead:
            raise ValueError(
                f"burst packet phases require at least {required_lead} ms lead "
                "for 600 ms framing before media feedback"
            )
        if (
            isinstance(capacity_bytes, bool)
            or not isinstance(capacity_bytes, int)
            or capacity_bytes < 2
            or capacity_bytes % 2
        ):
            raise ValueError("burst speech capacity must hold complete PCM16 samples")
        self._send = send
        self._on_error = on_error
        self._clock = clock
        self._lead_samples = lead_ms * _SAMPLES_PER_MS
        self._packet_samples = packet_ms * _SAMPLES_PER_MS
        self._capacity_bytes = capacity_bytes
        self._condition: asyncio.Condition | None = None
        self._append_lock: asyncio.Lock | None = None
        self._task: asyncio.Task[None] | None = None
        self._buffer = bytearray()
        self._buffered_bytes = 0
        self._inflight = False
        self._closed = False
        self._finishing = False
        self._paused = False
        self._failure: Exception | None = None
        self._generation = 0
        self._epoch = 0
        self._next_sample = 0
        self._origin_sample = 0
        self._media_end_sample = 0
        self._origin_time = 0.0
        self._accepted_speech = 0
        self._selected_speech = 0
        self._acked_speech = 0
        self._played_speech = 0
        self._playback_marks: deque[tuple[int, int]] = deque()

    async def start(self, *, epoch: int = 0, pts_ms: int = 0) -> None:
        if self._task is not None or self._condition is not None or self._closed:
            raise RuntimeError("burst timeline cannot be restarted")
        self._validate_integer(epoch, "epoch")
        self._validate_integer(pts_ms, "pts_ms")
        loop = asyncio.get_running_loop()
        self._clock = self._clock or loop.time
        self._condition = asyncio.Condition()
        self._append_lock = asyncio.Lock()
        self._epoch = epoch
        self._next_sample = pts_ms * _SAMPLES_PER_MS
        self._reset_credit()
        self._task = asyncio.create_task(self._run(), name="vidu-burst-audio-timeline")

    async def append(self, pcm: bytes) -> None:
        """Accept complete speech payloads within capacity or reject oversized payloads upfront; once
        accepted, bytes are retired only by an explicit interrupt or close."""
        if not isinstance(pcm, bytes) or len(pcm) % _BYTES_PER_SAMPLE:
            raise ValueError("burst input must be bytes containing complete PCM16 samples")
        if len(pcm) > self._capacity_bytes:
            raise ValueError("PCM payload exceeds the complete burst speech capacity")
        condition = self._require_started()
        assert self._append_lock is not None
        generation = self._generation
        async with self._append_lock, condition:
            while True:
                self._check_generation(generation)
                if self._finishing:
                    raise BurstTimelineClosed("burst timeline is finishing")
                if self._buffered_bytes + len(pcm) <= self._capacity_bytes:
                    self._buffer.extend(pcm)
                    self._buffered_bytes += len(pcm)
                    self._accepted_speech += len(pcm)
                    condition.notify_all()
                    return
                await condition.wait()

    async def observe_audio(self, *, epoch: int, pts_ms: int, samples: int) -> None:
        """Grant credit from delivered audio, using its actual 24 kHz sample count."""
        for value, name in ((epoch, "epoch"), (pts_ms, "pts_ms"), (samples, "samples")):
            self._validate_integer(value, name)
        condition = self._require_started()
        async with condition:
            if self._closed or epoch != self._epoch or self._paused:
                return
            start = pts_ms * _SAMPLES_PER_MS
            end = start + samples
            if start < self._origin_sample or end > self._next_sample:
                raise ValueError("burst media is outside the submitted epoch timeline")
            self._media_end_sample = max(self._media_end_sample, end)
            while self._playback_marks and self._playback_marks[0][1] <= self._media_end_sample:
                self._played_speech = self._playback_marks.popleft()[0]
            condition.notify_all()

    async def drain(self) -> None:
        """Wait for speech accepted before this call to receive input ACKs."""
        await self._wait_for_speech(playback=False)

    async def wait_for_playback(self) -> None:
        """Wait for speech accepted before this call to reach delivered media."""
        await self._wait_for_speech(playback=True)

    async def _wait_for_speech(self, *, playback: bool) -> None:
        condition = self._require_started()
        async with condition:
            generation, target = self._generation, self._accepted_speech
            while True:
                self._check_generation(generation)
                progress = self._played_speech if playback else self._acked_speech
                if progress >= target:
                    return
                await condition.wait()

    async def pause(self) -> None:
        """Retire pending speech, then join the last write before native interrupt."""
        condition = self._require_started()
        async with condition:
            self._check_open()
            if self._paused or self._finishing:
                raise RuntimeError("burst timeline cannot interrupt in its current state")
            self._paused = True
            self._generation += 1
            self._buffered_bytes -= len(self._buffer)
            self._buffer.clear()
            self._playback_marks.clear()
            condition.notify_all()
            while self._inflight:
                self._check_open()
                await condition.wait()

    async def resume(self, *, epoch: int) -> None:
        """Rebootstrap at the accepted write end; never reuse an old epoch's PTS."""
        self._validate_integer(epoch, "epoch")
        condition = self._require_started()
        async with condition:
            self._check_open()
            if not self._paused or self._inflight or epoch <= self._epoch:
                raise ValueError("burst resume requires a completed pause and a newer epoch")
            self._epoch = epoch
            self._accepted_speech = self._selected_speech = 0
            self._acked_speech = self._played_speech = 0
            self._reset_credit()
            self._paused = False
            condition.notify_all()

    async def finish(self) -> None:
        """Stop generating silence, flush all accepted speech, and preserve any final partial
        millisecond before the caller sends `session.finish`."""
        condition = self._require_started()
        async with condition:
            self._check_open()
            if self._paused:
                raise BurstTimelineInterrupted("burst timeline is paused")
            self._finishing = True
            condition.notify_all()
        assert self._task is not None
        await asyncio.shield(self._task)
        self._check_open()

    async def close(self, error: Exception | None = None) -> None:
        self._closed = True
        if error is not None and self._failure is None:
            self._failure = error
        condition = self._condition
        if condition is not None:
            async with condition:
                self._buffer.clear()
                self._playback_marks.clear()
                condition.notify_all()
        task = self._task
        if task is not None and task is not asyncio.current_task():
            if not task.done():
                task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    async def _run(self) -> None:
        condition = self._require_started()
        try:
            while True:
                async with condition:
                    selected = await self._next_packet(condition)
                    if selected is None:
                        return
                    pts_ms, payload, speech_bytes, generation = selected
                await self._send(pts_ms, payload)
                async with condition:
                    self._buffered_bytes -= speech_bytes
                    self._inflight = False
                    if generation == self._generation:
                        self._acked_speech += speech_bytes
                    condition.notify_all()
                await asyncio.sleep(0)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            async with condition:
                self._failure = exc
                condition.notify_all()
            if self._on_error is not None:
                try:
                    self._on_error(exc)
                except Exception:
                    logger.exception("burst timeline failure observer failed")
        finally:
            async with condition:
                self._inflight = False
                condition.notify_all()

    async def _next_packet(
        self, condition: asyncio.Condition
    ) -> tuple[int, bytes, int, int] | None:
        while not self._closed:
            if self._paused:
                await condition.wait()
                continue
            if self._finishing and not self._buffer:
                return None
            assert self._clock is not None
            elapsed = max(0.0, self._clock() - self._origin_time)
            wall_limit = self._origin_sample + int(elapsed * _SAMPLE_RATE) + self._lead_samples
            media_limit = self._media_end_sample + self._lead_samples
            budget = min(wall_limit, media_limit) - self._next_sample
            needed = (
                min(self._packet_samples, len(self._buffer) // _BYTES_PER_SAMPLE)
                if self._finishing
                else self._packet_samples
            )
            if budget < needed:
                if wall_limit < media_limit:
                    delay = max(0.001, (self._next_sample + needed - wall_limit) / _SAMPLE_RATE)
                    try:
                        await asyncio.wait_for(condition.wait(), timeout=delay)
                    except asyncio.TimeoutError:
                        pass
                else:
                    await condition.wait()
                continue
            samples = min(self._packet_samples, budget)
            if self._finishing:
                samples = min(samples, len(self._buffer) // _BYTES_PER_SAMPLE)
                if samples < len(self._buffer) // _BYTES_PER_SAMPLE:
                    samples -= samples % _SAMPLES_PER_MS
            else:
                samples -= samples % _SAMPLES_PER_MS
            if samples <= 0:
                raise RuntimeError("burst pacing failed to choose a complete payload")
            size = samples * _BYTES_PER_SAMPLE
            speech_bytes = min(size, len(self._buffer))
            payload = bytes(self._buffer[:speech_bytes]) + bytes(size - speech_bytes)
            del self._buffer[:speech_bytes]
            pts_ms = self._next_sample // _SAMPLES_PER_MS
            self._selected_speech += speech_bytes
            if speech_bytes:
                self._playback_marks.append(
                    (self._selected_speech, self._next_sample + speech_bytes // _BYTES_PER_SAMPLE)
                )
            self._next_sample += samples
            self._inflight = True
            return pts_ms, payload, speech_bytes, self._generation
        return None

    def _reset_credit(self) -> None:
        assert self._clock is not None
        self._origin_time = self._clock()
        if not math.isfinite(self._origin_time):
            raise ValueError("burst clock must be finite")
        self._origin_sample = self._media_end_sample = self._next_sample

    def _require_started(self) -> asyncio.Condition:
        if self._condition is None:
            raise RuntimeError("burst timeline has not started")
        return self._condition

    def _check_open(self) -> None:
        if self._failure is not None:
            raise self._failure
        if self._closed:
            raise BurstTimelineClosed("burst timeline is closed")

    def _check_generation(self, generation: int) -> None:
        self._check_open()
        if self._paused or generation != self._generation:
            raise BurstTimelineInterrupted("speech retired by explicit engine interrupt")

    @staticmethod
    def _validate_integer(value: int, name: str) -> None:
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(f"{name} must be a non-negative integer")
