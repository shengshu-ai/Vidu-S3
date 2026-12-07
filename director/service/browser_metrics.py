from __future__ import annotations

import statistics
from typing import Any


def _percentile(values: list[float], percentile: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = (len(ordered) - 1) * percentile / 100
    low = int(index)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (index - low)


def _stats(values: list[float]) -> dict[str, float | int]:
    if not values:
        return {"n": 0}
    ordered = sorted(values)
    return {
        "n": len(values),
        "mean": round(statistics.mean(values), 1),
        "median": round(statistics.median(values), 1),
        "p95": round(_percentile(values, 95), 1),
        "min": round(ordered[0], 1),
        "max": round(ordered[-1], 1),
    }


class BrowserMetrics:
    """Track one session's latency timestamps and aggregate samples."""

    def __init__(self, *, vad_silence_ms: int) -> None:
        self._vad_silence_ms = vad_silence_ms
        self._done_speaking_at: float | None = None
        self._speech_stopped_at: float | None = None
        self._turn_timings: dict[str, float] = {}
        self._audio_ttfts: list[float] = []
        self._text_ttfts: list[float] = []
        self._stt_latencies: list[float] = []
        self._audio_first_pending = True
        self._text_first_pending = True

    def done_speaking(self, now: float) -> None:
        self._done_speaking_at = now
        self._audio_first_pending = True
        self._text_first_pending = True

    def speech_started(self, now: float) -> None:
        self._turn_timings = {"speech_started": now}

    def speech_stopped(self, now: float) -> None:
        self._turn_timings["speech_stopped"] = now
        self._speech_stopped_at = now
        self._audio_first_pending = True
        self._text_first_pending = True

    def user_transcript(self, now: float) -> float | None:
        self._turn_timings["stt_done"] = now
        if self._speech_stopped_at is None:
            return None
        latency = (now - self._speech_stopped_at) * 1000
        self._stt_latencies.append(latency)
        self._speech_stopped_at = None
        return latency

    def assistant_audio(self, now: float) -> float | None:
        self._turn_timings.setdefault("first_audio", now)
        if not self._audio_first_pending or self._done_speaking_at is None:
            return None
        latency = (now - self._done_speaking_at) * 1000
        self._audio_ttfts.append(latency)
        self._audio_first_pending = False
        return latency

    def assistant_text(self, now: float) -> float | None:
        self._turn_timings.setdefault("first_text", now)
        if not self._text_first_pending or self._done_speaking_at is None:
            return None
        latency = (now - self._done_speaking_at) * 1000
        self._text_ttfts.append(latency)
        self._text_first_pending = False
        return latency

    def response_done(self, now: float) -> dict[str, Any]:
        self._turn_timings["response_done"] = now
        return {
            "type": "stage_latencies",
            "vad_silence_ms": self._vad_silence_ms,
            "speech_window_ms": self._elapsed("speech_started", "speech_stopped"),
            "stt_ms": self._elapsed("speech_stopped", "stt_done"),
            "omni_audio_ttff_ms": self._elapsed("speech_stopped", "first_audio"),
            "omni_text_ttff_ms": self._elapsed("speech_stopped", "first_text"),
            "omni_audio_remaining_ms": self._elapsed("first_audio", "response_done"),
        }

    def stats(self) -> dict[str, Any]:
        return {
            "type": "ttft_stats",
            "audio": _stats(self._audio_ttfts),
            "text": _stats(self._text_ttfts),
            "stt": _stats(self._stt_latencies),
        }

    def _elapsed(self, start: str, finish: str) -> float | None:
        if start not in self._turn_timings or finish not in self._turn_timings:
            return None
        return round(
            (self._turn_timings[finish] - self._turn_timings[start]) * 1000,
            1,
        )
