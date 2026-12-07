"""Bounded, non-authoritative model-stage diagnostics for HTTP and event consumers."""

from __future__ import annotations

import re
from collections.abc import Mapping

STAGE_NAMES = ("subject", "item", "performance", "emotion")
_MEDIA = re.compile(r"data:[a-z][a-z0-9.+-]*/[a-z0-9.+-]+(?:;[^,\s]*)?,[^\s\"'<>]+", re.I)
_AUTH = re.compile(r"\b(Bearer|Basic)\s+[^\s,\"'}]+", re.I)
_ASSIGNMENT = re.compile(
    r"([\"']?\b(?:api[_-]?key|password|access[_-]?token|secret|authorization)"
    r"[\"']?\s*[:=]\s*)(?:\"[^\"\r\n]*\"|'[^'\r\n]*'|[^\s,\"'}]+)",
    re.I,
)
_KEY = re.compile(r"\bsk-[A-Za-z0-9_-]{12,}")
_URL = re.compile(r"\b(?:https?|wss?)://[^\s\"'<>]+", re.I)


def degraded_stages(result: Mapping[str, object]) -> tuple[str, ...]:
    """Return known stage names in fixed order whose statuses are non-null and neither 'completed' nor 'skipped'."""
    status = result.get("stage_status")
    if not isinstance(status, Mapping):
        return ()
    return tuple(
        name
        for name in STAGE_NAMES
        if status.get(name) not in (None, "completed", "skipped")
    )


def stage_status_text(result: Mapping[str, object], *, default: str) -> str:
    """Format known stage statuses as ``name:status`` in fixed order, or return
    ``default`` if no known stages are present.
    """
    status = result.get("stage_status")
    if not isinstance(status, Mapping):
        return default
    return (
        ",".join(f"{name}:{status[name]}" for name in STAGE_NAMES if name in status)
        or default
    )


def _diagnostic_text(value: str, limit: int) -> str:
    text = value[: limit + 256]
    truncated = len(value) > len(text)
    text = _MEDIA.sub("[media omitted]", text)
    text = _AUTH.sub(r"\1 [REDACTED]", text)
    text = _ASSIGNMENT.sub(r"\1[REDACTED]", text)
    text = _KEY.sub("[REDACTED]", text)
    text = _URL.sub("[URL omitted]", text)
    if truncated or len(text) > limit:
        suffix = "…[truncated]"
        return text[: limit - len(suffix)] + suffix
    return text


def sanitize_diagnostic_text(value: object, limit: int) -> str | None:
    """A redacted, bounded copy of model or provider text kept only as evidence."""

    return _diagnostic_text(value, limit) if isinstance(value, str) else None


def sanitize_stage_errors(value: object) -> dict[str, str] | None:
    """Keep known stage names only; absent telemetry remains unknown."""
    if not isinstance(value, Mapping):
        return None
    return {
        stage: _diagnostic_text(value[stage], 1024)
        for stage in STAGE_NAMES
        if isinstance(value.get(stage), str)
    }


def sanitize_rejected_subject(value: object) -> str | None:
    """Diagnostic text is never a valid Subject or an input to a tail stage."""
    return _diagnostic_text(value, 8192) if isinstance(value, str) else None
