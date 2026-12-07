from __future__ import annotations

from dataclasses import dataclass
from typing import Union


@dataclass(frozen=True)
class SessionReady:
    session_id: str
    model: str | None = None


@dataclass(frozen=True)
class UserSpeechStarted:
    turn_id: int


@dataclass(frozen=True)
class UserSpeechStopped:
    turn_id: int


@dataclass(frozen=True)
class UserTranscript:
    text: str
    final: bool
    turn_id: int
    emotion: str | None = None
    language: str | None = None


@dataclass(frozen=True)
class AssistantAudio:
    data: bytes
    response_id: str | None


@dataclass(frozen=True)
class AssistantTranscript:
    text: str
    final: bool
    response_id: str | None


@dataclass(frozen=True)
class AssistantOutputItem:
    """Expose the stable item ID required by ``truncate_response``."""

    item_id: str
    response_id: str | None


@dataclass(frozen=True)
class ResponseStarted:
    response_id: str
    turn_id: int | None = None


@dataclass(frozen=True)
class ResponseDone:
    response_id: str | None


@dataclass(frozen=True)
class ProviderError:
    code: str | None
    message: str


QwenEvent = Union[
    SessionReady,
    UserSpeechStarted,
    UserSpeechStopped,
    UserTranscript,
    AssistantAudio,
    AssistantTranscript,
    AssistantOutputItem,
    ResponseStarted,
    ResponseDone,
    ProviderError,
]
