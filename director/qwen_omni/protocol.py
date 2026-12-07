from __future__ import annotations

import base64
import binascii
import uuid
from collections import deque
from collections.abc import Mapping
from typing import Any

from .config import LANGUAGE_NAMES, QwenOmniConfig, resolve_voice
from .events import (
    AssistantAudio,
    AssistantOutputItem,
    AssistantTranscript,
    ProviderError,
    QwenEvent,
    ResponseDone,
    ResponseStarted,
    SessionReady,
    UserSpeechStarted,
    UserSpeechStopped,
    UserTranscript,
)
from .prompts import compose_instructions

_COMPLETED_ITEM_MEMORY = 32


def _event(event_type: str, **payload: Any) -> dict[str, Any]:
    return {"event_id": f"event_{uuid.uuid4().hex}", "type": event_type, **payload}


def build_session_update(config: QwenOmniConfig) -> dict[str, Any]:
    instructions = compose_instructions(
        config.instructions,
        config.policy_text,
    )
    if config.response_language != "auto":
        language = LANGUAGE_NAMES.get(config.response_language, config.response_language)
        language_rule = f"[Language] Always respond in {language}."
    else:
        language_rule = (
            "[Language] Reply in the same language the user just spoke, "
            "and switch whenever they do."
        )
    instructions = "\n\n".join(filter(None, (instructions, language_rule)))

    transcription: dict[str, Any] = {"model": config.asr_model}
    if config.asr_language != "auto":
        transcription["language"] = config.asr_language

    vad_type = config.vad_type
    if vad_type == "auto":
        vad_type = "server_vad" if "turbo" in config.model else "semantic_vad"

    session: dict[str, Any] = {
        "modalities": ["text", "audio"],
        "voice": resolve_voice(config.model, config.voice),
        "input_audio_format": "pcm16",
        "output_audio_format": "pcm16",
        "instructions": instructions,
        "enable_search": False,
        "turn_detection": {
            "type": vad_type,
            "threshold": 0.5,
            "silence_duration_ms": config.vad_silence_ms,
            "create_response": False,
        },
        "input_audio_transcription": transcription,
    }
    if config.disable_data_inspection:
        session["data_inspection"] = {"input": "disable", "output": "disable"}
    return _event("session.update", session=session)


def build_audio_append(pcm16: bytes) -> dict[str, Any]:
    return _event("input_audio_buffer.append", audio=base64.b64encode(pcm16).decode("ascii"))


def build_image_append(jpeg: bytes) -> dict[str, Any]:
    return _event("input_image_buffer.append", image=base64.b64encode(jpeg).decode("ascii"))


def build_input_audio_clear() -> dict[str, Any]:
    return _event("input_audio_buffer.clear")


def build_commit() -> tuple[dict[str, Any], dict[str, Any]]:
    return _event("input_audio_buffer.commit"), _event("response.create")


def build_user_message(text: str) -> dict[str, Any]:
    return _event(
        "conversation.item.create",
        item={
            "type": "message",
            "role": "user",
            "content": [{"type": "input_text", "text": text}],
        },
    )


def build_item_delete(item_id: str) -> dict[str, Any]:
    return _event("conversation.item.delete", item_id=item_id)


def build_response_create(instructions: str | None = None) -> dict[str, Any]:
    payload = _event("response.create")
    if instructions is not None:
        payload["response"] = {"instructions": str(instructions)}
    return payload


def build_cancel() -> dict[str, Any]:
    return _event("response.cancel")


def build_truncate(*, item_id: str, audio_end_ms: int) -> dict[str, Any]:
    return _event(
        "conversation.item.truncate",
        item_id=item_id,
        content_index=0,
        audio_end_ms=audio_end_ms,
    )


class ProtocolMapper:
    """Stateful provider JSON to stable public event mapper."""

    def __init__(self) -> None:
        self._turn_id = 0
        self._active_turn_id: int | None = None
        self._item_turn_ids: dict[str, int] = {}
        self._unclaimed_response_turns: deque[int] = deque()
        self._requested_response_turns: deque[tuple[str, int]] = deque()
        self._completed_transcript_items: deque[str] = deque(maxlen=_COMPLETED_ITEM_MEMORY)
        self._response_id: str | None = None

    def expect_response_for_turn(self, request_event_id: str, turn_id: int) -> None:
        if not request_event_id.strip():
            raise ValueError("request_event_id cannot be empty")
        if turn_id <= 0:
            raise ValueError("turn_id must be positive")
        self._unclaimed_response_turns = deque(
            pending_turn
            for pending_turn in self._unclaimed_response_turns
            if pending_turn > turn_id
        )
        self._requested_response_turns = deque(
            marker for marker in self._requested_response_turns if marker[1] > turn_id
        )
        self._requested_response_turns.append((request_event_id, turn_id))

    def discard_response_request(self, request_event_id: str) -> None:
        for marker in self._requested_response_turns:
            if marker[0] == request_event_id:
                self._requested_response_turns.remove(marker)
                return

    def begin_local_turn(self, *, expect_response: bool) -> int:
        """Reserve a turn id for browser text without colliding with audio VAD."""
        if self._active_turn_id is not None:
            raise RuntimeError("cannot submit text while an audio turn is active")
        self._turn_id += 1
        turn_id = self._turn_id
        if expect_response:
            self._unclaimed_response_turns.append(turn_id)
        return turn_id

    def _turn(self) -> int:
        if self._active_turn_id is None:
            self._turn_id += 1
            self._active_turn_id = self._turn_id
            self._unclaimed_response_turns.append(self._active_turn_id)
        return self._active_turn_id

    def _turn_for_item(self, raw: Mapping[str, Any]) -> int:
        item_id = _optional_str(raw.get("item_id"))
        if item_id is not None and item_id in self._item_turn_ids:
            return self._item_turn_ids[item_id]
        turn_id = self._turn()
        if item_id is not None:
            self._item_turn_ids[item_id] = turn_id
        return turn_id

    def _finish_item(self, raw: Mapping[str, Any], turn_id: int) -> None:
        item_id = _optional_str(raw.get("item_id"))
        if item_id is not None:
            self._item_turn_ids.pop(item_id, None)
        if self._active_turn_id == turn_id:
            self._active_turn_id = None

    def _discard_unclaimed_turn(self, turn_id: int) -> None:
        try:
            self._unclaimed_response_turns.remove(turn_id)
        except ValueError:
            pass

    def map(self, raw: Mapping[str, Any]) -> QwenEvent | None:
        event_type = raw.get("type")

        if event_type == "session.created":
            session = raw.get("session")
            if not isinstance(session, Mapping) or not session.get("id"):
                return ProviderError(code="invalid_event", message="session.created has no id")
            return SessionReady(
                session_id=str(session["id"]),
                model=_optional_str(session.get("model")),
            )
        if event_type == "input_audio_buffer.speech_started":
            self._turn_id += 1
            self._active_turn_id = self._turn_id
            self._unclaimed_response_turns.append(self._active_turn_id)
            item_id = _optional_str(raw.get("item_id"))
            if item_id is not None:
                self._item_turn_ids[item_id] = self._active_turn_id
            return UserSpeechStarted(turn_id=self._active_turn_id)
        if event_type == "input_audio_buffer.speech_stopped":
            return UserSpeechStopped(turn_id=self._turn_for_item(raw))
        if event_type == "conversation.item.input_audio_transcription.delta":
            return UserTranscript(
                text=str(raw.get("delta") or f"{raw.get('text') or ''}{raw.get('stash') or ''}"),
                final=False,
                turn_id=self._turn_for_item(raw),
            )
        if event_type == "conversation.item.input_audio_transcription.completed":
            item_id = _optional_str(raw.get("item_id"))
            if item_id is not None and item_id in self._completed_transcript_items:
                return None
            turn_id = self._turn_for_item(raw)
            transcript = str(raw.get("transcript") or "")
            if item_id is not None:
                self._completed_transcript_items.append(item_id)
            self._finish_item(raw, turn_id)
            if not transcript.strip():
                self._discard_unclaimed_turn(turn_id)
            return UserTranscript(
                text=transcript,
                final=True,
                turn_id=turn_id,
                emotion=_optional_str(raw.get("emotion")),
                language=_optional_str(raw.get("language")),
            )
        if event_type == "conversation.item.input_audio_transcription.failed":
            turn_id = self._turn_for_item(raw)
            self._finish_item(raw, turn_id)
            self._discard_unclaimed_turn(turn_id)
            error = raw.get("error")
            if not isinstance(error, Mapping):
                error = {}
            return ProviderError(
                code=_optional_str(error.get("code")) or "transcription_failed",
                message=str(error.get("message") or "input audio transcription failed"),
            )
        if event_type == "response.created":
            response = raw.get("response")
            response_id = response.get("id") if isinstance(response, Mapping) else None
            if not response_id:
                return ProviderError(code="invalid_event", message="response.created has no id")
            self._response_id = str(response_id)
            if self._requested_response_turns:
                _, turn_id = self._requested_response_turns.popleft()
            elif self._unclaimed_response_turns:
                turn_id = self._unclaimed_response_turns.popleft()
            else:
                turn_id = None
            return ResponseStarted(
                response_id=self._response_id,
                turn_id=turn_id,
            )
        if event_type == "response.output_item.added":
            item = raw.get("item")
            if not isinstance(item, Mapping) or not item.get("id"):
                return None
            return AssistantOutputItem(
                item_id=str(item["id"]),
                response_id=_optional_str(raw.get("response_id")) or self._response_id,
            )
        if event_type == "response.audio.delta":
            try:
                data = base64.b64decode(str(raw.get("delta") or ""), validate=True)
            except (binascii.Error, ValueError) as exc:
                return ProviderError(code="invalid_audio", message=f"invalid audio delta: {exc}")
            return AssistantAudio(
                data=data,
                response_id=_optional_str(raw.get("response_id")) or self._response_id,
            )
        if event_type in {"response.audio_transcript.delta", "response.text.delta"}:
            return AssistantTranscript(
                text=str(raw.get("delta") or ""),
                final=False,
                response_id=_optional_str(raw.get("response_id")) or self._response_id,
            )
        if event_type in {"response.audio_transcript.done", "response.text.done"}:
            return AssistantTranscript(
                text=str(raw.get("transcript") or raw.get("text") or ""),
                final=True,
                response_id=_optional_str(raw.get("response_id")) or self._response_id,
            )
        if event_type == "response.done":
            response = raw.get("response")
            response_id = response.get("id") if isinstance(response, Mapping) else None
            result = ResponseDone(
                response_id=_optional_str(response_id) or self._response_id,
            )
            self._response_id = None
            return result
        if event_type == "error":
            error = raw.get("error")
            if not isinstance(error, Mapping):
                error = {}
            failed_event_id = _optional_str(error.get("event_id"))
            if failed_event_id is not None:
                self.discard_response_request(failed_event_id)
            return ProviderError(
                code=_optional_str(error.get("code")),
                message=str(error.get("message") or raw.get("message") or "provider error"),
            )
        return None


def _optional_str(value: Any) -> str | None:
    return str(value) if value is not None and value != "" else None
