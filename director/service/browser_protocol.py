from __future__ import annotations

import asyncio
import base64
import json
import time
from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import Any, Literal, Union

from fastapi import WebSocket
from director.qwen_omni import (
    AssistantAudio,
    AssistantOutputItem,
    AssistantTranscript,
    ProviderError,
    QwenOmniConfig,
    ResponseDone,
    ResponseStarted,
    SessionReady,
    UserSpeechStarted,
    UserSpeechStopped,
    UserTranscript,
)
from director.qwen_omni.prompts import compose_omni_prompt_bundle
from director.recap import R2VReferenceCandidate
from director.recap.prompts.personas import load_persona_profile
from director.recap.reference.queue import public_r2v_motion_prompt
from director.recap.runtime import IdleBaseline, RecapError, RecapPrompt, SpeakingBaseline
from director.recap.runtime.stage_diagnostics import sanitize_rejected_subject, sanitize_stage_errors

from .api_contract import R2VReferenceSpec, r2v_candidate_from_spec
from .browser_metrics import BrowserMetrics


@dataclass(frozen=True)
class AudioCommand:
    data: bytes


@dataclass(frozen=True)
class ImageCommand:
    data: bytes


@dataclass(frozen=True)
class CancelCommand:
    pass


@dataclass(frozen=True)
class ClearInputAudioCommand:
    pass


@dataclass(frozen=True)
class TruncateCommand:
    item_id: str
    audio_end_ms: int


@dataclass(frozen=True)
class PlaybackTarget:
    cancel_response: bool
    item_id: str | None
    audio_end_ms: int


@dataclass(frozen=True)
class InterruptCommand:
    playback: PlaybackTarget
    interrupt_vidu: bool


@dataclass(frozen=True)
class SessionUpdateCommand:
    config: QwenOmniConfig
    language_changed: str | None = None


@dataclass(frozen=True)
class EndSessionCommand:
    playback: PlaybackTarget


@dataclass(frozen=True)
class CloseCommand:
    pass


@dataclass(frozen=True)
class TextInputCommand:
    mode: str
    text: str
    prompt_format: str | None = None
    encoded_prompt: dict[str, Any] | None = None


@dataclass(frozen=True)
class R2VReferenceCommand:
    reference: R2VReferenceCandidate | None = None
    action: Literal["append", "pop", "set", "clear", "replace", "prepare", "send", "discard"] = "set"
    reference_id: str | None = None
    replaces: str | None = None
    references: tuple[R2VReferenceCandidate, ...] = ()

    @property
    def batch(self) -> tuple[R2VReferenceCandidate, ...]:
        if self.references:
            return self.references
        return (self.reference,) if self.reference is not None else ()


@dataclass(frozen=True)
class R2VReferencePreparation:
    reference_id: str
    status: str
    message: str | None = None


@dataclass(frozen=True)
class MotionCommand:
    """Toggle spoken character or camera motion mid-session, updating only the switches explicitly
    present in `changes`."""

    changes: dict[str, bool]


BrowserCommand = Union[
    MotionCommand,
    AudioCommand,
    ImageCommand,
    CancelCommand,
    TruncateCommand,
    InterruptCommand,
    SessionUpdateCommand,
    EndSessionCommand,
    CloseCommand,
    TextInputCommand,
    R2VReferenceCommand,
]


class ReferenceMessageTooLarge(ValueError):
    """A reference command whose images exceed the published browser message limit."""

    def __init__(self, *, encoded_bytes: int, limit: int) -> None:
        self.encoded_bytes = encoded_bytes
        self.limit = limit
        super().__init__(
            f"reference images take {encoded_bytes} encoded bytes, above the "
            f"{limit}-byte browser message limit; send fewer or smaller images"
        )


def _encoded_image_bytes(raw_references: list[Any]) -> int:
    """The Base64 the command's images occupy, counted before any validation."""

    total = 0
    for raw in raw_references:
        image = raw.get("image") if isinstance(raw, dict) else None
        data = image.get("data_base64") if isinstance(image, dict) else None
        if isinstance(data, str):
            total += len(data)
    return total


@dataclass(frozen=True)
class BrowserError:
    message: str
    source: str | None = None
    reason: str | None = None


@dataclass(frozen=True)
class LanguageChanged:
    language: str


@dataclass(frozen=True)
class FarewellPrompt:
    prompt: str
    changed_segments: list[int]
    elapsed_seconds: float
    request_id: str | None


@dataclass(frozen=True)
class TextInputAccepted:
    mode: str
    turn_id: int | None = None
    revision: int | None = None
    prompt_format: str | None = None


@dataclass(frozen=True)
class R2VActiveReference:
    """One committed reference with the slot the package resolved for it."""

    id: str
    kind: str
    application_kind: str
    semantic_slot: str


@dataclass(frozen=True)
class R2VReferenceChanged:
    action: str
    revision: int
    reference_id: str | None = None
    kind: str | None = None
    application_kind: str | None = None
    intent_status: str | None = None
    notice: str | None = None
    description: str | None = None
    confidence: float | None = None
    delivery: str = "prompt-only"
    mode: str = "r2v"
    epoch: int | None = None
    chunk_seq: int | None = None
    queue_revision: int | None = None
    active_reference_ids: tuple[str, ...] = ()
    evicted_reference_ids: tuple[str, ...] = ()
    returned_reference_ids: tuple[str, ...] = ()
    semantic_slot: str | None = None
    active_references: tuple[R2VActiveReference, ...] | None = None


@dataclass(frozen=True)
class WirePrompt:
    """Represent the final prompt revision sent to the inference engine after queue slot rewrites and
    reference-boundary replacements."""

    revision: int
    queue_revision: int
    source: str
    references: tuple[str, ...]
    encoded: Mapping[str, Any]
    trace: Mapping[str, Any] | None = None


@dataclass(frozen=True)
class PromptOutcome:
    """Metadata of one native prompt ACK; it never carries prompt text or media."""

    status: Literal["applied", "failed"]
    revision: int
    effect_id: str
    queue_revision: int
    epoch: int
    chunk_seq: int
    boundary_pts_ms: int | None = None


@dataclass(frozen=True)
class R2VReferenceDeparture:
    """Metadata record for a departing object's media window stage: `started`, `acknowledged`,
    `covered`, or `failed`."""

    stage: Literal["started", "acknowledged", "covered", "failed"]
    reference_ids: tuple[str, ...]
    boundary_pts_ms: int | None = None
    budget_seconds: float | None = None
    reason: str | None = None


@dataclass(frozen=True)
class BrowserMediaReady:
    url: str
    reference_preparation: bool = False


_DIAGNOSTIC_TEXT_LIMIT = 4096
_DIAGNOSTIC_ITEMS_LIMIT = 32
_DIAGNOSTIC_DEPTH_LIMIT = 4


def _bounded_text(value: str) -> str:
    text = sanitize_rejected_subject(value) or ""
    if len(text) <= _DIAGNOSTIC_TEXT_LIMIT:
        return text
    suffix = "…[truncated]"
    return text[: _DIAGNOSTIC_TEXT_LIMIT - len(suffix)] + suffix


def _bounded_diagnostics(value: object, depth: int = 0) -> Any:
    """Bound and sanitize JSON-like diagnostics while keeping their shape."""

    if value is None or isinstance(value, (bool, int, float)):
        return value
    if isinstance(value, str):
        return _bounded_text(value)
    if depth >= _DIAGNOSTIC_DEPTH_LIMIT:
        return _bounded_text(json.dumps(value, ensure_ascii=False, default=str))
    if isinstance(value, Mapping):
        return {
            _bounded_text(str(key)): _bounded_diagnostics(item, depth + 1)
            for key, item in list(value.items())[:_DIAGNOSTIC_ITEMS_LIMIT]
        }
    if isinstance(value, (list, tuple)):
        return [_bounded_diagnostics(item, depth + 1) for item in value[:_DIAGNOSTIC_ITEMS_LIMIT]]
    return _bounded_text(str(value))


class BrowserProtocol:
    """Translate the browser wire protocol to and from typed domain messages."""

    def __init__(
        self,
        websocket: WebSocket,
        *,
        qwen_config: QwenOmniConfig,
        persona_profile_id: str,
        persona_subject_source: str = "package-default",
        persona_subject_rejected_reason: str | None = None,
        persona_context: str = "",
        omni_behavior_prompt: str = "",
        omni_default_actions: str = "",
        omni_system_override: str = "",
        omni_policy_override: str = "",
        language: str,
        play_qwen_audio_directly: bool = True,
        reference_message_max_bytes: int | None = None,
    ) -> None:
        self._websocket = websocket
        self._qwen_config = qwen_config
        self._persona_profile_id = persona_profile_id
        self._persona_subject_source = persona_subject_source
        self._persona_subject_rejected_reason = persona_subject_rejected_reason
        self._persona_context = persona_context
        self._omni_behavior_prompt = omni_behavior_prompt
        self._omni_default_actions = omni_default_actions
        self._omni_system_override = omni_system_override
        self._omni_policy_override = omni_policy_override
        self._language = language
        self._play_qwen_audio_directly = play_qwen_audio_directly
        self._reference_message_max_bytes = reference_message_max_bytes
        self._lock = asyncio.Lock()
        self._closed = False
        self._current_item_id: str | None = None
        self._current_response_id: str | None = None
        self._metrics = BrowserMetrics(vad_silence_ms=qwen_config.vad_silence_ms)

    async def receive(
        self,
        initial_message: dict[str, Any] | None = None,
    ) -> BrowserCommand:
        message = initial_message
        while True:
            if message is None:
                message = await self._websocket.receive_json()
            message_type = message.get("type")
            if message_type == "audio":
                data = base64.b64decode(message["data"], validate=True)
                return AudioCommand(data)
            if message_type in {"image", "camera_frame"}:
                return ImageCommand(base64.b64decode(message["data"], validate=True))
            if message_type in {
                "user_turn_started",
                "commit_turn",
                "manual_commit",
                "commit",
            }:
                message = None
                continue
            if message_type == "cancel":
                return CancelCommand()
            if message_type == "mic_started":
                return ClearInputAudioCommand()
            if message_type == "truncate":
                return TruncateCommand(
                    item_id=str(message["item_id"]),
                    audio_end_ms=int(message["audio_end_ms"]),
                )
            if message_type == "interrupt":
                return InterruptCommand(
                    playback=self._playback_target(message),
                    interrupt_vidu=bool(message.get("vidu", True)),
                )
            if message_type == "done_speaking":
                self._metrics.done_speaking(time.monotonic())
            elif message_type == "playback_finished":
                pass
            elif message_type == "set_persona":
                try:
                    return self._session_update(message_type, message)
                except ValueError as exc:
                    await self._send_json({"type": "error", "message": str(exc)})
            elif message_type in {"set_language", "set_voice"}:
                return self._session_update(message_type, message)
            elif message_type == "text_input":
                try:
                    return self._text_input(message)
                except (TypeError, ValueError, json.JSONDecodeError) as exc:
                    await self._send_json(
                        {
                            "type": "error",
                            "source": "text_input",
                            "message": str(exc),
                        }
                    )
            elif message_type in {
                "r2v_reference.append",
                "r2v_reference.pop",
                "r2v_reference.set",
                "r2v_reference.clear",
                "r2v_reference.replace",
                "r2v_reference.prepare",
                "r2v_reference.send",
                "r2v_reference.discard",
            }:
                try:
                    return self._r2v_reference(message_type, message)
                except (TypeError, ValueError) as exc:
                    await self._send_json(
                        {
                            "type": "error",
                            "source": "r2v_reference",
                            "message": str(exc),
                            "reason": (
                                "reference_too_large"
                                if isinstance(exc, ReferenceMessageTooLarge)
                                else "invalid_reference_request"
                            ),
                        }
                    )
            elif message_type == "motion":
                try:
                    return self._motion_command(message)
                except (TypeError, ValueError) as exc:
                    await self._send_json(
                        {"type": "error", "source": message_type, "message": str(exc)}
                    )
            elif message_type == "end_session":
                return EndSessionCommand(
                    playback=self._playback_target(message),
                )
            elif message_type == "close":
                return CloseCommand()
            else:
                await self._send_json(
                    {
                        "type": "error",
                        "message": f"unknown type: {message_type!r}",
                    }
                )
            message = None

    @staticmethod
    def _motion_command(message: Mapping[str, Any]) -> BrowserCommand:
        from .api_contract import MotionControlRequest

        body = {key: value for key, value in message.items() if key != "type"}
        parsed = MotionControlRequest(**body)
        return MotionCommand({key: getattr(parsed, key) for key in body})

    async def on_event(self, event: object) -> None:
        if isinstance(event, BrowserError):
            payload = {"type": "error", "message": event.message}
            if event.source is not None:
                payload["source"] = event.source
            if event.reason is not None:
                payload["reason"] = event.reason
            await self._send_json(payload)
            return
        if isinstance(event, LanguageChanged):
            await self._send_json({"type": "language_set", "language": event.language})
            return
        if isinstance(event, TextInputAccepted):
            payload: dict[str, Any] = {
                "type": "text_input_accepted",
                "mode": event.mode,
            }
            if event.turn_id is not None:
                payload["turn_id"] = event.turn_id
            if event.revision is not None:
                payload["revision"] = event.revision
            if event.prompt_format is not None:
                payload["prompt_format"] = event.prompt_format
            await self._send_json(payload)
            return
        if isinstance(event, R2VReferencePreparation):
            await self._send_json({
                "type": "r2v_reference.preparation", "reference_id": event.reference_id,
                "status": event.status, "message": event.message,
            })
            return
        if isinstance(event, R2VReferenceChanged):
            payload = {
                "type": (
                    "r2v_reference.queue_changed"
                    if event.queue_revision is not None and event.action not in {"set", "clear"}
                    else "r2v_reference.changed"
                ),
                "action": event.action,
                "revision": event.revision,
                "reference_id": event.reference_id,
                "kind": event.kind,
                "application_kind": event.application_kind,
                "intent_status": event.intent_status,
                "notice": event.notice,
                "description": event.description,
                "confidence": event.confidence,
                "delivery": event.delivery,
                "mode": event.mode,
                "epoch": event.epoch,
                "chunk_seq": event.chunk_seq,
            }
            if event.queue_revision is not None:
                payload.update(
                    {
                        "queue_revision": event.queue_revision,
                        "active_reference_ids": list(event.active_reference_ids),
                        "evicted_reference_ids": list(event.evicted_reference_ids),
                        "semantic_slot": event.semantic_slot,
                    }
                )
                if event.active_references is not None:
                    payload["active_references"] = [
                        {
                            "id": reference.id,
                            "kind": reference.kind,
                            "application_kind": reference.application_kind,
                            "semantic_slot": reference.semantic_slot,
                        }
                        for reference in event.active_references
                    ]
                if event.returned_reference_ids:
                    payload["returned_reference_ids"] = list(event.returned_reference_ids)
            await self._send_json(payload)
            return
        if isinstance(event, FarewellPrompt):
            await self._send_json(
                {
                    "type": "video_prompt",
                    "prompt": event.prompt,
                    "changed_segments": event.changed_segments,
                    "elapsed_seconds": event.elapsed_seconds,
                    "request_id": event.request_id,
                    "idle": False,
                }
            )
            return
        if isinstance(event, PromptOutcome):
            await self._send_json(
                {
                    "type": "prompt_outcome",
                    "status": event.status,
                    "revision": event.revision,
                    "effect_id": event.effect_id,
                    "queue_revision": event.queue_revision,
                    "epoch": event.epoch,
                    "chunk_seq": event.chunk_seq,
                    "boundary_pts_ms": event.boundary_pts_ms,
                }
            )
            return
        if isinstance(event, R2VReferenceDeparture):
            await self._send_json(
                {
                    "type": "r2v_reference.departure",
                    "stage": event.stage,
                    "reference_ids": list(event.reference_ids),
                    "boundary_pts_ms": event.boundary_pts_ms,
                    "budget_seconds": event.budget_seconds,
                    "reason": None if event.reason is None else _bounded_text(event.reason),
                }
            )
            return
        if isinstance(event, WirePrompt):
            await self._send_json(
                {
                    "type": "wire_prompt",
                    "revision": event.revision,
                    "queue_revision": event.queue_revision,
                    "source": event.source,
                    "references": list(event.references),
                    "encoded": dict(event.encoded),
                    **({"trace": dict(event.trace)} if event.trace is not None else {}),
                }
            )
            return
        if isinstance(event, BrowserMediaReady):
            await self._send_json(
                {
                    "type": "media_ready",
                    "url": event.url,
                    **({"reference_preparation": True} if event.reference_preparation else {}),
                }
            )
            return
        if isinstance(event, SpeakingBaseline):
            await self._send_json(
                {
                    "type": "video_prompt",
                    "prompt": event.subject,
                    "changed_segments": [],
                    "elapsed_seconds": 0.0,
                    "idle": False,
                }
            )
            return
        if isinstance(event, RecapPrompt):
            payload: dict[str, Any] = {
                "type": "video_prompt",
                "prompt": event.subject,
                "changed_segments": event.changed_segments,
                "elapsed_seconds": event.elapsed_seconds or 0.0,
                "request_id": event.request_id,
                "idle": False,
                "turn_id": event.turn_id,
                "canonical_prompt": public_r2v_motion_prompt(event.video_prompt),
                "subject_raw": event.subject_raw,
            }
            if event.stage_status is not None:
                payload["stage_status"] = dict(event.stage_status)
            if event.stage_errors is not None:
                payload["stage_errors"] = sanitize_stage_errors(event.stage_errors)
            if event.rejected_subject_raw is not None:
                payload["rejected_subject_raw"] = sanitize_rejected_subject(
                    event.rejected_subject_raw
                )
            if event.fallback_used is not None:
                payload["fallback_used"] = event.fallback_used
            if event.current_snapshot_merge_status is not None:
                payload["current_snapshot_merge_status"] = event.current_snapshot_merge_status
            if event.turn_route is not None:
                payload["turn_route"] = dict(event.turn_route)
            if event.item:
                payload["item"] = event.item
            if event.performance:
                payload["performance"] = event.performance
            if event.performance_plan_raw:
                payload["performance_plan_raw"] = sanitize_rejected_subject(
                    event.performance_plan_raw
                )
            if event.emotion:
                payload["emotion"] = event.emotion
            if event.degraded_stages:
                payload["degraded_stages"] = list(event.degraded_stages)
            await self._send_json(payload)
            return
        if isinstance(event, IdleBaseline):
            await self._send_json(
                {
                    "type": "video_prompt",
                    "prompt": event.subject,
                    "changed_segments": [],
                    "elapsed_seconds": 0.0,
                    "idle": True,
                }
            )
            return
        if isinstance(event, RecapError):
            payload = {
                "type": "error",
                "source": "recap",
                "turn_id": event.turn_id,
                "message": event.message,
            }
            if event.reason is not None:
                payload["reason"] = event.reason
            if event.diagnostics is not None:
                payload["diagnostics"] = _bounded_diagnostics(dict(event.diagnostics))
            await self._send_json(payload)
            return

        now = time.monotonic()
        if isinstance(event, SessionReady):
            await self._send_json(
                {
                    "type": "session_created",
                    "session_id": event.session_id,
                    "model": event.model or self._qwen_config.model,
                    "voice": self._qwen_config.voice,
                    "persona": self._persona_profile_id,
                    "persona_subject_source": self._persona_subject_source,
                    "persona_subject_rejected_reason": self._persona_subject_rejected_reason,
                    "language": self._language,
                }
            )
        elif isinstance(event, UserSpeechStarted):
            self._metrics.speech_started(now)
            await self._send_json({"type": "user_speech_started"})
        elif isinstance(event, UserSpeechStopped):
            self._metrics.speech_stopped(now)
            await self._send_json({"type": "user_speech_stopped"})
        elif isinstance(event, UserTranscript) and event.final:
            await self._send_json({"type": "user_transcript", "text": event.text})
            latency = self._metrics.user_transcript(now)
            if latency is not None:
                await self._send_json({"type": "stt_latency", "ms": latency})
                await self._send_stats()
            if event.emotion:
                await self._send_json(
                    {
                        "type": "omni_emotion",
                        "emotion": event.emotion,
                        "language": event.language or "",
                    }
                )
        elif isinstance(event, ResponseStarted):
            self._current_response_id = event.response_id
            self._current_item_id = None
        elif isinstance(event, AssistantOutputItem):
            if not self._belongs_to_current_response(event.response_id):
                return
            self._current_item_id = event.item_id
        elif isinstance(event, AssistantAudio):
            latency = self._metrics.assistant_audio(now)
            if latency is not None:
                await self._send_json({"type": "ttft_audio", "ms": latency})
                await self._send_stats()
            if self._play_qwen_audio_directly:
                await self._send_json(
                    {
                        "type": "audio_chunk",
                        "data": base64.b64encode(event.data).decode("ascii"),
                    }
                )
        elif isinstance(event, AssistantTranscript):
            if not event.final:
                latency = self._metrics.assistant_text(now)
                if latency is not None:
                    await self._send_json({"type": "ttft_text", "ms": latency})
                    await self._send_stats()
                await self._send_json(
                    {
                        "type": "text_delta",
                        "text": event.text,
                        "delta": event.text,
                        "event_type": "response.audio_transcript.delta",
                        "response_id": event.response_id,
                        "item_id": self._current_item_id,
                        "output_index": 0,
                        "content_index": 0,
                    }
                )
            else:
                await self._send_json(
                    {
                        "type": "transcript_done",
                        "text": event.text,
                        "response_id": event.response_id,
                    }
                )
        elif isinstance(event, ResponseDone):
            if not self._belongs_to_current_response(event.response_id):
                return
            await self._send_json({"type": "turn_complete"})
            await self._send_json(self._metrics.response_done(now))
            self._current_response_id = None
            self._current_item_id = None
        elif isinstance(event, ProviderError):
            await self._send_json({"type": "error", "message": event.message})

    async def close(self) -> None:
        return None

    def _session_update(
        self,
        message_type: str,
        message: dict[str, Any],
    ) -> SessionUpdateCommand:
        updates: dict[str, Any] = {}
        language_changed: str | None = None
        if message_type == "set_language":
            self._language = str(message.get("language") or "auto")
            updates.update(
                asr_language=self._language,
                response_language=self._language,
            )
            language_changed = self._language
        elif message_type == "set_voice":
            updates["voice"] = str(message.get("voice") or self._qwen_config.voice)
        else:
            profile_id = str(message.get("persona") or self._persona_profile_id)
            profile = load_persona_profile(profile_id)
            default_voice = profile.default_voice
            bundle = compose_omni_prompt_bundle(
                persona_instructions=profile.instructions,
                persona_context=self._persona_context,
                behavior_prompt=self._omni_behavior_prompt,
                default_actions=self._omni_default_actions,
                system_override=self._omni_system_override,
                policy_override=self._omni_policy_override,
            )
            updates.update(
                voice=str(message.get("voice") or default_voice),
                instructions=bundle["instructions"],
                policy_text=bundle["policy_text"],
            )
            self._persona_profile_id = profile_id
        self._qwen_config = replace(self._qwen_config, **updates)
        return SessionUpdateCommand(
            config=self._qwen_config,
            language_changed=language_changed,
        )

    @staticmethod
    def _text_input(message: dict[str, Any]) -> TextInputCommand:
        aliases = {
            "user": "conversation",
            "conversation": "conversation",
            "recap": "recap",
            "model": "vidu",
            "vidu": "vidu",
        }
        requested_mode = str(message.get("mode") or "").strip().lower()
        mode = aliases.get(requested_mode)
        if mode is None:
            raise ValueError("text_input mode must be conversation, recap, or vidu")
        raw_text = message.get("text")
        if not isinstance(raw_text, str):
            raise TypeError("text_input text must be a string")
        text = raw_text.strip()
        if not text:
            raise ValueError("text_input text cannot be empty")
        if len(text) > 32_000:
            raise ValueError("text_input text cannot exceed 32000 characters")
        if mode != "vidu":
            return TextInputCommand(mode=mode, text=text)

        prompt_format = str(message.get("prompt_format") or "markdown").strip().lower()
        if prompt_format == "markdown":
            encoded_prompt = {"text": text}
        elif prompt_format == "json":
            loaded = json.loads(text)
            if not isinstance(loaded, dict):
                raise ValueError("direct Vidu JSON prompt must be an object")
            encoded_prompt = loaded
        else:
            raise ValueError("direct Vidu prompt_format must be json or markdown")
        return TextInputCommand(
            mode=mode,
            text=text,
            prompt_format=prompt_format,
            encoded_prompt=encoded_prompt,
        )

    def _r2v_reference(
        self,
        message_type: str,
        message: dict[str, Any],
    ) -> R2VReferenceCommand:
        if message_type == "r2v_reference.clear":
            return R2VReferenceCommand(action="clear")
        if message_type in {"r2v_reference.pop", "r2v_reference.send", "r2v_reference.discard"}:
            reference_id = message.get("reference_id")
            if not isinstance(reference_id, str) or not reference_id.strip() or len(reference_id) > 128:
                raise TypeError(f"{message_type} requires a valid reference_id")
            return R2VReferenceCommand(
                action=message_type.split(".")[1],
                reference_id=reference_id.strip(),
            )
        replaces = None
        if message_type == "r2v_reference.replace":
            replaces = message.get("replaces")
            if not isinstance(replaces, str) or not replaces.strip():
                raise TypeError("r2v_reference.replace requires a non-empty replaces")
            replaces = replaces.strip()
            action = "replace"
        else:
            action = message_type.split(".")[1]
        raw_batch = message.get("references")
        if raw_batch is not None:
            if action != "append":
                raise TypeError("only r2v_reference.append accepts a references list")
            if not isinstance(raw_batch, list) or not raw_batch:
                raise TypeError(f"{message_type} references must be a non-empty list")
            if message.get("reference") is not None:
                raise TypeError(f"{message_type} accepts reference or references, not both")
            raw_references = raw_batch
        else:
            raw_reference = message.get("reference")
            if not isinstance(raw_reference, dict):
                raise TypeError(f"{message_type} requires a reference object")
            raw_references = [raw_reference]

        limit = self._reference_message_max_bytes
        encoded_bytes = _encoded_image_bytes(raw_references)
        if limit is not None and encoded_bytes > limit:
            raise ReferenceMessageTooLarge(encoded_bytes=encoded_bytes, limit=limit)
        specs = []
        for raw in raw_references:
            if not isinstance(raw, dict):
                raise TypeError(f"{message_type} requires a reference object")
            specs.append(R2VReferenceSpec.model_validate(raw))
        candidates = [r2v_candidate_from_spec(spec) for spec in specs]
        if action == "replace" and len(candidates) > 1:
            raise TypeError("r2v_reference.replace takes the one image that steps in")
        return R2VReferenceCommand(
            reference=candidates[0],
            references=tuple(candidates) if len(candidates) > 1 else (),
            action=action,
            replaces=replaces,
        )

    def _belongs_to_current_response(self, response_id: str | None) -> bool:
        """Return False only when both event and active reply IDs are known and differ, admitting
        uncertain events so the current playback slot is not stranded."""
        if response_id is None or self._current_response_id is None:
            return True
        return response_id == self._current_response_id

    def _playback_target(self, message: dict[str, Any]) -> PlaybackTarget:
        return PlaybackTarget(
            cancel_response=self._current_response_id is not None,
            item_id=self._current_item_id,
            audio_end_ms=max(0, int(message.get("audio_ms", 0))),
        )

    async def _send_json(self, payload: dict[str, Any]) -> None:
        async with self._lock:
            if self._closed:
                return
            try:
                await self._websocket.send_json(payload)
            except RuntimeError:
                self._closed = True

    async def _send_stats(self) -> None:
        await self._send_json(self._metrics.stats())
