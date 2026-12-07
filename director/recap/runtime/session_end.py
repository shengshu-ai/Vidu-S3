"""Pure session-end planning; applications only execute the returned effects."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Union

from ..engine import RecapMode, clean_marked_subject

DEFAULT_FAREWELL_USER_TEXT = "Wave goodbye to me."
DEFAULT_FAREWELL_INSTRUCTION = "The session is ending. Say EXACTLY this sentence and nothing else (the exact line may be replaced per locale): \"Bye-bye, hope to see you again soon.\""
DEFAULT_FAREWELL_CLOSE_DELAY_SECONDS = 5.0
DEFAULT_FAREWELL_REPLY_SETTLE_SECONDS = 2.0


@dataclass(frozen=True)
class SessionFarewellPolicy:
    enabled: bool = True
    user_text: str = DEFAULT_FAREWELL_USER_TEXT
    omni_instruction: str = DEFAULT_FAREWELL_INSTRUCTION
    close_delay_seconds: float = DEFAULT_FAREWELL_CLOSE_DELAY_SECONDS
    reply_settle_seconds: float = DEFAULT_FAREWELL_REPLY_SETTLE_SECONDS
    spoken_reply_supported: bool = True
    """False for providers that do not accept injected user text or
    app-triggered reply requests, preventing the app from requesting a spoken
    farewell."""

    def __post_init__(self) -> None:
        if not str(self.user_text).strip():
            raise ValueError("farewell user_text cannot be blank")
        if not str(self.omni_instruction).strip():
            raise ValueError("farewell omni_instruction cannot be blank")
        if self.close_delay_seconds < 0:
            raise ValueError("farewell close_delay_seconds cannot be negative")
        if self.reply_settle_seconds < 0:
            raise ValueError("farewell reply_settle_seconds cannot be negative")


@dataclass(frozen=True)
class QuiesceRecapEffect:
    pass


@dataclass(frozen=True)
class FreezeRecapDispatchEffect:
    pass


@dataclass(frozen=True)
class StopSessionPlaybackEffect:
    pass


@dataclass(frozen=True)
class GenerateFarewellEffect:
    user_text: str
    mode: RecapMode = RecapMode.FAREWELL
    item_feedback: object | None = None


@dataclass(frozen=True)
class PublishFarewellPromptEffect:
    prompt: str
    changed_segments: tuple[int, ...]
    elapsed_seconds: float
    request_id: str | None


@dataclass(frozen=True)
class ApplyFarewellVisualEffect:
    video_prompt: Mapping[str, Any]
    summary: str


@dataclass(frozen=True)
class ReportFarewellFailureEffect:
    message: str


@dataclass(frozen=True)
class WaitForOmniIdleEffect:
    timeout_seconds: float


@dataclass(frozen=True)
class SendFarewellOmniEffect:
    instruction: str


@dataclass(frozen=True)
class WaitForFarewellReplyEffect:
    timeout_seconds: float


@dataclass(frozen=True)
class FinishViduSessionEffect:
    pass


SessionEndEffect = Union[
    QuiesceRecapEffect,
    FreezeRecapDispatchEffect,
    StopSessionPlaybackEffect,
    GenerateFarewellEffect,
    PublishFarewellPromptEffect,
    ApplyFarewellVisualEffect,
    ReportFarewellFailureEffect,
    WaitForOmniIdleEffect,
    SendFarewellOmniEffect,
    WaitForFarewellReplyEffect,
    FinishViduSessionEffect,
]


def resolve_session_farewell_policy(
    *,
    enabled: bool = True,
    user_text: str | None = None,
    omni_instruction: str | None = None,
    close_delay_seconds: object | None = None,
    reply_settle_seconds: object | None = None,
) -> SessionFarewellPolicy:
    """Resolve external overrides against package-owned farewell defaults."""

    return SessionFarewellPolicy(
        enabled=bool(enabled),
        user_text=(DEFAULT_FAREWELL_USER_TEXT if user_text is None else str(user_text)),
        omni_instruction=(
            DEFAULT_FAREWELL_INSTRUCTION if omni_instruction is None else str(omni_instruction)
        ),
        close_delay_seconds=(
            DEFAULT_FAREWELL_CLOSE_DELAY_SECONDS
            if close_delay_seconds is None or not enabled
            else float(close_delay_seconds)
        ),
        reply_settle_seconds=(
            DEFAULT_FAREWELL_REPLY_SETTLE_SECONDS
            if reply_settle_seconds is None or not enabled
            else float(reply_settle_seconds)
        ),
    )


def plan_session_end_start(
    policy: SessionFarewellPolicy,
    *,
    item_feedback: object | None,
    vidu_enabled: bool,
) -> tuple[SessionEndEffect, ...]:
    """Plan the ordered terminal boundary and optional farewell generation."""

    effects: tuple[SessionEndEffect, ...] = (
        QuiesceRecapEffect(),
        FreezeRecapDispatchEffect(),
        StopSessionPlaybackEffect(),
    )
    if policy.enabled:
        return (
            *effects,
            GenerateFarewellEffect(
                user_text=policy.user_text,
                item_feedback=item_feedback,
            ),
        )
    if vidu_enabled:
        return (*effects, FinishViduSessionEffect())
    return effects


def plan_farewell_generation_succeeded(
    policy: SessionFarewellPolicy,
    result: Mapping[str, Any],
    *,
    vidu_enabled: bool,
) -> tuple[SessionEndEffect, ...]:
    """Translate one Recap farewell result into ordered transport effects."""

    subject = str(result["subject"])
    changed_segments_value = result.get("changed_segments", ())
    changed_segments = tuple(int(value) for value in changed_segments_value)
    request_id_value = result.get("request_id")
    effects: tuple[SessionEndEffect, ...] = (
        PublishFarewellPromptEffect(
            prompt=subject,
            changed_segments=changed_segments,
            elapsed_seconds=float(result.get("elapsed_seconds", 0.0)),
            request_id=(str(request_id_value) if request_id_value is not None else None),
        ),
    )
    if vidu_enabled:
        video_prompt = result.get("video_prompt")
        if not isinstance(video_prompt, Mapping):
            raise ValueError("farewell result is missing video_prompt")
        summary = clean_marked_subject(str(result.get("subject_raw") or "")).strip() or subject
        effects = (
            *effects,
            ApplyFarewellVisualEffect(
                video_prompt=dict(video_prompt),
                summary=summary,
            ),
        )
    return (*effects, *plan_session_end_farewell_reply(policy, vidu_enabled=vidu_enabled))


def plan_farewell_generation_failed(
    policy: SessionFarewellPolicy,
    reason: object,
    *,
    vidu_enabled: bool,
) -> tuple[SessionEndEffect, ...]:
    """Continue the spoken farewell after reporting a visual planning failure."""

    return (
        ReportFarewellFailureEffect(message=f"farewell recap: {reason}"),
        *plan_session_end_farewell_reply(policy, vidu_enabled=vidu_enabled),
    )


def plan_session_end_farewell_reply(
    policy: SessionFarewellPolicy,
    *,
    vidu_enabled: bool,
) -> tuple[SessionEndEffect, ...]:
    """Plan the provider-safe spoken farewell and final Vidu teardown."""

    if policy.spoken_reply_supported:
        effects: tuple[SessionEndEffect, ...] = (
            WaitForOmniIdleEffect(timeout_seconds=policy.reply_settle_seconds),
            SendFarewellOmniEffect(instruction=policy.omni_instruction),
            WaitForFarewellReplyEffect(timeout_seconds=policy.close_delay_seconds),
        )
    else:
        effects = (WaitForOmniIdleEffect(timeout_seconds=policy.reply_settle_seconds),)
    if vidu_enabled:
        return (*effects, FinishViduSessionEffect())
    return effects


__all__ = [
    "DEFAULT_FAREWELL_CLOSE_DELAY_SECONDS",
    "DEFAULT_FAREWELL_INSTRUCTION",
    "DEFAULT_FAREWELL_REPLY_SETTLE_SECONDS",
    "DEFAULT_FAREWELL_USER_TEXT",
    "ApplyFarewellVisualEffect",
    "FinishViduSessionEffect",
    "FreezeRecapDispatchEffect",
    "GenerateFarewellEffect",
    "PublishFarewellPromptEffect",
    "QuiesceRecapEffect",
    "ReportFarewellFailureEffect",
    "SendFarewellOmniEffect",
    "SessionEndEffect",
    "SessionFarewellPolicy",
    "StopSessionPlaybackEffect",
    "WaitForFarewellReplyEffect",
    "WaitForOmniIdleEffect",
    "plan_farewell_generation_failed",
    "plan_farewell_generation_succeeded",
    "plan_session_end_farewell_reply",
    "plan_session_end_start",
    "resolve_session_farewell_policy",
]
