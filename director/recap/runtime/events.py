from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Union

from ..state.accessories import AccessoryFeedback
from ..state.posture import BodyPostureState
from ..engine import ItemFeedback


@dataclass(frozen=True)
class SpeakingBaseline:
    subject: str
    video_prompt: Mapping[str, str]
    emitted_at: float


@dataclass(frozen=True)
class RecapPrompt:
    turn_id: int
    subject: str
    video_prompt: Mapping[str, str]
    changed_segments: list[int]
    request_id: str | None
    elapsed_seconds: float | None = None
    subject_raw: str = ""
    performance: str = ""
    emotion: str = ""
    degraded_stages: tuple[str, ...] = ()
    item: str = ""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    queue_revision: int | None = None
    active_reference_ids: tuple[str, ...] = ()
    accessory_feedback: AccessoryFeedback | None = None
    item_feedback: ItemFeedback | None = None
    posture_state: BodyPostureState | None = None
    stage_status: Mapping[str, str] | None = None
    fallback_used: str | None = None
    current_snapshot_merge_status: str | None = None
    source_reference_context: Mapping[str, object] | None = None
    stage_errors: Mapping[str, str] | None = None
    rejected_subject_raw: str | None = None
    performance_plan_raw: str | None = None
    turn_route: Mapping[str, object] | None = None


@dataclass(frozen=True)
class IdleBaseline:
    subject: str
    video_prompt: Mapping[str, str]
    emitted_at: float


@dataclass(frozen=True)
class RecapError:
    turn_id: int
    message: str
    reason: str | None = None
    diagnostics: Mapping[str, object] | None = None


RecapEvent = Union[SpeakingBaseline, RecapPrompt, IdleBaseline, RecapError]
