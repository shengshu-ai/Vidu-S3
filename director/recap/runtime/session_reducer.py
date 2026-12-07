"""Pure, replayable state reducer coordinating speech phase, action lifetime, reference boundaries,
prompt waterlines, and idle recovery for a live visual session without external I/O or clocks."""

from __future__ import annotations

import base64
import logging
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import Any, Literal, Union

from ..state.accessories import (
    AccessoryFeedback,
    AppearancePersistencePolicy,
    accessory_transition_kinds,
)
from ..motion.action_catalog import (
    _R2V_RECOMPOSE_BOILERPLATE,
    FRONT_FACING_RECOVERY_HOLD_SECONDS,
    action_prompt_hold_seconds,
    contains_body_turn_action,
)
from ..motion.action_plan import (
    ACTION_HOLD_KEY,
    ACTION_STEPS_KEY,
    decode_steps,
    encode_steps,
    step_feedback,
)
from ..state.baseline_posture import apply_stable_scene, normalize_stable_scene, stable_scene_candidate
from ..state.posture import BodyPostureState, posture_from_constraint, subject_pronouns
from ..state.body_observation import (
    BodyStateMoment,
    BodyStateObservation,
    BodyStateSentences,
    HeldHand,
    body_state_sentences,
    reference_name,
)
from ..engine import ItemFeedback, clean_marked_subject
from ..state.expression import (
    FacialExpressionState,
    apply_facial_expression_to_subject,
    without_facial_state_sentences,
)
from ..motion.interface_motion import INTERFACE_OP_KEY
from ..caption.document import PROMPT_AUTHORITY_PRIORITY, PromptAuthority
from ..caption.reference_caption import (
    DEFAULT_R2V_CAPTION_PROFILE,
    INSTANT_SWAP_SECONDS,
    PreparedReferencePrompt,
    R2VCaptionProfile,
    _default_caption_window_seconds,
    is_instant_swap,
    validate_caption_window_seconds,
    validate_transition_budget,
)
from ..reference.placement_table import r2v_slot_occupied_hands
from ..reference.queue import (
    _ACCESSORY_FEEDBACK_KIND_BY_SLOT,
    DEFAULT_MAX_HELD_R2V_OBJECTS,
    MAX_ACTIVE_R2V_REFERENCES,
    R2VQueueAcknowledgement,
    R2VQueueMutation,
    R2VQueueMutationPlan,
    R2VReferenceLayer,
    R2VReferenceQueueSnapshot,
    R2VReferenceReplacement,
    build_r2v_queue_snapshot,
    encode_r2v_queue_prompt,
    plan_r2v_target_snapshot,
    prepare_r2v_queue_prompt,
    r2v_boundary_target_snapshot,
    r2v_requested_body_rest,
    r2v_source_reference_context,
    rebase_r2v_turn_prompt,
)
from ..reference.references import (
    DEFAULT_R2V_MAIN_CACHE_POLICY,
    R2VMainCachePolicy,
    R2VReference,
    validate_r2v_main_cache_policy,
)
from ..state.speech import SpeechPromptPhase
from ..state.subject_roles import clean_subject_roles, subject_role_segments
from ..state.timing import TimingWindow
from ..caption.vidu_prompt import (
    ACCESSORY_TRANSITION_KEY,
    ViduPromptFormat,
    front_facing_recovery_vidu_prompt_document,
    neutralize_vidu_prompt_document,
    pop_expression_requested,
)

LIVE_VISUAL_STATE_SCHEMA = "vidu-s3.director.live-visual-state"
LIVE_VISUAL_STATE_SCHEMA_VERSION = 1
LiveActionStage = Literal[
    "none",
    "awaiting-apply",
    "holding",
    "recovery-awaiting-apply",
    "recovery",
    "settling",
]
logger = logging.getLogger(__name__)

LiveTimerKind = Literal[
    "action-hold",
    "front-facing-recovery",
    "action-apply",
    "reference-departure",
]

_REFERENCE_SETTLE_MIN_SECONDS = 1.0
_REFERENCE_SOURCE_HISTORY = 8
_LATE_ACTION_RELEASE_SECONDS = 1.0
_LATE_ACTION_TIMER_PREFIX = "late-action:"
_CONTENT_SOURCES = frozenset({None, "event", "deferred", "planned-step"})
REFERENCE_DEPARTURE_TIMEOUT_SECONDS = 20.0
LiveDepartureStage = Literal["awaiting-ack", "awaiting-media", "media-covered"]
_DEPARTURE_STAGES = ("awaiting-ack", "awaiting-media", "media-covered")
_ACTION_APPLY_GRACE_SECONDS = 2.0
_ACTION_FIRST_APPLY_GRACE_SECONDS = 10.0
_ACTION_APPLY_RESEND_SECONDS = 8.0
REFERENCE_DEPARTURE_RESEND_SECONDS = 8.0
REFERENCE_DEPARTURE_ACK_TIMEOUT_SECONDS = 60.0
_LIVE_ACTION_STAGES = {
    "none",
    "awaiting-apply",
    "holding",
    "recovery-awaiting-apply",
    "recovery",
    "settling",
}
_ACK_GATED_STAGES = frozenset({"awaiting-apply", "recovery-awaiting-apply", "settling"})


def _authority(value: object) -> PromptAuthority:
    if value not in PROMPT_AUTHORITY_PRIORITY:
        raise ValueError(f"unsupported prompt authority: {value!r}")
    return value  # type: ignore[return-value]


def _prompt(value: Mapping[str, object]) -> dict[str, str]:
    if not isinstance(value, Mapping) or not value:
        raise ValueError("prompt must be a non-empty mapping")
    result = {
        str(key).strip(): str(item).strip()
        for key, item in value.items()
        if str(key).strip() and str(item).strip()
    }
    if not result:
        raise ValueError("prompt must contain a non-empty field")
    return result


def _identifier(name: str, value: object) -> str:
    normalized = str(value or "").strip()
    if not normalized:
        raise ValueError(f"{name} cannot be blank")
    return normalized


def _non_negative(name: str, value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer")
    return value


def _positive(name: str, value: object) -> int:
    result = _non_negative(name, value)
    if result == 0:
        raise ValueError(f"{name} must be positive")
    return result


def _timestamp(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number")
    result = float(value)
    if result < 0:
        raise ValueError(f"{name} must be non-negative")
    return result


def validate_reference_settle_timeout(value: object) -> float | None:
    """Validate an optional transport ACK budget without changing action timing."""

    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(
            "reference_settle_timeout_seconds must be a positive finite number or None"
        )
    result = float(value)
    if not math.isfinite(result) or result <= 0:
        raise ValueError(
            "reference_settle_timeout_seconds must be a positive finite number or None"
        )
    return result


@dataclass(frozen=True)
class LiveSpeechState:
    phase: SpeechPromptPhase = SpeechPromptPhase.IDLE
    generation: int = 0
    response_id: str | None = None
    response_active: bool = False
    drain_pending: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.phase, SpeechPromptPhase):
            raise TypeError("speech phase must be a SpeechPromptPhase")
        _non_negative("speech generation", self.generation)
        if self.response_id is not None:
            object.__setattr__(
                self,
                "response_id",
                _identifier("response_id", self.response_id),
            )
        if self.drain_pending and not self.response_active:
            raise ValueError("speech drain cannot be pending without an active response")


@dataclass(frozen=True)
class DeferredLiveAction:
    turn_id: int
    prompt: Mapping[str, str]
    remaining_seconds: float | None = None
    authority: PromptAuthority = "recap"
    accessory_feedback: AccessoryFeedback | None = None
    item_feedback: ItemFeedback | None = None
    posture_state: BodyPostureState | None = None
    source_queue_revision: int | None = None
    paused: bool = False

    def __post_init__(self) -> None:
        _positive("turn_id", self.turn_id)
        if not isinstance(self.paused, bool):
            raise TypeError("deferred paused must be bool")
        object.__setattr__(self, "prompt", _prompt(self.prompt))
        object.__setattr__(self, "authority", _authority(self.authority))
        if self.accessory_feedback is not None and not isinstance(
            self.accessory_feedback,
            AccessoryFeedback,
        ):
            raise TypeError("deferred accessory_feedback must be an AccessoryFeedback")
        if self.item_feedback is not None and not isinstance(
            self.item_feedback,
            ItemFeedback,
        ):
            raise TypeError("deferred item_feedback must be an ItemFeedback")
        if self.posture_state is not None and not isinstance(
            self.posture_state,
            BodyPostureState,
        ):
            raise TypeError("deferred posture_state must be a BodyPostureState")
        if self.source_queue_revision is not None:
            _non_negative("source_queue_revision", self.source_queue_revision)
        if self.remaining_seconds is not None:
            object.__setattr__(
                self,
                "remaining_seconds",
                _timestamp("remaining_seconds", self.remaining_seconds),
            )


@dataclass(frozen=True)
class LateLiveAction:
    """An action held until reference work finishes, rebased at every committed boundary and released
    after `_LATE_ACTION_RELEASE_SECONDS` of reference inactivity without owning intermediate step
    prompts. Newer turns replace older ones in this slot, and provided prompts outrank Recap actions
    from the same turn."""

    action: DeferredLiveAction
    timer_id: str | None = None
    deadline: float | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.action, DeferredLiveAction):
            raise TypeError("late action must be a DeferredLiveAction")
        if (self.timer_id is None) != (self.deadline is None):
            raise ValueError("an armed late action requires both its timer and deadline")
        if self.timer_id is not None:
            object.__setattr__(self, "timer_id", _identifier("timer_id", self.timer_id))
        if self.deadline is not None:
            object.__setattr__(self, "deadline", _timestamp("deadline", self.deadline))


@dataclass(frozen=True)
class LiveActionState:
    generation: int = 0
    stage: LiveActionStage = "none"
    turn_id: int | None = None
    prompt: Mapping[str, str] | None = None
    settled_prompt: Mapping[str, str] | None = None
    recovery_prompt: Mapping[str, str] | None = None
    hold_seconds: float = 0.0
    deadline: float | None = None
    timer_id: str | None = None
    apply_effect_id: str | None = None
    authority: PromptAuthority = "recap"
    deferred_action: DeferredLiveAction | None = None
    scene_candidate: Mapping[str, str] | None = None
    posture_before: BodyPostureState | None = None
    reference_transition: R2VQueueMutationPlan | None = None
    reference_settle_timeout_seconds: float | None = None
    budgeted_transition: bool = False
    from_late_turn: bool = False
    serial_step_follows: bool = False
    deadline_after_resend: float | None = None

    @property
    def active(self) -> bool:
        return self.stage != "none"

    def __post_init__(self) -> None:
        _non_negative("action generation", self.generation)
        if not isinstance(self.from_late_turn, bool):
            raise TypeError("action from_late_turn must be bool")
        if not isinstance(self.budgeted_transition, bool):
            raise TypeError("action budgeted_transition must be bool")
        if self.budgeted_transition and (
            self.authority != "reference" or self.stage not in {"holding", "settling"}
        ):
            raise ValueError("only a holding or settling reference has a transition budget")
        if not isinstance(self.serial_step_follows, bool):
            raise TypeError("action serial_step_follows must be bool")
        if self.serial_step_follows and (
            self.authority != "reference" or self.stage not in {"holding", "settling"}
        ):
            raise ValueError("only a holding or settling reference is followed by a serial step")
        if self.serial_step_follows and self.deferred_action is not None:
            raise ValueError("a reference followed by a serial step keeps no deferred action")
        if self.scene_candidate is not None:
            object.__setattr__(
                self, "scene_candidate", normalize_stable_scene(self.scene_candidate)
            )
        if self.stage not in _LIVE_ACTION_STAGES:
            raise ValueError(f"unsupported live action stage: {self.stage!r}")
        if self.turn_id is not None:
            _positive("turn_id", self.turn_id)
        for name in ("prompt", "settled_prompt", "recovery_prompt"):
            value = getattr(self, name)
            if value is not None:
                object.__setattr__(self, name, _prompt(value))
        object.__setattr__(
            self,
            "hold_seconds",
            _timestamp("hold_seconds", self.hold_seconds),
        )
        if self.deadline is not None:
            object.__setattr__(self, "deadline", _timestamp("deadline", self.deadline))
        if self.deadline_after_resend is not None:
            object.__setattr__(
                self,
                "deadline_after_resend",
                _timestamp("deadline_after_resend", self.deadline_after_resend),
            )
            if self.stage != "awaiting-apply" and not (
                self.stage == "settling" and self.authority == "reference"
            ):
                raise ValueError(
                    "only an action awaiting its first ACK or a reference settle has a wake-up due"
                )
            if self.deadline is None or self.deadline_after_resend < self.deadline:
                raise ValueError("an action's wake-up must come before its deadline")
        if self.timer_id is not None:
            object.__setattr__(self, "timer_id", _identifier("timer_id", self.timer_id))
        if self.apply_effect_id is not None:
            object.__setattr__(
                self,
                "apply_effect_id",
                _identifier("apply_effect_id", self.apply_effect_id),
            )
        object.__setattr__(self, "authority", _authority(self.authority))
        object.__setattr__(
            self,
            "reference_settle_timeout_seconds",
            validate_reference_settle_timeout(self.reference_settle_timeout_seconds),
        )
        if self.reference_settle_timeout_seconds is not None and (
            self.authority != "reference" or self.stage not in {"holding", "settling"}
        ):
            raise ValueError("only a holding or settling reference may retain its ACK budget")
        if self.deferred_action is not None and not isinstance(
            self.deferred_action,
            DeferredLiveAction,
        ):
            raise TypeError("action deferred_action must be a DeferredLiveAction")
        if self.deferred_action is not None and self.authority != "reference":
            raise ValueError("only reference authority may hold a deferred action")
        if self.reference_transition is not None:
            if not isinstance(self.reference_transition, R2VQueueMutationPlan):
                raise TypeError("reference_transition must be an R2VQueueMutationPlan")
            if self.authority != "reference" or self.stage != "holding":
                raise ValueError("only a holding reference action may retain its transition")
        if self.stage in {"holding", "recovery"} and (
            self.timer_id is None or self.deadline is None
        ):
            raise ValueError(f"{self.stage} action requires timer_id and deadline")
        if (
            self.stage
            in {
                "awaiting-apply",
                "recovery-awaiting-apply",
                "settling",
            }
            and self.apply_effect_id is None
        ):
            raise ValueError(f"{self.stage} action requires apply_effect_id")


@dataclass(frozen=True)
class NativeMediaBoundary:
    """Media position where a native prompt ACK took effect, supplied exclusively by a provider adapter
    that stamped the epoch's input timeline."""

    epoch: int
    chunk_seq: int
    pts_ms: int

    def __post_init__(self) -> None:
        _non_negative("media boundary epoch", self.epoch)
        _non_negative("media boundary chunk_seq", self.chunk_seq)
        _non_negative("media boundary pts_ms", self.pts_ms)


@dataclass(frozen=True)
class PendingReferenceDeparture:
    """State tracking a departing object kept as a reference across `awaiting-ack`, `awaiting-media`,
    and `media-covered` stages until continuous video covers its exit."""

    reference_ids: tuple[str, ...]
    stage: LiveDepartureStage = "awaiting-ack"
    prompt_effect_id: str | None = None
    timer_id: str | None = None
    deadline: float | None = None
    timeout_seconds: float = REFERENCE_DEPARTURE_TIMEOUT_SECONDS
    boundary: NativeMediaBoundary | None = None
    budget_seconds: float | None = None
    deadline_after_resend: float | None = None

    def __post_init__(self) -> None:
        ids = tuple(self.reference_ids)
        if not ids or any(not isinstance(item, str) or not item for item in ids):
            raise ValueError("departure reference_ids must contain nonempty IDs")
        object.__setattr__(self, "reference_ids", ids)
        if self.stage not in _DEPARTURE_STAGES:
            raise ValueError(f"unsupported departure stage: {self.stage!r}")
        timeout = _timestamp("departure timeout_seconds", self.timeout_seconds)
        if timeout <= 0:
            raise ValueError("departure timeout_seconds must be positive")
        object.__setattr__(self, "timeout_seconds", timeout)
        if self.deadline is not None:
            object.__setattr__(self, "deadline", _timestamp("deadline", self.deadline))
        if self.deadline_after_resend is not None:
            object.__setattr__(
                self,
                "deadline_after_resend",
                _timestamp("departure deadline_after_resend", self.deadline_after_resend),
            )
            if self.stage != "awaiting-ack":
                raise ValueError("only a departure awaiting its ACK has a resend due")
            if self.deadline is None or self.deadline_after_resend < self.deadline:
                raise ValueError("a departure's resend must come before its ACK deadline")
        waiting = self.stage != "media-covered"
        if waiting and (self.timer_id is None or self.deadline is None):
            raise ValueError("a waiting departure requires its timer and deadline")
        if self.stage == "awaiting-ack" and self.prompt_effect_id is None:
            raise ValueError("a departure awaiting its ACK requires the departure prompt")
        if self.stage != "awaiting-ack" and (self.boundary is None or self.budget_seconds is None):
            raise ValueError("an acknowledged departure requires its boundary and budget")
        if self.boundary is not None and not isinstance(self.boundary, NativeMediaBoundary):
            raise TypeError("departure boundary must be a NativeMediaBoundary")
        object.__setattr__(self, "budget_seconds", validate_transition_budget(self.budget_seconds))


@dataclass(frozen=True)
class PendingReferenceBoundary:
    effect_id: str
    plan: R2VQueueMutationPlan
    target_snapshot: R2VReferenceQueueSnapshot
    requested_speech_generation: int
    deferred_action: DeferredLiveAction | None = None
    departure: PendingReferenceDeparture | None = None
    serial_step_follows: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "effect_id", _identifier("effect_id", self.effect_id))
        if not isinstance(self.serial_step_follows, bool):
            raise TypeError("pending reference serial_step_follows must be bool")
        if not isinstance(self.plan, R2VQueueMutationPlan):
            raise TypeError("pending reference plan must be an R2VQueueMutationPlan")
        if not isinstance(self.target_snapshot, R2VReferenceQueueSnapshot):
            raise TypeError("pending reference target must be an R2VReferenceQueueSnapshot")
        _non_negative(
            "requested_speech_generation",
            self.requested_speech_generation,
        )
        if self.deferred_action is not None and not isinstance(
            self.deferred_action, DeferredLiveAction
        ):
            raise TypeError("deferred_action must be a DeferredLiveAction")
        if self.departure is not None:
            if not isinstance(self.departure, PendingReferenceDeparture):
                raise TypeError("departure must be a PendingReferenceDeparture")
            mutation = self.plan.mutations[0] if len(self.plan.mutations) == 1 else None
            if (
                mutation is None
                or mutation.action != "pop"
                or (mutation.reference_id,) != self.departure.reference_ids
            ):
                raise ValueError("a departure boundary must pop exactly its departing object")


@dataclass(frozen=True)
class LivePromptWaterline:
    revision: int = 0
    queue_revision: int = 0
    epoch: int = 0
    chunk_seq: int = 0
    authority: PromptAuthority = "speech-phase"

    def __post_init__(self) -> None:
        _non_negative("waterline revision", self.revision)
        _non_negative("waterline queue_revision", self.queue_revision)
        _non_negative("waterline epoch", self.epoch)
        _non_negative("waterline chunk_seq", self.chunk_seq)
        object.__setattr__(self, "authority", _authority(self.authority))


@dataclass(frozen=True)
class LiveVisualState:
    schema_version: int
    trace_id: str
    queue_snapshot: R2VReferenceQueueSnapshot
    current_prompt: Mapping[str, str]
    item_feedback: ItemFeedback = ItemFeedback()
    speech: LiveSpeechState = LiveSpeechState()
    action: LiveActionState = LiveActionState()
    expression_state: FacialExpressionState = FacialExpressionState()
    expression_configured_turn: int = 0
    pending_reference: PendingReferenceBoundary | None = None
    pending_reference_intent_id: str | None = None
    latest_requested_turn: int = 0
    active_turn_id: int | None = None
    epoch: int = 0
    effect_sequence: int = 0
    pending_prompt_effect_id: str | None = None
    phase_dirty: bool = False
    closed: bool = False
    seen_event_ids: tuple[str, ...] = ()
    waterline: LivePromptWaterline = LivePromptWaterline()
    preserve_scene_state: bool = False
    reference_sources: tuple[Mapping[str, object], ...] = ()
    late_action: LateLiveAction | None = None
    serial_step_due: float | None = None
    body_generation: int = 0
    body_observation: BodyStateObservation | None = None

    @property
    def settled_prompt(self) -> dict[str, str]:
        """Committed baseline plus the currently committed reference snapshot."""

        return _resolved_prompt(self)

    def __post_init__(self) -> None:
        if (
            type(self.schema_version) is not int
            or self.schema_version != LIVE_VISUAL_STATE_SCHEMA_VERSION
        ):
            raise ValueError(f"unsupported live visual state schema: {self.schema_version!r}")
        object.__setattr__(self, "trace_id", _identifier("trace_id", self.trace_id))
        if not isinstance(self.queue_snapshot, R2VReferenceQueueSnapshot):
            raise TypeError("queue_snapshot must be an R2VReferenceQueueSnapshot")
        if not isinstance(self.item_feedback, ItemFeedback):
            raise TypeError("item_feedback must be an ItemFeedback")
        if not isinstance(self.preserve_scene_state, bool):
            raise TypeError("preserve_scene_state must be bool")
        if not isinstance(self.expression_state, FacialExpressionState):
            raise TypeError("expression_state must be a FacialExpressionState")
        object.__setattr__(self, "current_prompt", _prompt(self.current_prompt))
        _non_negative("latest_requested_turn", self.latest_requested_turn)
        _non_negative("effect_sequence", self.effect_sequence)
        _non_negative("epoch", self.epoch)
        if self.pending_prompt_effect_id is not None:
            object.__setattr__(
                self,
                "pending_prompt_effect_id",
                _identifier(
                    "pending_prompt_effect_id",
                    self.pending_prompt_effect_id,
                ),
            )
        if self.pending_reference_intent_id is not None:
            object.__setattr__(
                self,
                "pending_reference_intent_id",
                _identifier(
                    "pending_reference_intent_id",
                    self.pending_reference_intent_id,
                ),
            )
        if self.active_turn_id is not None:
            _positive("active_turn_id", self.active_turn_id)
        if len(set(self.seen_event_ids)) != len(self.seen_event_ids):
            raise ValueError("seen_event_ids must be unique")
        if self.waterline.queue_revision != self.queue_snapshot.revision:
            raise ValueError("prompt waterline queue revision must match committed queue snapshot")
        sources = tuple(self.reference_sources)
        if len(sources) > _REFERENCE_SOURCE_HISTORY or any(
            not isinstance(source, Mapping)
            or isinstance(source.get("revision"), bool)
            or not isinstance(source.get("revision"), int)
            for source in sources
        ):
            raise ValueError("reference_sources must be bounded source reference contexts")
        revisions = [int(source["revision"]) for source in sources]
        if revisions != sorted(set(revisions)) or (
            revisions and revisions[-1] >= self.queue_snapshot.revision
        ):
            raise ValueError("reference_sources must precede the committed queue revision")
        object.__setattr__(self, "reference_sources", sources)
        if self.late_action is not None and not isinstance(self.late_action, LateLiveAction):
            raise TypeError("late_action must be a LateLiveAction")
        if self.serial_step_due is not None:
            object.__setattr__(
                self, "serial_step_due", _timestamp("serial_step_due", self.serial_step_due)
            )
        _non_negative("body_generation", self.body_generation)
        if self.body_observation is not None and not isinstance(
            self.body_observation, BodyStateObservation
        ):
            raise TypeError("body_observation must be a BodyStateObservation")
        transition = self.action.reference_transition
        if transition is not None and (
            transition.base_revision + bool(transition.mutations) != self.queue_snapshot.revision
            or transition.next_layers != self.queue_snapshot.layers
            or transition.expected_reference_ids != self.queue_snapshot.reference_ids
        ):
            raise ValueError("reference transition must match the committed queue")
        if self.pending_reference is not None:
            pending = self.pending_reference
            if pending.plan.base_revision != self.queue_snapshot.revision:
                raise ValueError("pending reference plan must use the committed queue")
            if pending.target_snapshot.revision != self.queue_snapshot.revision + 1:
                raise ValueError("pending reference target must advance exactly once")
            if pending.plan.next_layers != pending.target_snapshot.layers:
                raise ValueError("pending reference plan and target snapshot disagree")
            if pending.plan.expected_reference_ids != pending.target_snapshot.reference_ids:
                raise ValueError("pending reference plan expected IDs and target snapshot disagree")
            if pending.plan.accessory_feedback != pending.target_snapshot.accessory_feedback:
                raise ValueError(
                    "pending reference plan accessory state and target snapshot disagree"
                )
            if pending.target_snapshot.appearance_policy != self.queue_snapshot.appearance_policy:
                raise ValueError("pending reference target appearance policy changed")
            if (
                pending.target_snapshot.max_size != self.queue_snapshot.max_size
                or pending.target_snapshot.max_held_objects != self.queue_snapshot.max_held_objects
            ):
                raise ValueError("pending reference target queue capacity policy changed")
        if self.pending_reference is not None and self.pending_reference_intent_id is not None:
            raise ValueError("reference intent must be cleared before boundary planning")


@dataclass(frozen=True)
class ApplyPromptEffect:
    effect_id: str
    prompt: Mapping[str, str]
    queue_snapshot: R2VReferenceQueueSnapshot
    speech_phase: SpeechPromptPhase
    authority: PromptAuthority
    neutral_body: bool = False
    retires_previous_action: bool = False
    reason: str = ""
    released_action: str = ""
    reference_transition: R2VQueueMutationPlan | None = None
    content_source: str | None = None
    reference_departure: tuple[str, ...] = ()
    supersedes: str | None = None
    resend_of: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "effect_id", _identifier("effect_id", self.effect_id))
        object.__setattr__(self, "prompt", _prompt(self.prompt))
        if self.content_source not in _CONTENT_SOURCES:
            raise ValueError(f"unsupported prompt content source: {self.content_source!r}")
        object.__setattr__(self, "reference_departure", tuple(self.reference_departure))
        if self.supersedes is not None:
            object.__setattr__(self, "supersedes", _identifier("supersedes", self.supersedes))
        if self.resend_of is not None:
            object.__setattr__(self, "resend_of", _identifier("resend_of", self.resend_of))


@dataclass(frozen=True)
class ApplyReferenceBoundaryEffect:
    effect_id: str
    plan: R2VQueueMutationPlan
    speech_phase: SpeechPromptPhase
    settled: bool = False


@dataclass(frozen=True)
class ScheduleLiveTimerEffect:
    timer_id: str
    kind: LiveTimerKind
    deadline: float


@dataclass(frozen=True)
class CancelLiveTimerEffect:
    timer_id: str


@dataclass(frozen=True)
class WaitForAudioDrainEffect:
    response_id: str | None
    speech_generation: int


@dataclass(frozen=True)
class TerminateLiveSessionEffect:
    reason: str


LiveVisualEffect = Union[
    ApplyPromptEffect,
    ApplyReferenceBoundaryEffect,
    ScheduleLiveTimerEffect,
    CancelLiveTimerEffect,
    WaitForAudioDrainEffect,
    TerminateLiveSessionEffect,
]


@dataclass(frozen=True)
class ActionRequested:
    event_id: str
    turn_id: int
    now: float


@dataclass(frozen=True)
class FacialExpressionConfigured:
    event_id: str
    expression_state: FacialExpressionState
    now: float


@dataclass(frozen=True)
class ActionReady:
    event_id: str
    turn_id: int
    prompt: Mapping[str, object]
    queue_revision: int
    now: float
    accessory_feedback: AccessoryFeedback | None = None
    item_feedback: ItemFeedback | None = None
    posture_state: BodyPostureState | None = None
    source_reference_context: Mapping[str, object] | None = None


@dataclass(frozen=True)
class ActionStopRequested:
    event_id: str
    now: float


@dataclass(frozen=True)
class ProvidedPromptReady:
    event_id: str
    prompt: Mapping[str, object]
    queue_revision: int
    now: float


@dataclass(frozen=True)
class ReferenceSnapshotRequested:
    event_id: str
    target_layers: Sequence[R2VReferenceLayer]
    now: float
    action_prompt: Mapping[str, object] | None = None
    action_turn_id: int | None = None
    intent_id: str | None = None
    vacated_layers: Sequence[R2VReferenceLayer] = ()
    instruction_continues: bool = False
    reasserted_ids: Sequence[str] = ()
    reference_replacements: Sequence[R2VReferenceReplacement] = ()
    departing_reference_ids: Sequence[str] = ()
    current_body_prompt: Mapping[str, str] | None = None
    departure_media_window: bool = False
    departure_timeout_seconds: float | None = None
    serial_step_follows: bool = False
    instruction_starts: bool = False

    def __post_init__(self) -> None:
        if self.current_body_prompt is not None:
            object.__setattr__(
                self,
                "current_body_prompt",
                MappingProxyType(r2v_requested_body_rest(self.current_body_prompt)),
            )


@dataclass(frozen=True)
class ReferenceIntentStarted:
    event_id: str
    intent_id: str
    now: float


@dataclass(frozen=True)
class ReferenceIntentFailed:
    event_id: str
    intent_id: str
    reason: str
    now: float


@dataclass(frozen=True)
class ReferenceBoundaryApplied:
    event_id: str
    effect_id: str
    queue_revision: int
    active_reference_ids: tuple[str, ...]
    removed_reference_ids: tuple[str, ...]
    revision: int
    epoch: int
    chunk_seq: int
    now: float
    transition_budget_seconds: float | None = None
    reference_settle_timeout_seconds: float | None = None

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "reference_settle_timeout_seconds",
            validate_reference_settle_timeout(self.reference_settle_timeout_seconds),
        )


@dataclass(frozen=True)
class ReferenceBoundaryFailed:
    event_id: str
    effect_id: str
    reason: str
    now: float


@dataclass(frozen=True)
class SpeechResponseStarted:
    event_id: str
    response_id: str
    turn_id: int | None
    now: float


@dataclass(frozen=True)
class SpeechAudioStarted:
    event_id: str
    response_id: str | None
    now: float


@dataclass(frozen=True)
class SpeechResponseDone:
    event_id: str
    response_id: str | None
    now: float


@dataclass(frozen=True)
class SpeechAudioDrained:
    event_id: str
    speech_generation: int
    response_id: str | None
    now: float


@dataclass(frozen=True)
class SpeechInterrupted:
    event_id: str
    now: float


@dataclass(frozen=True)
class PromptEffectApplied:
    event_id: str
    effect_id: str
    revision: int
    queue_revision: int
    epoch: int
    chunk_seq: int
    authority: PromptAuthority
    now: float
    media_boundary: NativeMediaBoundary | None = None
    transition_budget_seconds: float | None = None


@dataclass(frozen=True)
class ReferenceDepartureMediaObserved:
    """Continuous generated video of one epoch and queue, aggregated by the adapter."""

    event_id: str
    effect_id: str
    epoch: int
    queue_revision: int
    start_pts_ms: int
    end_pts_ms: int
    now: float


@dataclass(frozen=True)
class BodyStateObserved:
    """Adapter observation of `director.recap.state.body_observation` from the latest generated frame, retained as evidence
    while its queue revision and body generation remain current."""

    event_id: str
    observation: BodyStateObservation
    now: float


@dataclass(frozen=True)
class ReferenceDepartureFailed:
    """The adapter can no longer prove the departure's media window (gap, epoch)."""

    event_id: str
    effect_id: str
    reason: str
    now: float


@dataclass(frozen=True)
class PromptEffectFailed:
    event_id: str
    effect_id: str
    revision: int
    queue_revision: int
    epoch: int
    chunk_seq: int
    reason: str
    now: float


@dataclass(frozen=True)
class LiveTimerFired:
    event_id: str
    timer_id: str
    now: float


@dataclass(frozen=True)
class LiveIdleElapsed:
    event_id: str
    now: float


@dataclass(frozen=True)
class LiveSessionClosed:
    event_id: str
    reason: str = "session closed"


LiveVisualEvent = Union[
    FacialExpressionConfigured,
    ActionRequested,
    ActionReady,
    ActionStopRequested,
    ProvidedPromptReady,
    ReferenceIntentStarted,
    ReferenceIntentFailed,
    ReferenceSnapshotRequested,
    ReferenceBoundaryApplied,
    ReferenceBoundaryFailed,
    SpeechResponseStarted,
    SpeechAudioStarted,
    SpeechResponseDone,
    SpeechAudioDrained,
    SpeechInterrupted,
    PromptEffectApplied,
    PromptEffectFailed,
    ReferenceDepartureMediaObserved,
    ReferenceDepartureFailed,
    BodyStateObserved,
    LiveTimerFired,
    LiveIdleElapsed,
    LiveSessionClosed,
]


@dataclass(frozen=True)
class LiveVisualReduction:
    state: LiveVisualState
    effects: tuple[LiveVisualEffect, ...] = ()


def initialize_live_visual_state(
    trace_id: str,
    baseline: Mapping[str, object] | str,
    *,
    queue_snapshot: R2VReferenceQueueSnapshot | None = None,
    appearance_policy: AppearancePersistencePolicy | None = None,
    max_size: int = MAX_ACTIVE_R2V_REFERENCES,
    max_held_objects: int = DEFAULT_MAX_HELD_R2V_OBJECTS,
    preserve_scene_state: bool = False,
    adaptive_hand_placement: bool = False,
    reference_main_cache_policy: R2VMainCachePolicy = DEFAULT_R2V_MAIN_CACHE_POLICY,
) -> LiveVisualState:
    validate_r2v_main_cache_policy(reference_main_cache_policy)
    if (
        queue_snapshot is not None
        and appearance_policy is not None
        and queue_snapshot.appearance_policy != appearance_policy
    ):
        raise ValueError("queue snapshot and requested appearance policy disagree")
    snapshot = queue_snapshot or build_r2v_queue_snapshot(
        baseline,
        revision=0,
        appearance_policy=appearance_policy,
        max_size=max_size,
        max_held_objects=max_held_objects,
        adaptive_hand_placement=adaptive_hand_placement,
        reference_main_cache_policy=reference_main_cache_policy,
    )
    if queue_snapshot is not None:
        baseline_snapshot = build_r2v_queue_snapshot(baseline, revision=0)
        if baseline_snapshot.initial_prompt != snapshot.initial_prompt:
            raise ValueError("queue snapshot does not belong to the supplied baseline")
    return LiveVisualState(
        schema_version=LIVE_VISUAL_STATE_SCHEMA_VERSION,
        trace_id=trace_id,
        queue_snapshot=snapshot,
        current_prompt=snapshot.active_prompt,
        preserve_scene_state=preserve_scene_state,
        waterline=LivePromptWaterline(queue_revision=snapshot.revision),
    )


def start_live_visual_session(
    trace_id: str,
    baseline: Mapping[str, object] | str,
    *,
    queue_snapshot: R2VReferenceQueueSnapshot | None = None,
    appearance_policy: AppearancePersistencePolicy | None = None,
    max_size: int = MAX_ACTIVE_R2V_REFERENCES,
    max_held_objects: int = DEFAULT_MAX_HELD_R2V_OBJECTS,
    preserve_scene_state: bool = False,
    reference_main_cache_policy: R2VMainCachePolicy = DEFAULT_R2V_MAIN_CACHE_POLICY,
) -> LiveVisualReduction:
    """Initialize state and emit the package-owned initial prompt effect."""

    state = initialize_live_visual_state(
        trace_id,
        baseline,
        queue_snapshot=queue_snapshot,
        appearance_policy=appearance_policy,
        max_size=max_size,
        max_held_objects=max_held_objects,
        preserve_scene_state=preserve_scene_state,
        reference_main_cache_policy=reference_main_cache_policy,
    )
    return LiveVisualReduction(
        state,
        (
            ApplyPromptEffect(
                effect_id="session-initial",
                prompt=state.current_prompt,
                queue_snapshot=state.queue_snapshot,
                speech_phase=state.speech.phase,
                authority="reference",
                neutral_body=True,
                reason="session initialization",
            ),
        ),
    )


def _event_id(event: LiveVisualEvent) -> str:
    return _identifier("event_id", event.event_id)


def _event_now(event: LiveVisualEvent, state: LiveVisualState) -> float | None:
    """The event's own clock reading, or ``None`` for events that carry none."""

    value = getattr(event, "now", None)
    return None if value is None else float(value)


def _remember(state: LiveVisualState, event_id: str) -> LiveVisualState:
    return replace(state, seen_event_ids=(*state.seen_event_ids, event_id))


def _effect_sequence(effect_id: str, prefix: str) -> int | None:
    head, separator, tail = str(effect_id or "").rpartition(":")
    if separator and head == prefix and tail.isdigit():
        return int(tail)
    return None


def _is_stale_effect_id(
    effect_id: str,
    current_effect_id: str,
    *,
    prefix: str,
) -> bool:
    effect_sequence = _effect_sequence(effect_id, prefix)
    current_sequence = _effect_sequence(current_effect_id, prefix)
    return (
        effect_sequence is not None
        and current_sequence is not None
        and effect_sequence < current_sequence
    )


def _deferred_turn_is_current(
    state: LiveVisualState,
    deferred: DeferredLiveAction,
) -> bool:
    return state.latest_requested_turn == 0 or deferred.turn_id == state.latest_requested_turn


def _defer_during_reference_settle(
    state: LiveVisualState,
    deferred: DeferredLiveAction,
    *,
    now: float,
) -> LiveVisualState | None:
    action = state.action
    if not action.active or action.authority != "reference":
        return None
    if action.stage == "settling" or (action.deadline is not None and now >= action.deadline):
        return None
    current = action.deferred_action
    if current is not None and (
        PROMPT_AUTHORITY_PRIORITY[current.authority]
        > PROMPT_AUTHORITY_PRIORITY[deferred.authority]
        or (
            PROMPT_AUTHORITY_PRIORITY[current.authority]
            == PROMPT_AUTHORITY_PRIORITY[deferred.authority]
            and current.turn_id > deferred.turn_id
        )
    ):
        return state
    return replace(state, action=replace(action, deferred_action=deferred))


def _reference_work_running(state: LiveVisualState) -> bool:
    """Whether a reference intent, boundary or settle still owns what comes next."""

    return (
        state.pending_reference is not None
        or state.pending_reference_intent_id is not None
        or (state.action.active and state.action.authority == "reference")
    )


def _serial_step_may_follow(state: LiveVisualState) -> bool:
    """Return whether reference work has a pending intent, boundary, or budgeted transition hold that a
    serial instruction may still follow."""

    action = state.action
    return (
        state.pending_reference is not None
        or state.pending_reference_intent_id is not None
        or (action.active and action.authority == "reference" and action.budgeted_transition)
    )


def _in_serial_gap(state: LiveVisualState, *, now: float) -> bool:
    """Whether one step of a serial instruction just ended and the next is due."""

    due = state.serial_step_due
    return due is not None and now < due and not _reference_work_running(state)


def _instruction_continues(state: LiveVisualState, *, now: float) -> bool:
    """Return whether a new action must wait as a late action for a subsequent step of an active serial
    instruction."""

    action = state.action
    if action.active and action.authority == "reference":
        return action.serial_step_follows
    return _in_serial_gap(state, now=now)


def _park_late_action(
    state: LiveVisualState,
    action: DeferredLiveAction,
) -> tuple[LiveVisualState, tuple[LiveVisualEffect, ...]]:
    """Keep ``action`` waiting as the late action; a higher or newer one keeps its place."""

    current = state.late_action
    if current is not None and (
        PROMPT_AUTHORITY_PRIORITY[current.action.authority],
        current.action.turn_id,
    ) > (PROMPT_AUTHORITY_PRIORITY[action.authority], action.turn_id):
        return state, ()
    state, cancelled = _drop_late_action(state)
    return replace(state, late_action=LateLiveAction(action)), cancelled


def _wait_for_last_step(
    state: LiveVisualState,
    deferred: DeferredLiveAction | None,
    pending: PendingReferenceBoundary,
) -> tuple[LiveVisualState, DeferredLiveAction | None, tuple[LiveVisualEffect, ...]]:
    """Park an action that would otherwise be released at an intermediate serial boundary into the
    late-action slot, dropping new turns that rebase to a strict no-op."""

    if deferred is None or not pending.serial_step_follows:
        return state, deferred, ()
    if not deferred.paused and _is_strict_noop(
        state,
        deferred.prompt,
        accessory_feedback=deferred.accessory_feedback,
        item_feedback=deferred.item_feedback,
        posture_state=deferred.posture_state,
    ):
        return state, None, ()
    state, cancelled = _park_late_action(state, deferred)
    return state, None, cancelled


def _is_strict_noop(
    state: LiveVisualState,
    prompt: Mapping[str, str],
    *,
    accessory_feedback: AccessoryFeedback | None,
    item_feedback: ItemFeedback | None,
    posture_state: BodyPostureState | None,
) -> bool:
    """Return whether a Recap action matches the committed prompt after stripping Subject role markers
    and `"None"` Performance, with no Performance, feedback, or posture changes."""

    def plain(fields: Mapping[str, str]) -> dict[str, str]:
        result = dict(fields)
        if not _clean_performance(result):
            result.pop("Performance", None)
        if "Subject" in result:
            result["Subject"] = clean_subject_roles(result["Subject"])
        return result

    return (
        not _clean_performance(prompt)
        and plain(prompt) == plain(state.settled_prompt)
        and accessory_feedback in (None, state.queue_snapshot.accessory_feedback)
        and item_feedback in (None, state.item_feedback)
        and posture_state in (None, state.queue_snapshot.posture_state or BodyPostureState())
    )


def _drop_late_action(
    state: LiveVisualState,
) -> tuple[LiveVisualState, tuple[LiveVisualEffect, ...]]:
    late = state.late_action
    if late is None:
        return state, ()
    cancelled = (CancelLiveTimerEffect(late.timer_id),) if late.timer_id is not None else ()
    return replace(state, late_action=None), cancelled


def _time_late_action(result: LiveVisualReduction, *, now: float | None) -> LiveVisualReduction:
    """Arm the late action's release timer only when no reference work is running, disarming it if a
    subsequent reference step starts."""

    state = result.state
    late = state.late_action
    if late is None or state.closed:
        return result
    if _reference_work_running(state):
        if late.timer_id is None:
            return result
        return LiveVisualReduction(
            replace(state, late_action=LateLiveAction(late.action)),
            (*result.effects, CancelLiveTimerEffect(late.timer_id)),
        )
    if late.timer_id is not None or now is None:
        return result
    timer_id = f"{_LATE_ACTION_TIMER_PREFIX}{late.action.turn_id}"
    deadline = now + _LATE_ACTION_RELEASE_SECONDS
    return LiveVisualReduction(
        replace(state, late_action=LateLiveAction(late.action, timer_id, deadline)),
        (*result.effects, ScheduleLiveTimerEffect(timer_id, "action-hold", deadline)),
    )


def _release_late_action(
    state: LiveVisualState,
    late: LateLiveAction,
    *,
    now: float,
) -> LiveVisualReduction:
    """Play the late turn's action now that no reference work owns the next prompt."""

    state = replace(state, late_action=None)
    deferred = late.action
    if _reference_work_running(state):
        return LiveVisualReduction(replace(state, late_action=LateLiveAction(deferred)))
    state = replace(state, serial_step_due=None)
    if not _deferred_turn_is_current(state, deferred):
        return LiveVisualReduction(state)
    if not deferred.paused and _is_strict_noop(
        state,
        deferred.prompt,
        accessory_feedback=deferred.accessory_feedback,
        item_feedback=deferred.item_feedback,
        posture_state=deferred.posture_state,
    ):
        return LiveVisualReduction(state)
    state, effects = _deferred_action_for_prompt(
        state, deferred, now=now, from_late_turn=True
    )
    return LiveVisualReduction(state, effects)


def _pause_for_reference(
    state: LiveVisualState,
    *,
    now: float,
) -> tuple[LiveVisualState, DeferredLiveAction | None, tuple[LiveVisualEffect, ...]]:
    """Pause the active action as the new reference boundary's deferred action, or re-park it as a late
    action if it came from a late turn."""

    paused = _deferred_from_active(state, now=now)
    if paused is None or not state.action.from_late_turn:
        return state, paused, ()
    state, cancelled = _park_late_action(state, paused)
    return state, None, cancelled


def _next_effect_id(
    state: LiveVisualState,
    prefix: str,
) -> tuple[LiveVisualState, str]:
    sequence = state.effect_sequence + 1
    return replace(state, effect_sequence=sequence), f"{prefix}:{sequence}"


def _cancel_action_timer(
    state: LiveVisualState,
) -> tuple[LiveVisualState, tuple[LiveVisualEffect, ...]]:
    timer_id = state.action.timer_id
    generation = state.action.generation + 1
    cleared = LiveActionState(generation=generation)
    effects: tuple[LiveVisualEffect, ...] = (
        (CancelLiveTimerEffect(timer_id),) if timer_id is not None else ()
    )
    pending_prompt_effect_id = state.pending_prompt_effect_id
    if pending_prompt_effect_id == state.action.apply_effect_id:
        pending_prompt_effect_id = None
    return (
        replace(
            state,
            action=cleared,
            pending_prompt_effect_id=pending_prompt_effect_id,
        ),
        effects,
    )


def _held_scene_noun(holding: str) -> str:
    from ..state.scene_items import HOLDABLE_NOUNS

    found = ""
    for word in re.findall(r"[A-Za-z]+", holding.lower()):
        singular = word[:-1] if word.endswith("s") and word[:-1] in HOLDABLE_NOUNS else word
        if singular in HOLDABLE_NOUNS:
            found = singular
    return found


def _prompt_with_item_feedback(
    source: Mapping[str, object],
    feedback: ItemFeedback,
) -> dict[str, str]:
    prompt = _prompt(source)
    if feedback.reference_id is not None:
        return prompt
    if not feedback.holding_subject:
        if feedback.item:
            prompt["Item"] = feedback.item
        prompt["Subject"] = _without_retired_hold(prompt.get("Subject"), feedback.item)
        return prompt
    holding = clean_marked_subject(feedback.holding_subject).strip()
    subject = str(prompt.get("Subject") or "").strip()
    sentences = re.split(r"(?<=[.!?])(?=\s|$)|(?<=[。！？])", subject)
    idle_hands = re.compile(
        r"(?:\b(?:hands?|arms?)\b.{0,72}\b(?:empty|at (?:her|his|its|their) side|rest(?:s|ing)?|hang(?:s|ing)?)\b)",
        re.IGNORECASE,
    )
    retained = [sentence.strip() for sentence in sentences if not idle_hands.search(sentence)]
    retained = [sentence for sentence in retained if not _same_hold(sentence, holding)]
    retained_subject = " ".join(part for part in retained if part)
    segments = subject_role_segments(retained_subject)
    plain_subject = clean_subject_roles(retained_subject)
    if (
        segments
        and plain_subject != retained_subject
        and segments[-1][0] in {"D", "M", None}
        and re.search(r"\(\d+\)", plain_subject) is None
    ):
        segments.append(("H", holding))
        prompt["Subject"] = " ".join(
            f"({index}){'(' + role + ')' if role else ''} {text}"
            for index, (role, text) in enumerate(segments, 1)
        )
    else:
        prompt["Subject"] = " ".join(part for part in (retained_subject, holding) if part)
    if feedback.item:
        prompt["Item"] = feedback.item
    environment = str(prompt.get("Environment") or "")
    if environment:
        from ..state.scene_items import scene_items, scrub_object

        noun = _held_scene_noun(holding)
        if noun and any(item.noun == noun and not item.kind for item in scene_items(environment)):
            prompt["Environment"] = scrub_object(environment, noun)
    return prompt


_HOLD_VERB = re.compile(
    r"\b(?:holds?|holding|carr(?:y|ies|ying)|grips?|gripping|clutch(?:es|ing)?|cradl(?:es|ing))\b",
    re.IGNORECASE,
)
_HOLD_HAND = re.compile(r"\b(left|right|both)\s+hands?\b", re.IGNORECASE)
_HOLD_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "the",
        "her",
        "his",
        "their",
        "its",
        "in",
        "with",
        "at",
        "of",
        "and",
        "she",
        "he",
        "they",
        "hand",
        "hands",
        "left",
        "right",
        "both",
        "holds",
        "holding",
        "height",
        "chest",
        "front",
        "near",
        "beside",
        "behind",
        "above",
        "below",
        "over",
        "across",
    }
)


def _hold_nouns(sentence: str) -> frozenset[str]:
    after = _HOLD_VERB.split(sentence, maxsplit=1)
    words = re.findall(r"[a-z]+", (after[-1] if len(after) > 1 else "").lower())
    return frozenset(word for word in words if word not in _HOLD_STOPWORDS and len(word) > 2)


_REFERENCE_GUIDANCE = re.compile(
    r"^(?:Establish and then maintain\b|Keep the same person\b|Immediately recompose\b|"
    r"Carry the current visible state\b)",
    re.IGNORECASE,
)


def _same_hold(sentence: str, holding: str) -> bool:
    """True when ``sentence`` is another statement of the hold ``holding`` makes."""

    if not holding or not _HOLD_VERB.search(sentence) or not _HOLD_VERB.search(holding):
        return False
    hands = {match.group(1).lower() for match in _HOLD_HAND.finditer(sentence)}
    committed_hands = {match.group(1).lower() for match in _HOLD_HAND.finditer(holding)}
    if hands and committed_hands and not hands <= committed_hands:
        return False
    ours, theirs = _hold_nouns(sentence), _hold_nouns(holding)
    return bool(ours) and ours <= theirs


def _without_retired_hold(subject: object, item: str) -> str:
    """Remove baseline Subject hold sentences for objects released in the committed state
    (`holding_subject == ""`), preserving compound sentences that name additional props and retiring
    first-frame holds when `ItemFeedback` is explicitly empty."""

    text = str(subject or "").strip()
    if not text:
        return text
    item_text = str(item or "").strip()
    if item_text:
        committed = f"She holds {item_text.rstrip('.')}."
    else:
        from ..state.baseline_posture import current_static_holding

        committed = current_static_holding(text)
        if not committed:
            return text
    sentences = re.split(r"(?<=[.!?])(?=\s|$)|(?<=[。！？])", text)
    return " ".join(
        sentence.strip()
        for sentence in sentences
        if sentence.strip() and not _same_hold(sentence, committed)
    )


def _resolved_prompt(state: LiveVisualState) -> dict[str, str]:
    prompt = _prompt_with_item_feedback(
        state.queue_snapshot.prompt(),
        state.item_feedback,
    )
    retired = getattr(state.queue_snapshot, "retired_props", ())
    if retired and "Subject" in prompt:
        from ..reference.queue import _without_retired_sentences

        prompt["Subject"] = _without_retired_sentences(prompt["Subject"], retired)
    return prompt


def _commit_accessory_feedback(
    state: LiveVisualState,
    feedback: AccessoryFeedback | None,
) -> LiveVisualState:
    """Commit a runtime-generated appearance delta into reducer-owned baseline state."""

    if feedback is None or feedback == state.queue_snapshot.accessory_feedback:
        return state
    if not isinstance(feedback, AccessoryFeedback):
        raise TypeError("accessory_feedback must be an AccessoryFeedback")
    return replace(
        state,
        queue_snapshot=state.queue_snapshot.with_accessory_feedback(feedback),
    )


def _commit_posture_state(
    state: LiveVisualState,
    posture: BodyPostureState | None,
) -> LiveVisualState:
    """Commit the runtime's delivered body posture into the queue snapshot so subsequent rebuilt
    prompts preserve it."""

    if posture is None or posture == state.queue_snapshot.posture_state:
        return state
    if not isinstance(posture, BodyPostureState):
        raise TypeError("posture_state must be a BodyPostureState")
    return replace(
        state,
        queue_snapshot=state.queue_snapshot.with_posture_state(posture),
    )


def _commit_item_feedback(
    state: LiveVisualState,
    feedback: ItemFeedback | None,
) -> LiveVisualState:
    """Commit the package-generated held-item snapshot used by action recovery."""

    if feedback is None or feedback == state.item_feedback:
        return state
    if not isinstance(feedback, ItemFeedback):
        raise TypeError("item_feedback must be an ItemFeedback")
    object_reference_ids = {
        layer.id
        for layer in (*state.queue_snapshot.layers, *state.queue_snapshot.held_over_layers)
        if layer.application_kind == "object"
    }
    if (
        object_reference_ids or feedback.reference_id is not None
    ) and feedback.reference_id not in object_reference_ids:
        return state
    return replace(state, item_feedback=feedback)


def _apply_prompt(
    state: LiveVisualState,
    prompt: Mapping[str, object],
    *,
    authority: PromptAuthority,
    neutral_body: bool,
    reason: str,
    retires_previous_action: bool = False,
    released_from: str | None = None,
    content_source: str | None = None,
) -> tuple[LiveVisualState, ApplyPromptEffect]:
    state, effect_id = _next_effect_id(state, "prompt")
    normalized = _prompt(prompt)
    released_action = ""
    if (
        neutral_body
        and state.pending_reference is None
        and state.pending_reference_intent_id is None
        and not reason.startswith("failed prompt effect rolled back")
    ):
        outgoing = str(
            released_from
            if released_from is not None
            else state.current_prompt.get("Performance") or ""
        ).strip()
        if (
            outgoing
            and outgoing != str(normalized.get("Performance") or "").strip()
            and not _R2V_RECOMPOSE_BOILERPLATE.search(outgoing)
            and not re.search(r"\bImage\d+\b", outgoing)
            and not _REFERENCE_GUIDANCE.match(outgoing)
        ):
            released_action = outgoing
    return (
        replace(
            state,
            current_prompt=normalized,
            pending_prompt_effect_id=effect_id,
        ),
        ApplyPromptEffect(
            effect_id=effect_id,
            prompt=normalized,
            queue_snapshot=state.queue_snapshot,
            speech_phase=state.speech.phase,
            authority=authority,
            neutral_body=neutral_body,
            retires_previous_action=retires_previous_action,
            reason=reason,
            released_action=released_action,
            content_source=content_source,
            supersedes=state.pending_prompt_effect_id,
        ),
    )


def _ack_gated_stage(
    action: LiveActionState,
    *,
    stage: LiveActionStage,
    effect_id: str,
    now: float,
) -> tuple[LiveActionState, ScheduleLiveTimerEffect]:
    """Transition an action into an ACK-gated stage with its own deadline."""

    timeout = (
        action.reference_settle_timeout_seconds
        if stage == "settling" and action.authority == "reference"
        else None
    )
    deadline = now + (timeout if timeout is not None else _ACTION_APPLY_GRACE_SECONDS)
    timer_id = f"{stage}:{action.generation}"
    wake_up = now + _ACTION_APPLY_RESEND_SECONDS
    early = timeout is not None and wake_up < deadline
    return (
        replace(
            action,
            stage=stage,
            deadline=wake_up if early else deadline,
            timer_id=timer_id,
            apply_effect_id=effect_id,
            reference_transition=None,
            deadline_after_resend=deadline if early else None,
        ),
        ScheduleLiveTimerEffect(
            timer_id=timer_id,
            kind="action-apply",
            deadline=wake_up if early else deadline,
        ),
    )


def _gate_awaits_ack(state: LiveVisualState) -> bool:
    """Whether an ACK-gated action stage still waits for its own gate prompt."""

    action = state.action
    return (
        action.stage in _ACK_GATED_STAGES
        and action.apply_effect_id is not None
        and action.apply_effect_id == state.pending_prompt_effect_id
    )


def _without_reference_phase_debt(state: LiveVisualState) -> LiveVisualState:
    """A prompt composed now carries the current phase; a pending reference keeps its debt."""

    if state.pending_reference is not None or state.pending_reference_intent_id is not None:
        return state
    return replace(state, phase_dirty=False)


def _resend_action_prompt(state: LiveVisualState, *, now: float) -> LiveVisualReduction:
    """Resend an unacknowledged initial action prompt under a new effect ID with a fresh first-apply
    window before waiting for the watchdog or any ACK."""

    action = state.action
    watchdog = action.deadline_after_resend
    assert watchdog is not None and action.timer_id is not None
    gate = action.apply_effect_id
    effects: list[LiveVisualEffect] = []
    if gate is not None and gate == state.pending_prompt_effect_id:
        watchdog = max(watchdog, now + action.hold_seconds + _ACTION_FIRST_APPLY_GRACE_SECONDS)
        state, effect = _apply_prompt(
            state,
            state.current_prompt,
            authority=action.authority,
            neutral_body=False,
            reason=(
                f"action prompt resent: no native ACK after {_ACTION_APPLY_RESEND_SECONDS:g} s"
            ),
        )
        effects.append(replace(effect, resend_of=gate))
        action = replace(action, apply_effect_id=effect.effect_id)
        state = _without_reference_phase_debt(state)
    action = replace(action, deadline=watchdog, deadline_after_resend=None)
    timer = ScheduleLiveTimerEffect(action.timer_id, "action-apply", watchdog)
    return LiveVisualReduction(replace(state, action=action), (timer, *effects))


def _wake_reference_settle(state: LiveVisualState, *, now: float) -> LiveVisualReduction:
    """Emit a pending speech-phase prompt held back by a long reference settle so it takes over the
    settle's ACK while keeping the remaining ACK budget."""

    action = state.action
    final = action.deadline_after_resend
    assert final is not None and action.timer_id is not None
    following = now + _ACTION_APPLY_RESEND_SECONDS
    action = replace(
        action,
        deadline=min(following, final),
        deadline_after_resend=final if following < final else None,
    )
    state = replace(state, action=action)
    assert action.deadline is not None
    timer = ScheduleLiveTimerEffect(action.timer_id, "action-apply", action.deadline)
    if not (state.phase_dirty and _gate_awaits_ack(state)):
        return LiveVisualReduction(state, (timer,))
    state, effects = _send_phase_prompt(
        replace(state, phase_dirty=False),
        reason="speech phase held back behind an unacknowledged reference settle",
    )
    return LiveVisualReduction(state, (timer, *effects))


def _resend_departure_prompt(
    state: LiveVisualState,
    departure: PendingReferenceDeparture,
) -> LiveVisualReduction:
    """Resend an unacknowledged departure prompt under a new effect ID while preserving the original
    ACK deadline."""

    pending = state.pending_reference
    deadline = departure.deadline_after_resend
    assert pending is not None and deadline is not None and departure.timer_id is not None
    effects: list[LiveVisualEffect] = []
    if departure.prompt_effect_id == state.pending_prompt_effect_id:
        state, effect = _apply_prompt(
            state,
            state.current_prompt,
            authority="reference",
            neutral_body=False,
            reason=(
                "reference departure prompt resent: no native ACK after "
                f"{REFERENCE_DEPARTURE_RESEND_SECONDS:g} s"
            ),
        )
        effects.append(
            replace(
                effect,
                reference_departure=departure.reference_ids,
                resend_of=departure.prompt_effect_id,
            )
        )
        departure = replace(departure, prompt_effect_id=effect.effect_id)
        state = replace(state, phase_dirty=False)
    departure = replace(departure, deadline=deadline, deadline_after_resend=None)
    timer = ScheduleLiveTimerEffect(departure.timer_id, "reference-departure", deadline)
    return LiveVisualReduction(
        replace(state, pending_reference=replace(pending, departure=departure)),
        (timer, *effects),
    )


_PROP_LEAVES_RE = re.compile(
    r"\bout of (?:the |her |his |their )?(?:frame|camera(?:'s)? view|view|shot)\b"
    r"|\boff[- ]?screen\b"
    r"|\bhands?\s+(?:it|them|the\s+[a-z -]{2,30}?)\s+(?:over|to|off)\b"
    r"|\b(?:resting|lying|leaning|left|leaving|sitting)\b[^.!?]{0,30}\b(?:on|onto|against) the "
    r"(?:ground|floor|court|grass|surface)\b"
    r"|\b(?:propel|toss|throw|hurl|send|fling|pass|lob)\w*\b[^.!?]{0,50}"
    r"\b(?:toward|towards) the (?:camera|viewer|lens)\b|\bthrough the air\b"
    r"|\b(?:has\s+)?(?:left|leaves?|leaving) (?:her|his|their) (?:left |right |both )?hands?\b"
    r"|\breleas(?:es|ing|ed)\s+(?:her|his|their|the)\s+(?:grip|hold)\b"
    r"|\b(?:throws?|throwing|thrown|threw|hurls?|hurled|flings?|lobs?|launch(?:es|ing|ed)|"
    r"tosses?|tossing|tossed)\s+(?:it|the\s+[a-z -]{2,30}?)\b"
    r"|\bhaving\s+(?:thrown|tossed|launched|hurled)\b"
    r"|\breleas(?:es|ing|ed)\s+(?:it|the\s+[a-z -]{2,30}?)\s+(?:from|so|and)\b"
    r"|\bempty of\b|\btravel(?:s|ing)?\s+away\b"
    r"|\b(?:rests?|resting|lies|lying|places?|placing|sets?|setting|lays?|laying|lowers?|"
    r"guid(?:es|ing))\b[^.!?]{0,60}\b(?:on|onto|to)\s+the\s+(?:ground|floor|court|grass|surface)\b"
    r"|\breleas(?:es|ing|ed)\s+(?:her|his|their)\s+(?:left|right)\s+hand\s+from\b"
    r"|\b(?:both\s+)?hands\b[^.!?]{0,40}\b(?:empty|bare)\b"
    r"|\b(?:puts?|sets?|lays?|places?|leans?|drops?|tosses?|throws?|moves?|carries|takes?)\b"
    r"[^.!?]{0,60}\b(?:down|aside|away|over|out of|off|against"
    r"|on the (?:ground|floor|court|grass)|to the (?:ground|floor)|at her feet"
    r"|beside (?:her|him))\b",
    re.IGNORECASE,
)
_PROP_RETURNS_RE = re.compile(
    r"\b(?:picks?|takes?|brings?|retrieves?|grabs?|lifts?)\b[^.!?]{0,40}\b(?:back|again)\b"
    r"|\bpicks?\b[^.!?]{0,30}\bup\b",
    re.IGNORECASE,
)


def _prop_noun(sentence: str) -> str:
    match = re.search(
        r"\b(?:grips?|gripping|holds?|holding|carr(?:y|ies|ying)|clutch(?:es|ing)?)\s+(?:a|an|the|her|his)?\s*"
        r"([a-z' -]{2,40}?)(?=\s+(?:in|with|against|at|near|by|on)\b|[.,;]|$)",
        sentence,
        re.IGNORECASE,
    )
    words = re.findall(r"[a-z]+", match.group(1).lower()) if match else []
    return words[-1] if words else ""


_OTHER_OBJECT_LET_GO_RE = re.compile(
    r"\b(?:puts?|sets?|lays?|places?|drops?|tosses?|tossing|throws?|throwing|hurls?|flings?|"
    r"lobs?|releas(?:es|ing))\s+(?:the|a|an|her|his)\s+"
    r"(?!(?:[a-z-]+\s+){0,2}(?:grip|hold|hands?|fingers?|arms?)\b)(?:[a-z-]+\s+){0,2}[a-z-]+",
    re.IGNORECASE,
)


def _action_lets_go_of_the_prop(performance: str, sentence: str) -> bool:
    """Return whether the action releases an unnamed prop or the specific first-frame prop rather than
    a different named object."""

    noun = _prop_noun(sentence)
    text = " ".join(str(performance or "").split())

    def _other(match: re.Match[str]) -> str:
        span = match.group(0)
        return span if noun and re.search(rf"\b{re.escape(noun)}s?\b", span, re.IGNORECASE) else " "

    text = _OTHER_OBJECT_LET_GO_RE.sub(_other, text)
    return bool(_PROP_LEAVES_RE.search(text) and not _PROP_RETURNS_RE.search(text))


def _performance_removes(performance: str, sentence: str) -> bool:
    """Return whether the performance permanently removes the first-frame prop from the subject's hands
    rather than temporarily placing and retrieving it."""

    noun = _prop_noun(sentence)
    if not noun:
        return False
    text = " ".join(str(performance or "").split())
    if not re.search(rf"\b{re.escape(noun)}s?\b", text, re.IGNORECASE):
        return False
    return _action_lets_go_of_the_prop(text, sentence)


def _commit_retired_holds(
    state: LiveVisualState, subject: object, performance: object = ""
) -> LiveVisualState:
    """Record first-frame holds dropped by the Subject or removed by the action so the baseline stops
    restating them."""

    snapshot = state.queue_snapshot
    if not hasattr(snapshot, "with_retired_props"):
        return state
    from ..reference.references import r2v_native_held_props

    current = " ".join(str(subject or "").split())
    if not current:
        return state
    initial = str(snapshot.initial_prompt.get("Subject") or "")
    action_text = " ".join(str(performance or "").split())
    retired = tuple(
        prop.sentence.strip()
        for prop in r2v_native_held_props({"Subject": initial})
        if prop.sentence.strip()
        and (
            (
                " ".join(prop.sentence.split()) not in current
                and _action_lets_go_of_the_prop(action_text, prop.sentence)
            )
            or _performance_removes(action_text, prop.sentence)
        )
    )
    if not retired:
        return state
    updated = snapshot.with_retired_props(retired)
    if updated is snapshot:
        return state
    return replace(state, queue_snapshot=updated)


def _action_for_prompt(
    state: LiveVisualState,
    *,
    turn_id: int,
    prompt: Mapping[str, object],
    now: float,
    remaining_seconds: float | None = None,
    authority: PromptAuthority = "recap",
    accessory_feedback: AccessoryFeedback | None = None,
    item_feedback: ItemFeedback | None = None,
    posture_state: BodyPostureState | None = None,
    content_source: str = "event",
    from_late_turn: bool = False,
) -> tuple[LiveVisualState, tuple[LiveVisualEffect, ...]]:
    accessory_transition = accessory_transition_kinds(
        state.queue_snapshot.accessory_feedback,
        accessory_feedback,
        baseline_subject=str(state.queue_snapshot.initial_prompt.get("Subject") or ""),
    )
    state = _commit_accessory_feedback(state, accessory_feedback)
    posture_before = state.queue_snapshot.posture_state or BodyPostureState()
    state = _commit_posture_state(state, posture_state)
    state = _commit_item_feedback(state, item_feedback)
    state, cancelled = _cancel_action_timer(state)
    stored_prompt = _prompt(prompt)
    if authority == "recap" and str(stored_prompt.get("Performance") or "").strip():
        state = _commit_retired_holds(
            state, stored_prompt.get("Subject"), stored_prompt.get("Performance")
        )
    source_prompt = {
        k: v for k, v in stored_prompt.items() if k not in (ACTION_STEPS_KEY, ACTION_HOLD_KEY)
    }  # noqa: E501
    scene_candidate = None
    composition = state.queue_snapshot
    turn_prompt = source_prompt
    if state.preserve_scene_state and authority != "provided":
        scene_source = dict(source_prompt)
        if any(layer.application_kind == "background" for layer in composition.layers):
            scene_source.pop("Environment", None)
        scene_candidate = stable_scene_candidate(
            composition.initial_prompt, composition.stable_scene, scene_source
        )
        composition = composition.with_stable_scene(scene_candidate)
        turn_prompt = apply_stable_scene({**composition.prompt(), **source_prompt}, scene_candidate)
    rendered = composition.compose_turn_prompt(turn_prompt)
    if state.item_feedback.holding_subject and state.item_feedback.reference_id is None:
        rendered = _prompt_with_item_feedback(rendered, state.item_feedback)
    settled_baseline = _prompt_with_item_feedback(composition.prompt(), state.item_feedback)
    settled = neutralize_vidu_prompt_document(rendered, baseline_prompt=settled_baseline)
    reached = _reached_camera(source_prompt) if authority != "provided" else ""
    if reached:
        scene_candidate = normalize_stable_scene(
            {**composition.stable_scene, "Camera Language": reached}
        )
        settled = {**settled, "Camera Language": reached}
    planned_hold = _planned_hold(stored_prompt, rendered)
    duration = (
        float(remaining_seconds)
        if remaining_seconds is not None
        else planned_hold
        if planned_hold is not None
        else float(
            action_prompt_hold_seconds(
                rendered,
                transient_hold_seconds=composition.appearance_policy.transient_hold_seconds,
            )
        )
    )
    state, effect = _apply_prompt(
        state,
        {
            **rendered,
            **(
                {ACCESSORY_TRANSITION_KEY: ",".join(accessory_transition)}
                if accessory_transition and authority != "provided"
                else {}
            ),
            **(
                {INTERFACE_OP_KEY: source_prompt[INTERFACE_OP_KEY]}
                if source_prompt.get(INTERFACE_OP_KEY) and authority != "provided"
                else {}
            ),
        },
        authority=authority,
        neutral_body=False,
        reason="current action composed against current reference snapshot",
        content_source=content_source,
    )
    state = _without_reference_phase_debt(state)
    generation = state.action.generation
    timed = duration > 0
    apply_deadline = now + duration + _ACTION_FIRST_APPLY_GRACE_SECONDS if timed else None
    resend_at = now + _ACTION_APPLY_RESEND_SECONDS
    resend_due = apply_deadline is not None and resend_at < apply_deadline
    first_deadline = resend_at if resend_due else apply_deadline
    action = LiveActionState(
        generation=generation,
        stage="awaiting-apply" if timed else "none",
        turn_id=turn_id,
        prompt=stored_prompt,
        settled_prompt=settled,
        recovery_prompt=(
            front_facing_recovery_vidu_prompt_document(
                rendered,
                baseline_prompt=_resolved_prompt(state),
            )
            if contains_body_turn_action(
                "\n".join(rendered.get(field, "") for field in ("Subject", "Performance"))
            )
            else None
        ),
        hold_seconds=duration,
        deadline=first_deadline,
        timer_id=f"action-apply:{generation}" if timed else None,
        apply_effect_id=effect.effect_id if timed or state.preserve_scene_state else None,
        authority=authority,
        scene_candidate=scene_candidate,
        posture_before=posture_before,
        from_late_turn=from_late_turn,
        deadline_after_resend=apply_deadline if resend_due else None,
    )
    scheduled: tuple[LiveVisualEffect, ...] = (
        (
            ScheduleLiveTimerEffect(
                timer_id=f"action-apply:{generation}",
                kind="action-apply",
                deadline=first_deadline,
            ),
        )
        if timed and first_deadline is not None
        else ()
    )
    return replace(state, action=action), (*cancelled, *scheduled, effect)


def _deferred_action_for_prompt(
    state: LiveVisualState,
    deferred: DeferredLiveAction,
    *,
    now: float,
    content_source: str = "deferred",
    from_late_turn: bool = False,
) -> tuple[LiveVisualState, tuple[LiveVisualEffect, ...]]:
    """ Pass deferred action fields to _action_for_prompt against the current state while retaining
    source and late-turn options."""

    return _action_for_prompt(
        state,
        now=now,
        turn_id=deferred.turn_id,
        prompt=deferred.prompt,
        remaining_seconds=deferred.remaining_seconds,
        authority=deferred.authority,
        accessory_feedback=deferred.accessory_feedback,
        item_feedback=deferred.item_feedback,
        posture_state=deferred.posture_state,
        content_source=content_source,
        from_late_turn=from_late_turn,
    )


_EDIT_STEP_HOLD_SECONDS = 3.0


def _planned_hold(stored_prompt: Mapping[str, str], rendered: Mapping[str, str]) -> float | None:
    """Return the user-requested hold duration, or a short fallback duration for an edit step."""

    has_action = bool(_clean_performance(rendered))
    raw = stored_prompt.get(ACTION_HOLD_KEY)
    if raw and (has_action or stored_prompt.get(ACTION_STEPS_KEY)):
        try:
            seconds = float(raw)
        except ValueError:
            seconds = 0.0
        if seconds > 0:
            return seconds
    if not has_action and stored_prompt.get(ACTION_STEPS_KEY):
        return _EDIT_STEP_HOLD_SECONDS
    return None


def _next_planned_step(state: LiveVisualState, *, now: float) -> LiveVisualReduction | None:
    """The hold of one step of a spoken sequence ended: play the next step, not the baseline."""

    action = state.action
    if (
        action.stage != "holding"
        or action.prompt is None
        or action.turn_id is None
        or action.turn_id != state.latest_requested_turn
        or action.authority != "recap"
        or not action.prompt.get(ACTION_STEPS_KEY)
    ):
        return None
    steps = decode_steps(action.prompt[ACTION_STEPS_KEY])
    if not steps:
        return None
    step, rest = steps[0], steps[1:]
    prompt = dict(step["prompt"])
    if rest:
        prompt[ACTION_STEPS_KEY] = encode_steps(rest)
    if step.get("hold"):
        prompt[ACTION_HOLD_KEY] = str(step["hold"])
    item, accessory, posture = step_feedback(step)
    state = replace(state, action=LiveActionState(generation=action.generation + 1))
    state, effects = _action_for_prompt(
        state,
        now=now,
        turn_id=action.turn_id,
        prompt=prompt,
        authority="recap",
        accessory_feedback=accessory,
        item_feedback=item,
        posture_state=posture,
        content_source="planned-step",
        from_late_turn=action.from_late_turn,
    )
    return LiveVisualReduction(state, effects)


def _deferred_from_active(
    state: LiveVisualState,
    *,
    now: float,
) -> DeferredLiveAction | None:
    action = state.action
    if not action.active or action.prompt is None or action.turn_id is None:
        return None
    if action.authority == "reference":
        return None
    if action.stage not in {"awaiting-apply", "holding"}:
        return None
    remaining = None
    if action.stage == "awaiting-apply":
        remaining = action.hold_seconds if action.hold_seconds > 0 else None
    elif action.deadline is not None:
        remaining = max(0.0, action.deadline - now)
    elif action.hold_seconds > 0:
        remaining = action.hold_seconds
    if remaining is not None and remaining <= 0:
        return None
    return DeferredLiveAction(
        turn_id=action.turn_id,
        prompt=action.prompt,
        remaining_seconds=remaining,
        authority=action.authority,
        item_feedback=state.item_feedback,
        posture_state=state.queue_snapshot.posture_state,
        paused=True,
    )


def _rebase_deferred_reference_action(
    deferred: DeferredLiveAction | None,
    previous: R2VReferenceQueueSnapshot,
    current: R2VReferenceQueueSnapshot,
) -> DeferredLiveAction | None:
    if deferred is None:
        return None
    item_feedback = deferred.item_feedback
    current_ids = {layer.id for layer in (*current.layers, *current.held_over_layers)}
    if (
        item_feedback is not None
        and item_feedback.reference_id is not None
        and item_feedback.reference_id not in current_ids
    ):
        item_feedback = None
    if deferred.source_queue_revision == current.revision:
        return replace(deferred, item_feedback=item_feedback)
    return replace(
        deferred,
        prompt=_rebase_retired_reference_prompt(deferred.prompt, previous, current),
        item_feedback=_rebased_item_feedback(item_feedback, previous, current),
        accessory_feedback=_rebased_accessory_feedback(
            deferred.accessory_feedback, previous, current
        ),
        source_queue_revision=current.revision,
    )


def _reference_identities(snapshot: R2VReferenceQueueSnapshot) -> set[tuple[str, str, str]]:
    return {
        (layer.id, layer.application_kind, layer.semantic_slot)
        for layer in (*snapshot.layers, *snapshot.held_over_layers)
    }


def _rebase_retired_reference_prompt(
    prompt: Mapping[str, str],
    previous: R2VReferenceQueueSnapshot,
    current: R2VReferenceQueueSnapshot,
) -> dict[str, str]:
    if _reference_identities(previous) <= _reference_identities(current):
        return dict(prompt)
    return rebase_r2v_turn_prompt(prompt, previous, current)


def _feedback_names_retired_reference(
    feedback: ItemFeedback,
    previous: R2VReferenceQueueSnapshot,
    current: R2VReferenceQueueSnapshot,
) -> bool:
    """Return whether held-item feedback restates a reference removed by the queue change when
    evaluated through prompt rebasing."""

    sentences = [
        " ".join(sentence.split())
        for text in (clean_marked_subject(feedback.holding_subject), feedback.item)
        for sentence in re.split(r"(?<=[.!?。！？])\s+", str(text or "").strip())
        if sentence.strip()
    ]
    if not sentences:
        return False
    probe = " ".join(
        f"({index})(D) {sentence}" for index, sentence in enumerate(sentences, start=1)
    )
    rebased = rebase_r2v_turn_prompt({"Subject": probe}, previous, current)
    kept = " ".join(clean_subject_roles(str(rebased.get("Subject") or "")).split())
    return any(sentence not in kept for sentence in sentences)


def _rebased_item_feedback(
    feedback: ItemFeedback | None,
    previous: R2VReferenceQueueSnapshot,
    current: R2VReferenceQueueSnapshot,
) -> ItemFeedback | None:
    """Rebase held-item feedback generated against `previous` onto `current` so conversational holds of
    evicted or removed references are not committed, returning None when nothing remains."""

    if feedback is None:
        return None
    if feedback.reference_id is not None:
        current_ids = {layer.id for layer in (*current.layers, *current.held_over_layers)}
        return feedback if feedback.reference_id in current_ids else None
    if not (feedback.holding_subject or feedback.item):
        return feedback
    if _reference_identities(previous) <= _reference_identities(current):
        return feedback
    return None if _feedback_names_retired_reference(feedback, previous, current) else feedback


def reference_owned_accessory_feedback(
    feedback: AccessoryFeedback,
    *,
    previous_layers: Sequence[R2VReferenceLayer],
    current_layers: Sequence[R2VReferenceLayer],
    current_feedback: AccessoryFeedback,
    previous_feedback: AccessoryFeedback | None = None,
) -> AccessoryFeedback:
    """Resolve wearable accessory feedback across a queue change, preferring `current_feedback` for
    kinds whose wearable reference or committed state changed while keeping the turn's state for
    others."""

    def identities(layers: Sequence[R2VReferenceLayer]) -> set[tuple[str, str, str]]:
        return {(layer.id, layer.application_kind, layer.semantic_slot) for layer in layers}

    committed_states = current_feedback.as_dict()
    owned = {
        _ACCESSORY_FEEDBACK_KIND_BY_SLOT[slot]
        for _id, _kind, slot in identities(previous_layers) ^ identities(current_layers)
        if slot in _ACCESSORY_FEEDBACK_KIND_BY_SLOT
    }
    if previous_feedback is not None:
        previous_states = previous_feedback.as_dict()
        owned |= {
            kind
            for kind in {*previous_states, *committed_states}
            if previous_states.get(kind) != committed_states.get(kind)
        }
    if not owned:
        return feedback
    states, phrases = feedback.as_dict(), feedback.phrase_dict()
    committed_phrases = current_feedback.phrase_dict()
    for kind in owned:
        states.pop(kind, None)
        phrases.pop(kind, None)
        if kind in committed_states:
            states[kind] = committed_states[kind]
        if kind in committed_phrases:
            phrases[kind] = committed_phrases[kind]
    return AccessoryFeedback(tuple(states.items()), tuple(phrases.items()))


def _rebased_accessory_feedback(
    feedback: AccessoryFeedback | None,
    previous: R2VReferenceQueueSnapshot,
    current: R2VReferenceQueueSnapshot,
) -> AccessoryFeedback | None:
    if feedback is None:
        return None
    return reference_owned_accessory_feedback(
        feedback,
        previous_layers=(*previous.layers, *previous.held_over_layers),
        current_layers=(*current.layers, *current.held_over_layers),
        current_feedback=current.accessory_feedback,
    )


def rebase_turn_item_feedback(
    feedback: ItemFeedback | None,
    *,
    source_reference_context: Mapping[str, object],
    queue_revision: int,
    current: R2VReferenceQueueSnapshot,
) -> ItemFeedback | None:
    """Rebase a turn's held-item feedback from `queue_revision` onto `current` using the reducer's
    late-turn retirement rules."""

    source = _source_reference_snapshot(source_reference_context, queue_revision, current)
    return _rebased_item_feedback(feedback, source, current)


def _reference_settle_source(state: LiveVisualState) -> R2VReferenceQueueSnapshot | None:
    """The queue a settling reference transition started from, while it settles."""

    plan = state.action.reference_transition
    if plan is None:
        return None
    current = state.queue_snapshot
    return build_r2v_queue_snapshot(
        current.initial_prompt,
        revision=plan.base_revision,
        held_over_layers=plan.previous_layers,
        accessory_feedback=current.accessory_feedback,
        posture_state=current.posture_state,
        appearance_policy=current.appearance_policy,
        max_size=current.max_size,
        max_held_objects=current.max_held_objects,
        stable_scene=current.stable_scene,
        adaptive_hand_placement=current.adaptive_hand_placement,
        reference_main_cache_policy=current.reference_main_cache_policy,
        retired_props=current.retired_props,
    )


def _reference_settle_rebased_prompt(
    state: LiveVisualState, prompt: Mapping[str, str]
) -> dict[str, str]:
    previous = _reference_settle_source(state)
    if previous is None:
        return dict(prompt)
    return _rebase_retired_reference_prompt(prompt, previous, state.queue_snapshot)


def _remember_reference_source(
    sources: Sequence[Mapping[str, object]],
    snapshot: R2VReferenceQueueSnapshot,
) -> tuple[Mapping[str, object], ...]:
    """Retain ``snapshot``'s identities once a boundary moves the queue past it."""

    retained = [source for source in sources if source.get("revision") != snapshot.revision]
    retained.append(r2v_source_reference_context(snapshot))
    return tuple(retained[-_REFERENCE_SOURCE_HISTORY:])


def _retained_reference_source(
    state: LiveVisualState, queue_revision: int
) -> Mapping[str, object] | None:
    return next(
        (source for source in state.reference_sources if source.get("revision") == queue_revision),
        None,
    )


def _source_reference_snapshot(
    context: Mapping[str, object],
    queue_revision: int,
    current: R2VReferenceQueueSnapshot,
) -> R2VReferenceQueueSnapshot:
    """Decode only the bounded text metadata carried by the actual generation."""

    if not isinstance(context, Mapping) or set(context) != {
        "schema",
        "revision",
        "layers",
        "held_over_layers",
    }:
        raise ValueError("invalid source reference context fields")
    if context["schema"] != "vidu-s3.director.r2v-source-reference/v1":
        raise ValueError("unsupported source reference context schema")
    revision = _non_negative("source reference revision", context["revision"])
    if revision != queue_revision:
        raise ValueError("source reference context revision differs from the action")

    def layers(key: str) -> tuple[R2VReferenceLayer, ...]:
        raw = context[key]
        if not isinstance(raw, (list, tuple)) or (
            key == "layers" and len(raw) > MAX_ACTIVE_R2V_REFERENCES
        ):
            raise ValueError("source reference layers must match the queue capacity")
        result = []
        for item in raw:
            if not isinstance(item, Mapping) or set(item) != {
                "id",
                "kind",
                "application_kind",
                "description",
                "aliases",
                "semantic_slot",
            }:
                raise ValueError("invalid source reference layer fields")
            if any(
                not isinstance(item[k], str)
                for k in ("id", "kind", "application_kind", "description", "semantic_slot")
            ):
                raise ValueError("source reference identity must be text")
            aliases = item["aliases"]
            if not isinstance(aliases, (list, tuple)) or any(
                not isinstance(a, str) for a in aliases
            ):
                raise ValueError("source reference aliases must be text")
            result.append(
                R2VReferenceLayer(
                    R2VReference(
                        id=item["id"],
                        kind=item["kind"],
                        description=item["description"],
                        application_kind=item["application_kind"],
                        aliases=tuple(aliases),
                    ),
                    item["semantic_slot"],
                )
            )
        return tuple(result)

    active, carried = layers("layers"), layers("held_over_layers")
    identifiers = [layer.id for layer in (*active, *carried)]
    if len(identifiers) != len(set(identifiers)):
        raise ValueError("source reference context contains duplicate identities")
    return build_r2v_queue_snapshot(
        current.initial_prompt,
        revision=revision,
        layers=active,
        held_over_layers=carried,
        appearance_policy=current.appearance_policy,
        max_size=current.max_size,
        max_held_objects=current.max_held_objects,
        reference_main_cache_policy=current.reference_main_cache_policy,
        retired_props=current.retired_props,
    )


def _phase_prompt_effect(
    state: LiveVisualState,
    *,
    reason: str,
) -> tuple[LiveVisualState, tuple[LiveVisualEffect, ...]]:
    departure = _active_departure(state)
    if departure is not None and departure.stage == "awaiting-ack":
        return replace(state, phase_dirty=True), ()
    if departure is not None and departure.stage != "media-covered":
        state, effect = _apply_prompt(
            state,
            state.current_prompt,
            authority="reference",
            neutral_body=False,
            reason=reason,
        )
        effect = replace(effect, reference_departure=departure.reference_ids)
        return replace(state, phase_dirty=False), (effect,)
    if state.pending_reference is not None or state.pending_reference_intent_id is not None:
        return replace(state, phase_dirty=True), ()
    if _gate_awaits_ack(state):
        return replace(state, phase_dirty=True), ()
    return _send_phase_prompt(state, reason=reason)


def _send_phase_prompt(
    state: LiveVisualState,
    *,
    reason: str,
) -> tuple[LiveVisualState, tuple[LiveVisualEffect, ...]]:
    """Resend the current prompt for the speech phase; it takes an awaited gate over."""

    state, effect = _apply_prompt(
        state,
        state.current_prompt,
        authority="speech-phase",
        neutral_body=False,
        reason=reason,
    )
    if state.action.authority == "reference" and state.action.stage == "holding":
        effect = replace(effect, reference_transition=state.action.reference_transition)
    if state.action.apply_effect_id is not None:
        state = replace(
            state,
            action=replace(
                state.action,
                apply_effect_id=effect.effect_id,
            ),
        )
    return state, (effect,)


def _reduce_facial_expression_configured(
    state: LiveVisualState, event: FacialExpressionConfigured
) -> LiveVisualReduction:
    if not isinstance(event.expression_state, FacialExpressionState):
        raise TypeError("expression_state must be a FacialExpressionState")
    if state.expression_state == event.expression_state:
        return LiveVisualReduction(state)
    updated = replace(
        state,
        expression_state=event.expression_state,
        expression_configured_turn=state.latest_requested_turn,
    )
    if state.pending_reference is not None or state.pending_reference_intent_id is not None:
        return LiveVisualReduction(replace(updated, phase_dirty=True))
    if state.pending_prompt_effect_id is not None or state.action.active:
        return LiveVisualReduction(updated)
    updated, effect = _apply_prompt(
        updated,
        state.current_prompt,
        authority="recap",
        neutral_body=False,
        reason="facial expression directive changed",
    )
    return LiveVisualReduction(updated, (effect,))


def _reduce_action_requested(
    state: LiveVisualState,
    event: ActionRequested,
) -> LiveVisualReduction:
    turn_id = _positive("turn_id", event.turn_id)
    _timestamp("now", event.now)
    if turn_id <= state.latest_requested_turn:
        return LiveVisualReduction(state)
    pending = state.pending_reference
    if (
        pending is not None
        and pending.deferred_action is not None
        and pending.deferred_action.turn_id < turn_id
    ):
        state = replace(
            state,
            pending_reference=replace(pending, deferred_action=None),
        )
    action = state.action
    if action.deferred_action is not None and action.deferred_action.turn_id < turn_id:
        state = replace(state, action=replace(action, deferred_action=None))
    cancelled: tuple[LiveVisualEffect, ...] = ()
    if state.late_action is not None and state.late_action.action.turn_id < turn_id:
        state, cancelled = _drop_late_action(state)
    return LiveVisualReduction(
        replace(
            state,
            latest_requested_turn=turn_id,
            active_turn_id=turn_id,
        ),
        cancelled,
    )


def _reduce_action_ready(
    state: LiveVisualState,
    event: ActionReady,
) -> LiveVisualReduction:
    turn_id = _positive("turn_id", event.turn_id)
    queue_revision = _non_negative("queue_revision", event.queue_revision)
    _timestamp("now", event.now)
    prompt = _prompt(event.prompt)
    if event.posture_state is None:
        inferred = posture_from_constraint(prompt.get("Additional Information"))
        if inferred is not None:
            event = replace(event, posture_state=inferred)
    if turn_id != state.latest_requested_turn:
        return LiveVisualReduction(state)
    waiting = state.late_action
    if waiting is not None and (
        PROMPT_AUTHORITY_PRIORITY[waiting.action.authority],
        waiting.action.turn_id,
    ) > (PROMPT_AUTHORITY_PRIORITY["recap"], turn_id):
        return LiveVisualReduction(state)
    pending = state.pending_reference
    maximum_revision = (
        pending.target_snapshot.revision if pending is not None else state.queue_snapshot.revision
    )
    if queue_revision > maximum_revision:
        return LiveVisualReduction(state)
    source_queue_revision = None
    accessory_feedback = event.accessory_feedback
    item_feedback = event.item_feedback
    source_context = event.source_reference_context
    if source_context is None and queue_revision < state.queue_snapshot.revision:
        source_context = _retained_reference_source(state, queue_revision)
        if source_context is None:
            logger.warning(
                "live action for turn %d refused: queue revision %d predates the retained "
                "reference history of revision %d and carries no generation source",
                turn_id,
                queue_revision,
                state.queue_snapshot.revision,
            )
            return LiveVisualReduction(state)
    if source_context is not None:
        source = _source_reference_snapshot(source_context, queue_revision, state.queue_snapshot)
        destination = state.queue_snapshot
        if (
            pending is not None
            and queue_revision == pending.target_snapshot.revision
            and _reference_identities(source) == _reference_identities(pending.target_snapshot)
        ):
            destination = pending.target_snapshot
        prompt = _rebase_retired_reference_prompt(prompt, source, destination)
        item_feedback = _rebased_item_feedback(item_feedback, source, destination)
        accessory_feedback = _rebased_accessory_feedback(accessory_feedback, source, destination)
        source_queue_revision = destination.revision
    late = queue_revision < state.queue_snapshot.revision

    def arrival(
        prompt_value: Mapping[str, object],
        item_feedback_value: ItemFeedback | None,
    ) -> DeferredLiveAction:
        return DeferredLiveAction(
            turn_id,
            prompt_value,
            accessory_feedback=accessory_feedback,
            item_feedback=item_feedback_value,
            posture_state=event.posture_state,
            source_queue_revision=source_queue_revision,
        )

    if late and _serial_step_may_follow(state):
        if any(
            deferred is not None
            and PROMPT_AUTHORITY_PRIORITY[deferred.authority] > PROMPT_AUTHORITY_PRIORITY["recap"]
            for deferred in (
                pending.deferred_action if pending is not None else None,
                state.action.deferred_action,
            )
        ):
            return LiveVisualReduction(state)
        state, cancelled = _park_late_action(state, arrival(prompt, item_feedback))
        return LiveVisualReduction(state, cancelled)
    if (
        (_reference_work_running(state) or _in_serial_gap(state, now=event.now))
        and queue_revision == state.queue_snapshot.revision
        and _is_strict_noop(
            state,
            prompt,
            accessory_feedback=accessory_feedback,
            item_feedback=item_feedback,
            posture_state=event.posture_state,
        )
    ):
        return LiveVisualReduction(state)
    if pending is not None:
        state, cancelled = _cancel_action_timer(state)
        if (
            pending.deferred_action is not None
            and PROMPT_AUTHORITY_PRIORITY[pending.deferred_action.authority]
            > PROMPT_AUTHORITY_PRIORITY["recap"]
        ):
            return LiveVisualReduction(state, cancelled)
        pending = replace(
            pending,
            deferred_action=arrival(prompt, item_feedback),
        )
        return LiveVisualReduction(
            replace(state, pending_reference=pending),
            cancelled,
        )
    if state.pending_reference_intent_id is not None:
        state, cancelled = _cancel_action_timer(state)
        return LiveVisualReduction(
            replace(
                state,
                action=replace(
                    state.action,
                    authority="reference",
                    deferred_action=arrival(prompt, item_feedback),
                ),
            ),
            cancelled,
        )
    if source_queue_revision != state.queue_snapshot.revision:
        settle_source = _reference_settle_source(state)
        if settle_source is not None:
            prompt = _rebase_retired_reference_prompt(prompt, settle_source, state.queue_snapshot)
            item_feedback = _rebased_item_feedback(
                item_feedback, settle_source, state.queue_snapshot
            )
    arrived = arrival(prompt, item_feedback)
    if _instruction_continues(state, now=event.now):
        state, cancelled = _park_late_action(state, arrived)
        return LiveVisualReduction(state, cancelled)
    deferred_state = _defer_during_reference_settle(state, arrived, now=event.now)
    if deferred_state is not None:
        return LiveVisualReduction(deferred_state)
    state, effects = _action_for_prompt(
        state,
        now=event.now,
        turn_id=turn_id,
        prompt=prompt,
        accessory_feedback=accessory_feedback,
        item_feedback=item_feedback,
        posture_state=event.posture_state,
        from_late_turn=late,
    )
    return LiveVisualReduction(state, effects)


def _reduce_provided_prompt(
    state: LiveVisualState,
    event: ProvidedPromptReady,
) -> LiveVisualReduction:
    reduction = _reduce_provided_prompt_content(state, event)
    if (
        reduction.state is state
        or reduction.state.late_action is None
        or reduction.state.late_action is not state.late_action
    ):
        return reduction
    dropped, cancelled = _drop_late_action(reduction.state)
    return LiveVisualReduction(dropped, (*reduction.effects, *cancelled))


def _reduce_provided_prompt_content(
    state: LiveVisualState,
    event: ProvidedPromptReady,
) -> LiveVisualReduction:
    _timestamp("now", event.now)
    queue_revision = _non_negative("queue_revision", event.queue_revision)
    prompt = _prompt(event.prompt)
    pending = state.pending_reference
    maximum_revision = (
        pending.target_snapshot.revision if pending is not None else state.queue_snapshot.revision
    )
    if queue_revision > maximum_revision:
        return LiveVisualReduction(state)
    turn_id = state.active_turn_id or state.latest_requested_turn or 1
    if pending is not None:
        state, cancelled = _cancel_action_timer(state)
        pending = replace(
            pending,
            deferred_action=DeferredLiveAction(
                turn_id,
                prompt,
                authority="provided",
            ),
        )
        return LiveVisualReduction(
            replace(state, pending_reference=pending),
            cancelled,
        )
    if state.pending_reference_intent_id is not None:
        state, cancelled = _cancel_action_timer(state)
        return LiveVisualReduction(
            replace(
                state,
                action=replace(
                    state.action,
                    authority="reference",
                    deferred_action=DeferredLiveAction(
                        turn_id,
                        prompt,
                        authority="provided",
                    ),
                ),
            ),
            cancelled,
        )
    prompt = _reference_settle_rebased_prompt(state, prompt)
    arrived = DeferredLiveAction(turn_id, prompt, authority="provided")
    if _instruction_continues(state, now=event.now):
        state, cancelled = _park_late_action(state, arrived)
        return LiveVisualReduction(state, cancelled)
    deferred_state = _defer_during_reference_settle(state, arrived, now=event.now)
    if deferred_state is not None:
        return LiveVisualReduction(deferred_state)
    state, effects = _action_for_prompt(
        state,
        now=event.now,
        turn_id=turn_id,
        prompt=prompt,
        authority="provided",
    )
    return LiveVisualReduction(state, effects)


def _reduce_action_stop(
    state: LiveVisualState,
    event: ActionStopRequested,
) -> LiveVisualReduction:
    _timestamp("now", event.now)
    departure = _active_departure(state)
    if departure is not None and departure.stage != "media-covered":
        pending = state.pending_reference
        assert pending is not None
        return _fail_reference_departure(
            replace(
                state,
                pending_reference=replace(pending, deferred_action=None),
                action=replace(state.action, deferred_action=None),
                active_turn_id=None,
            ),
            now=event.now,
            reason=reference_departure_failure_reason(event, stage=departure.stage),
        )
    if state.action.active and state.action.authority == "reference":
        return LiveVisualReduction(
            replace(
                state,
                action=replace(state.action, deferred_action=None),
                active_turn_id=None,
            )
        )
    state, cancelled = _cancel_action_timer(state)
    pending = state.pending_reference
    if pending is not None:
        state = replace(
            state,
            pending_reference=replace(pending, deferred_action=None),
            phase_dirty=True,
        )
        return LiveVisualReduction(state, cancelled)
    if state.pending_reference_intent_id is not None:
        return LiveVisualReduction(
            replace(
                state,
                action=replace(state.action, deferred_action=None),
                active_turn_id=None,
                phase_dirty=True,
            ),
            cancelled,
        )
    state, effect = _apply_prompt(
        state,
        _resolved_prompt(state),
        authority="lifecycle",
        neutral_body=True,
        retires_previous_action=True,
        reason="explicit action stop returns to current resolved baseline",
    )
    return LiveVisualReduction(state, (*cancelled, effect))


def _reduce_reference_intent_started(
    state: LiveVisualState,
    event: ReferenceIntentStarted,
) -> LiveVisualReduction:
    _timestamp("now", event.now)
    intent_id = _identifier("intent_id", event.intent_id)
    if state.pending_reference is not None:
        raise RuntimeError("a reference boundary is already pending")
    deferred = state.action.deferred_action
    if deferred is not None:
        deferred = replace(deferred, paused=True)
    state, paused, parked = _pause_for_reference(state, now=event.now)
    deferred = deferred or paused
    state, cancelled = _cancel_action_timer(state)
    return LiveVisualReduction(
        replace(
            state,
            action=replace(
                state.action,
                authority="reference",
                deferred_action=deferred,
            ),
            pending_reference_intent_id=intent_id,
            serial_step_due=None,
        ),
        (*parked, *cancelled),
    )


def _reduce_reference_intent_failed(
    state: LiveVisualState,
    event: ReferenceIntentFailed,
) -> LiveVisualReduction:
    _timestamp("now", event.now)
    intent_id = _identifier("intent_id", event.intent_id)
    if state.pending_reference_intent_id != intent_id:
        return LiveVisualReduction(state)
    deferred = state.action.deferred_action
    phase_dirty = state.phase_dirty
    state = replace(
        state,
        pending_reference_intent_id=None,
        phase_dirty=False,
    )
    if deferred is not None:
        state, effects = _deferred_action_for_prompt(state, deferred, now=event.now)
        return LiveVisualReduction(state, effects)
    if phase_dirty:
        state, effects = _phase_prompt_effect(
            state,
            reason=f"reference intent failed: {event.reason}",
        )
        return LiveVisualReduction(state, effects)
    return LiveVisualReduction(state)


def _reduce_reference_requested(
    state: LiveVisualState,
    event: ReferenceSnapshotRequested,
) -> LiveVisualReduction:
    now = _timestamp("now", event.now)
    if state.pending_reference is not None:
        raise RuntimeError("a reference boundary is already pending")
    if state.pending_reference_intent_id is not None:
        if event.intent_id != state.pending_reference_intent_id:
            return LiveVisualReduction(state)
    elif event.intent_id is not None:
        return LiveVisualReduction(state)
    deferred_before_plan = state.action.deferred_action
    if (
        event.instruction_starts
        and state.pending_reference_intent_id is None
        and deferred_before_plan is not None
    ):
        deferred_before_plan = replace(deferred_before_plan, paused=True)
    state = replace(state, pending_reference_intent_id=None, serial_step_due=None)
    plan = plan_r2v_target_snapshot(
        state.queue_snapshot,
        event.target_layers,
        vacated_layers=event.vacated_layers,
        instruction_continues=event.instruction_continues,
        reasserted_ids=event.reasserted_ids,
        reference_replacements=event.reference_replacements,
        departing_reference_ids=event.departing_reference_ids,
        current_body_prompt=event.current_body_prompt,
    )
    target_has_object = any(layer.application_kind == "object" for layer in plan.next_layers)
    if (
        state.item_feedback.holding_subject
        and state.item_feedback.reference_id is None
        and not target_has_object
    ):
        plan = replace(
            plan,
            transition_prompt=_prompt_with_item_feedback(
                plan.transition_prompt,
                state.item_feedback,
            ),
            settled_prompt=_prompt_with_item_feedback(
                plan.settled_prompt,
                state.item_feedback,
            ),
        )
    if not plan.mutations:
        deferred = deferred_before_plan
        released_from = "deferred"
        if event.action_prompt is not None:
            turn_id = event.action_turn_id or state.latest_requested_turn
            if turn_id <= 0:
                raise ValueError("action_turn_id is required without an active turn")
            deferred = DeferredLiveAction(turn_id, _prompt(event.action_prompt))
            released_from = "event"
        if deferred is None:
            if state.phase_dirty:
                state, effects = _phase_prompt_effect(
                    replace(state, phase_dirty=False),
                    reason="reference intent resolved without a queue mutation",
                )
                return LiveVisualReduction(state, effects)
            return LiveVisualReduction(state)
        state, effects = _deferred_action_for_prompt(
            state, deferred, now=now, content_source=released_from
        )
        return LiveVisualReduction(state, effects)
    deferred = None
    parked: tuple[LiveVisualEffect, ...] = ()
    if event.action_prompt is not None:
        turn_id = event.action_turn_id or state.latest_requested_turn
        if turn_id <= 0:
            raise ValueError("action_turn_id is required for a deferred action")
        deferred = DeferredLiveAction(turn_id, _prompt(event.action_prompt))
    else:
        state, paused, parked = _pause_for_reference(state, now=now)
        deferred = deferred_before_plan or paused
    state, cancelled = _cancel_action_timer(state)
    cancelled = (*parked, *cancelled)
    state = replace(state, pending_prompt_effect_id=None)
    target = r2v_boundary_target_snapshot(state.queue_snapshot, plan)
    state, effect_id = _next_effect_id(state, "reference")
    departing = r2v_departure_reference_ids(
        state.queue_snapshot, plan, media_window=event.departure_media_window
    )
    if departing:
        return _start_reference_departure(
            state,
            effect_id=effect_id,
            plan=plan,
            target=target,
            deferred=deferred,
            departing=departing,
            timeout=event.departure_timeout_seconds,
            now=now,
            cancelled=cancelled,
            serial_step_follows=event.serial_step_follows,
        )
    pending = PendingReferenceBoundary(
        effect_id=effect_id,
        plan=plan,
        target_snapshot=target,
        requested_speech_generation=state.speech.generation,
        deferred_action=deferred,
        serial_step_follows=event.serial_step_follows,
    )
    return LiveVisualReduction(
        replace(state, pending_reference=pending),
        (
            *cancelled,
            ApplyReferenceBoundaryEffect(
                effect_id=effect_id,
                plan=plan,
                speech_phase=state.speech.phase,
            ),
        ),
    )


def r2v_departure_reference_ids(
    snapshot: R2VReferenceQueueSnapshot,
    plan: R2VQueueMutationPlan,
    *,
    media_window: bool,
) -> tuple[str, ...]:
    """Return the reference ID tuple for a single active object marked as departing in the plan, or
    `()` when no media-window departure applies."""

    if not media_window or len(plan.mutations) != 1:
        return ()
    mutation = plan.mutations[0]
    reference_id = mutation.reference_id
    if mutation.action != "pop" or reference_id not in plan.departing_reference_ids:
        return ()
    if not any(
        layer.id == reference_id and layer.application_kind == "object" for layer in snapshot.layers
    ):
        return ()
    return (str(reference_id),)


def reference_departure_failure_reason(event: object, *, stage: str) -> str:
    """Format the canonical failure reason when reducing `event` aborts a reference departure at
    `stage` before its clear."""

    if isinstance(event, LiveTimerFired):
        return f"departure {stage} timed out"
    if isinstance(event, SpeechInterrupted):
        return "speech interruption changed the media epoch"
    if isinstance(event, ActionStopRequested):
        return "explicit action stop"
    if isinstance(event, PromptEffectApplied):
        return "the departure ACK carried no native media boundary or budget"
    if isinstance(event, PromptEffectFailed):
        return f"the departure prompt failed: {event.reason}"
    reason = getattr(event, "reason", None)
    if isinstance(reason, str) and reason:
        return reason
    return "the departure ended before its clear"


def _start_reference_departure(
    state: LiveVisualState,
    *,
    effect_id: str,
    plan: R2VQueueMutationPlan,
    target: R2VReferenceQueueSnapshot,
    deferred: DeferredLiveAction | None,
    departing: tuple[str, ...],
    timeout: float | None,
    now: float,
    cancelled: tuple[LiveVisualEffect, ...],
    serial_step_follows: bool = False,
) -> LiveVisualReduction:
    """Send the exit prompt against the queue that still holds the object."""

    timeout_seconds = REFERENCE_DEPARTURE_TIMEOUT_SECONDS if timeout is None else timeout
    ack_deadline = now + max(timeout_seconds, REFERENCE_DEPARTURE_ACK_TIMEOUT_SECONDS)
    resend_at = now + REFERENCE_DEPARTURE_RESEND_SECONDS
    state = replace(state, current_prompt=_resolved_prompt(state))
    state, prompt_effect = _apply_prompt(
        state,
        state.current_prompt,
        authority="reference",
        neutral_body=False,
        reason="reference departure keeps the object until its exit video exists",
    )
    state = replace(state, phase_dirty=False)
    prompt_effect = replace(prompt_effect, reference_departure=departing)
    timer_id = f"reference-departure:{effect_id.rsplit(':', 1)[-1]}"
    departure = PendingReferenceDeparture(
        reference_ids=departing,
        prompt_effect_id=prompt_effect.effect_id,
        timer_id=timer_id,
        deadline=min(resend_at, ack_deadline),
        timeout_seconds=timeout_seconds,
        deadline_after_resend=ack_deadline if resend_at < ack_deadline else None,
    )
    pending = PendingReferenceBoundary(
        effect_id=effect_id,
        plan=plan,
        target_snapshot=target,
        requested_speech_generation=state.speech.generation,
        deferred_action=deferred,
        departure=departure,
        serial_step_follows=serial_step_follows,
    )
    return LiveVisualReduction(
        replace(state, pending_reference=pending),
        (
            *cancelled,
            ScheduleLiveTimerEffect(timer_id, "reference-departure", departure.deadline),
            prompt_effect,
        ),
    )


def _active_departure(state: LiveVisualState) -> PendingReferenceDeparture | None:
    pending = state.pending_reference
    if pending is None or pending.departure is None:
        return None
    return pending.departure


def _fail_reference_departure(
    state: LiveVisualState,
    *,
    now: float,
    reason: str,
    effects: tuple[LiveVisualEffect, ...] = (),
) -> LiveVisualReduction:
    """Abort a pending reference departure before its clear without fabricating native failures,
    keeping the reference and queue committed and releasing any parked action."""

    pending = state.pending_reference
    assert pending is not None and pending.departure is not None
    departure = pending.departure
    if departure.timer_id is not None:
        effects = (*effects, CancelLiveTimerEffect(departure.timer_id))
    state = replace(
        state,
        pending_reference=None,
        pending_prompt_effect_id=None,
        phase_dirty=False,
    )
    deferred = pending.deferred_action
    if deferred is not None and deferred.source_queue_revision == pending.target_snapshot.revision:
        deferred = _rebase_deferred_reference_action(
            deferred, pending.target_snapshot, state.queue_snapshot
        )
    if deferred is not None and _deferred_turn_is_current(state, deferred):
        state, released = _deferred_action_for_prompt(state, deferred, now=now)
        return LiveVisualReduction(state, (*effects, *released))
    state, rollback = _apply_prompt(
        state,
        _resolved_prompt(state),
        authority="reference",
        neutral_body=False,
        reason=f"reference departure cancelled before its clear: {reason}",
    )
    return LiveVisualReduction(state, (*effects, rollback))


def _reduce_departure_media(
    state: LiveVisualState,
    event: ReferenceDepartureMediaObserved,
) -> LiveVisualReduction:
    _timestamp("now", event.now)
    departure = _active_departure(state)
    pending = state.pending_reference
    if (
        departure is None
        or pending is None
        or departure.stage != "awaiting-media"
        or event.effect_id != pending.effect_id
    ):
        return LiveVisualReduction(state)
    boundary = departure.boundary
    budget = departure.budget_seconds
    assert boundary is not None and budget is not None
    epoch = _non_negative("epoch", event.epoch)
    queue_revision = _non_negative("queue_revision", event.queue_revision)
    start = _non_negative("start_pts_ms", event.start_pts_ms)
    end = _non_negative("end_pts_ms", event.end_pts_ms)
    if (
        epoch != boundary.epoch
        or queue_revision != state.queue_snapshot.revision
        or start > boundary.pts_ms
        or end - boundary.pts_ms < round(budget * 1000)
    ):
        return LiveVisualReduction(state)
    effects: tuple[LiveVisualEffect, ...] = ()
    if departure.timer_id is not None:
        effects = (CancelLiveTimerEffect(departure.timer_id),)
    covered = replace(
        departure,
        stage="media-covered",
        prompt_effect_id=None,
        timer_id=None,
        deadline=None,
    )
    state = replace(
        state,
        pending_reference=replace(pending, departure=covered),
        pending_prompt_effect_id=None,
    )
    return LiveVisualReduction(
        state,
        (
            *effects,
            ApplyReferenceBoundaryEffect(
                effect_id=pending.effect_id,
                plan=pending.plan,
                speech_phase=state.speech.phase,
                settled=True,
            ),
        ),
    )


def _reduce_departure_failed(
    state: LiveVisualState,
    event: ReferenceDepartureFailed,
) -> LiveVisualReduction:
    now = _timestamp("now", event.now)
    departure = _active_departure(state)
    pending = state.pending_reference
    if (
        departure is None
        or pending is None
        or departure.stage == "media-covered"
        or event.effect_id != pending.effect_id
    ):
        return LiveVisualReduction(state)
    return _fail_reference_departure(
        state,
        now=now,
        reason=reference_departure_failure_reason(event, stage=departure.stage),
    )


def _reference_waterline(
    event: ReferenceBoundaryApplied,
) -> LivePromptWaterline:
    return LivePromptWaterline(
        revision=_non_negative("revision", event.revision),
        queue_revision=_non_negative("queue_revision", event.queue_revision),
        epoch=_non_negative("epoch", event.epoch),
        chunk_seq=_non_negative("chunk_seq", event.chunk_seq),
        authority="reference",
    )


def _validate_reference_acknowledgement(
    plan: R2VQueueMutationPlan,
    acknowledgement: R2VQueueAcknowledgement,
) -> None:
    expected_revision = plan.base_revision + bool(plan.mutations)
    if acknowledgement.queue_revision != expected_revision:
        raise ValueError(
            "R2V queue ACK revision mismatch: "
            f"expected {expected_revision}, got {acknowledgement.queue_revision}"
        )
    if acknowledgement.active_reference_ids != plan.expected_reference_ids:
        raise ValueError(
            "R2V queue ACK active ids mismatch: "
            f"expected {plan.expected_reference_ids!r}, "
            f"got {acknowledgement.active_reference_ids!r}"
        )
    if set(acknowledgement.evicted_reference_ids) != set(plan.removed_reference_ids):
        raise ValueError(
            "R2V queue ACK removed ids mismatch: "
            f"expected {plan.removed_reference_ids!r}, "
            f"got {acknowledgement.evicted_reference_ids!r}"
        )


def _reduce_reference_applied(
    state: LiveVisualState,
    event: ReferenceBoundaryApplied,
) -> LiveVisualReduction:
    now = _timestamp("now", event.now)
    pending = state.pending_reference
    if pending is None:
        if event.queue_revision <= state.queue_snapshot.revision:
            return LiveVisualReduction(state)
        raise ValueError("reference ACK has no pending boundary")
    if event.effect_id != pending.effect_id:
        if _is_stale_effect_id(
            event.effect_id,
            pending.effect_id,
            prefix="reference",
        ):
            return LiveVisualReduction(state)
        raise ValueError("reference ACK effect id mismatch")
    if pending.departure is not None and pending.departure.stage != "media-covered":
        raise ValueError("reference ACK arrived before its departure media window was covered")
    acknowledgement = R2VQueueAcknowledgement(
        queue_revision=event.queue_revision,
        active_reference_ids=event.active_reference_ids,
        evicted_reference_ids=event.removed_reference_ids,
    )
    _validate_reference_acknowledgement(pending.plan, acknowledgement)
    next_waterline = _reference_waterline(event)
    if (
        next_waterline.revision < state.waterline.revision
        or next_waterline.epoch < state.waterline.epoch
        or (
            next_waterline.epoch == state.waterline.epoch
            and next_waterline.chunk_seq < state.waterline.chunk_seq
        )
    ):
        raise ValueError("reference ACK regresses the prompt/media waterline")
    phase_dirty = state.phase_dirty
    item_feedback = state.item_feedback
    target_object_ids = {
        layer.id for layer in pending.target_snapshot.layers if layer.application_kind == "object"
    }
    if target_object_ids and item_feedback.reference_id not in target_object_ids:
        item_feedback = ItemFeedback()
    elif (
        item_feedback.reference_id is not None
        and item_feedback.reference_id not in pending.target_snapshot.reference_ids
    ):
        item_feedback = ItemFeedback()
    deferred = _rebase_deferred_reference_action(
        pending.deferred_action, state.queue_snapshot, pending.target_snapshot
    )
    late = state.late_action
    if late is not None:
        late_rebased = _rebase_deferred_reference_action(
            late.action, state.queue_snapshot, pending.target_snapshot
        )
        late = (
            LateLiveAction(late_rebased)
            if late_rebased is not None and _deferred_turn_is_current(state, late_rebased)
            else None
        )
    state = replace(
        state,
        queue_snapshot=pending.target_snapshot,
        item_feedback=item_feedback,
        pending_reference=None,
        phase_dirty=False,
        waterline=next_waterline,
        reference_sources=_remember_reference_source(state.reference_sources, state.queue_snapshot),
        late_action=late,
    )
    state = replace(state, current_prompt=_resolved_prompt(state))
    if deferred is not None and not _deferred_turn_is_current(state, deferred):
        deferred = None
    if pending.departure is not None:
        state, deferred, parked = _wait_for_last_step(state, deferred, pending)
        if pending.serial_step_follows:
            state = replace(state, serial_step_due=now + _LATE_ACTION_RELEASE_SECONDS)
        settled = _after_settled_departure(state, pending, deferred, phase_dirty, now=now)
        return LiveVisualReduction(settled.state, (*parked, *settled.effects))

    budget = validate_transition_budget(event.transition_budget_seconds)
    effects: tuple[LiveVisualEffect, ...] = ()
    if budget is not None:
        state, deferred, effects = _wait_for_last_step(state, deferred, pending)
    plan = pending.plan
    swap_only = budget is None and is_instant_swap(
        transition=True,
        layers=getattr(plan, "next_layers", ()),
        previous_layers=(
            *getattr(plan, "previous_layers", ()),
            *getattr(plan, "removed_layers", ()),
        ),
        appended_reference_ids=tuple(
            m.reference.id for m in getattr(plan, "mutations", ()) if m.reference is not None
        ),
        removed_reference_ids=tuple(getattr(plan, "removed_reference_ids", ())),
        departing_reference_ids=tuple(getattr(plan, "departing_reference_ids", ())),
        reference_replacements=tuple(getattr(plan, "reference_replacements", ())),
    )
    duration = max(
        budget if budget is not None else action_prompt_hold_seconds(plan.transition_prompt),
        INSTANT_SWAP_SECONDS if swap_only else _REFERENCE_SETTLE_MIN_SECONDS,
    )
    if duration > 0:
        generation = state.action.generation + 1
        timer_id = f"reference-settle:{generation}"
        action = LiveActionState(
            generation=generation,
            stage="holding",
            prompt=pending.plan.transition_prompt,
            settled_prompt=pending.plan.settled_prompt,
            hold_seconds=duration,
            deadline=now + duration,
            timer_id=timer_id,
            authority="reference",
            deferred_action=deferred,
            reference_transition=pending.plan,
            reference_settle_timeout_seconds=(
                event.reference_settle_timeout_seconds if budget is not None else None
            ),
            budgeted_transition=budget is not None,
            serial_step_follows=budget is not None and pending.serial_step_follows,
        )
        state = replace(
            state,
            action=action,
            current_prompt=pending.plan.transition_prompt,
            schema_version=LIVE_VISUAL_STATE_SCHEMA_VERSION,
        )
        effects = (
            *effects,
            ScheduleLiveTimerEffect(
                timer_id=timer_id,
                kind="action-hold",
                deadline=now + duration,
            ),
        )
    elif deferred is not None:
        state, released = _deferred_action_for_prompt(state, deferred, now=now)
        effects = (*effects, *released)
    if (
        phase_dirty
        or state.speech.generation != pending.requested_speech_generation
        or state.speech.phase is not SpeechPromptPhase.IDLE
    ):
        state, phase_effects = _phase_prompt_effect(
            state,
            reason="speech phase changed while reference boundary was pending",
        )
        effects = (*effects, *phase_effects)
    return LiveVisualReduction(state, effects)


def _after_settled_departure(
    state: LiveVisualState,
    pending: PendingReferenceBoundary,
    deferred: DeferredLiveAction | None,
    phase_dirty: bool,
    *,
    now: float,
) -> LiveVisualReduction:
    effects: tuple[LiveVisualEffect, ...] = ()
    if deferred is not None:
        state, effects = _deferred_action_for_prompt(state, deferred, now=now)
        return LiveVisualReduction(state, effects)
    if (
        phase_dirty
        or state.speech.generation != pending.requested_speech_generation
        or state.speech.phase is not SpeechPromptPhase.IDLE
    ):
        if pending.serial_step_follows:
            return LiveVisualReduction(replace(state, phase_dirty=True), effects)
        state, effects = _phase_prompt_effect(
            state,
            reason="speech phase changed while the departing reference was cleared",
        )
    return LiveVisualReduction(state, effects)


def _reduce_reference_failed(
    state: LiveVisualState,
    event: ReferenceBoundaryFailed,
) -> LiveVisualReduction:
    _timestamp("now", event.now)
    pending = state.pending_reference
    if pending is None:
        return LiveVisualReduction(state)
    if event.effect_id != pending.effect_id:
        if _is_stale_effect_id(
            event.effect_id,
            pending.effect_id,
            prefix="reference",
        ):
            return LiveVisualReduction(state)
        raise ValueError("reference failure effect id mismatch")
    if pending.departure is not None and pending.departure.stage != "media-covered":
        return _fail_reference_departure(
            state,
            now=event.now,
            reason=reference_departure_failure_reason(event, stage=pending.departure.stage),
        )
    state = replace(state, pending_reference=None, phase_dirty=False)
    deferred = pending.deferred_action
    if deferred is not None and deferred.source_queue_revision == pending.target_snapshot.revision:
        deferred = _rebase_deferred_reference_action(
            deferred, pending.target_snapshot, state.queue_snapshot
        )
    if deferred is not None and _deferred_turn_is_current(state, deferred):
        state, effects = _deferred_action_for_prompt(state, deferred, now=event.now)
        return LiveVisualReduction(state, effects)
    state, effects = _phase_prompt_effect(
        state,
        reason=f"reference boundary failed: {event.reason}",
    )
    return LiveVisualReduction(state, effects)


def _reduce_speech_started(
    state: LiveVisualState,
    event: SpeechResponseStarted,
) -> LiveVisualReduction:
    _timestamp("now", event.now)
    response_id = _identifier("response_id", event.response_id)
    if state.speech.response_active and state.speech.response_id == response_id:
        return LiveVisualReduction(state)
    generation = state.speech.generation + 1
    speech = LiveSpeechState(
        phase=SpeechPromptPhase.IDLE,
        generation=generation,
        response_id=response_id,
        response_active=True,
    )
    active_turn = event.turn_id
    if active_turn is not None:
        _positive("turn_id", active_turn)
    return LiveVisualReduction(replace(state, speech=speech, active_turn_id=active_turn))


def _reduce_speech_audio(
    state: LiveVisualState,
    event: SpeechAudioStarted,
) -> LiveVisualReduction:
    _timestamp("now", event.now)
    speech = state.speech
    if (
        speech.response_active
        and event.response_id is not None
        and event.response_id != speech.response_id
    ):
        return LiveVisualReduction(state)
    if _speech_phase_is_current(speech, SpeechPromptPhase.SPEAKING):
        return _retry_dirty_speech_phase(state)
    if not speech.response_active:
        speech = LiveSpeechState(
            phase=SpeechPromptPhase.SPEAKING,
            generation=speech.generation + 1,
            response_id=event.response_id,
            response_active=True,
        )
    else:
        speech = replace(
            speech,
            phase=SpeechPromptPhase.SPEAKING,
            drain_pending=False,
        )
    state = replace(state, speech=speech)
    return LiveVisualReduction(
        *_phase_prompt_effect(
            state,
            reason="assistant audio selected speaking mouth phase",
        )
    )


def _reduce_speech_done(
    state: LiveVisualState,
    event: SpeechResponseDone,
) -> LiveVisualReduction:
    _timestamp("now", event.now)
    speech = state.speech
    matches = speech.response_active and (
        event.response_id is None or event.response_id == speech.response_id
    )
    if not matches:
        return LiveVisualReduction(state)
    speech = replace(speech, drain_pending=True)
    return LiveVisualReduction(
        replace(state, speech=speech),
        (
            WaitForAudioDrainEffect(
                response_id=speech.response_id,
                speech_generation=speech.generation,
            ),
        ),
    )


def _reduce_speech_drained(
    state: LiveVisualState,
    event: SpeechAudioDrained,
) -> LiveVisualReduction:
    _timestamp("now", event.now)
    speech = state.speech
    matches = (
        speech.response_active
        and speech.drain_pending
        and event.speech_generation == speech.generation
        and event.response_id == speech.response_id
    )
    if not matches:
        return LiveVisualReduction(state)
    speech = LiveSpeechState(
        phase=SpeechPromptPhase.IDLE,
        generation=speech.generation,
    )
    state = replace(state, speech=speech, active_turn_id=None)
    return LiveVisualReduction(
        *_phase_prompt_effect(
            state,
            reason="matching audio drain selected idle mouth phase",
        )
    )


def _reduce_speech_interrupted(
    state: LiveVisualState,
    event: SpeechInterrupted,
) -> LiveVisualReduction:
    _timestamp("now", event.now)
    speech = LiveSpeechState(
        phase=SpeechPromptPhase.IDLE,
        generation=state.speech.generation + 1,
    )
    departure = _active_departure(state)
    if departure is not None and departure.stage != "media-covered":
        pending = state.pending_reference
        assert pending is not None
        return _fail_reference_departure(
            replace(
                state,
                speech=speech,
                active_turn_id=None,
                pending_reference=replace(pending, deferred_action=None),
                action=replace(state.action, deferred_action=None),
            ),
            now=event.now,
            reason=reference_departure_failure_reason(event, stage=departure.stage),
        )
    if state.action.active and state.action.authority == "reference":
        state = replace(
            state,
            speech=speech,
            active_turn_id=None,
        )
        state, effects = _phase_prompt_effect(
            state,
            reason="speech interruption preserves reference settle and deferred action",
        )
        return LiveVisualReduction(state, effects)
    state, cancelled = _cancel_action_timer(state)
    interrupted_action = str(state.current_prompt.get("Performance") or "")
    state = replace(
        state,
        speech=speech,
        active_turn_id=None,
        current_prompt=_resolved_prompt(state),
    )
    if state.pending_reference is not None or state.pending_reference_intent_id is not None:
        pending = (
            replace(state.pending_reference, deferred_action=None)
            if state.pending_reference is not None
            else None
        )
        return LiveVisualReduction(
            replace(
                state,
                pending_reference=pending,
                action=replace(state.action, deferred_action=None),
                phase_dirty=True,
            ),
            cancelled,
        )
    state, effect = _apply_prompt(
        state,
        _resolved_prompt(state),
        authority="speech-phase",
        neutral_body=True,
        retires_previous_action=True,
        reason="interruption invalidated old response and body action",
        released_from=interrupted_action,
    )
    return LiveVisualReduction(state, (*cancelled, effect))


def _speech_phase_is_current(speech: LiveSpeechState, phase: SpeechPromptPhase) -> bool:
    return (
        speech.phase is phase
        and not speech.drain_pending
        and speech.response_active == (phase is SpeechPromptPhase.SPEAKING)
    )


def _retry_dirty_speech_phase(state: LiveVisualState) -> LiveVisualReduction:
    """One audio event can retry a failed phase; pending work keeps its ownership."""

    if (
        not state.phase_dirty
        or state.pending_prompt_effect_id is not None
        or state.pending_reference is not None
        or state.pending_reference_intent_id is not None
    ):
        return LiveVisualReduction(state)
    return LiveVisualReduction(
        *_phase_prompt_effect(
            replace(state, phase_dirty=False),
            reason="matching audio retries failed speech phase",
        )
    )


def _reduce_prompt_applied(
    state: LiveVisualState,
    event: PromptEffectApplied,
) -> LiveVisualReduction:
    now = _timestamp("now", event.now)
    revision = _non_negative("revision", event.revision)
    queue_revision = _non_negative("queue_revision", event.queue_revision)
    epoch = _non_negative("epoch", event.epoch)
    chunk_seq = _non_negative("chunk_seq", event.chunk_seq)
    pending_effect_id = state.pending_prompt_effect_id
    initial_effect = (
        pending_effect_id is None
        and event.effect_id == "session-initial"
        and state.waterline.revision == 0
    )
    if event.effect_id != pending_effect_id and not initial_effect:
        return LiveVisualReduction(state)
    if queue_revision != state.queue_snapshot.revision:
        return LiveVisualReduction(state)
    if (
        revision < state.waterline.revision
        or epoch < state.waterline.epoch
        or (epoch == state.waterline.epoch and chunk_seq < state.waterline.chunk_seq)
    ):
        return LiveVisualReduction(state)
    phase_debt = state.phase_dirty and _gate_awaits_ack(state)
    serial_settle = (
        state.action.stage == "settling"
        and state.action.authority == "reference"
        and state.action.serial_step_follows
    )
    state = replace(
        state,
        pending_prompt_effect_id=None,
        phase_dirty=(
            state.phase_dirty
            if state.pending_reference is not None or state.pending_reference_intent_id is not None
            else False
        ),
    )
    waterline = LivePromptWaterline(
        revision=revision,
        queue_revision=queue_revision,
        epoch=epoch,
        chunk_seq=chunk_seq,
        authority=event.authority,
    )
    state = replace(state, waterline=waterline)
    departure = _active_departure(state)
    if (
        departure is not None
        and departure.stage == "awaiting-ack"
        and event.effect_id == departure.prompt_effect_id
    ):
        return _freeze_departure_boundary(state, departure, event, now=now)
    result = _reduce_gate_applied(state, event, now=now)
    if not phase_debt or result.state.pending_prompt_effect_id is not None:
        return result
    if serial_settle:
        return LiveVisualReduction(replace(result.state, phase_dirty=True), result.effects)
    state, phase_effects = _phase_prompt_effect(
        result.state, reason="speech phase held back while the gate prompt awaited its ACK"
    )
    return LiveVisualReduction(state, (*result.effects, *phase_effects))


def _reduce_gate_applied(
    state: LiveVisualState,
    event: PromptEffectApplied,
    *,
    now: float,
) -> LiveVisualReduction:
    """Advance the action whose gate prompt (or a periodic directive) was just applied."""

    action = state.action
    if event.effect_id != action.apply_effect_id:
        return LiveVisualReduction(state)
    if action.stage == "awaiting-apply":
        deadline = now + action.hold_seconds
        timer_id = f"action-hold:{action.generation}"
        watchdog = action.timer_id
        action = replace(
            action,
            stage="holding",
            deadline=deadline,
            timer_id=timer_id,
            apply_effect_id=None,
            deadline_after_resend=None,
        )
        return LiveVisualReduction(
            replace(state, action=action),
            (
                *((CancelLiveTimerEffect(watchdog),) if watchdog is not None else ()),
                ScheduleLiveTimerEffect(
                    timer_id=timer_id,
                    kind="action-hold",
                    deadline=deadline,
                ),
            ),
        )
    if action.stage == "recovery-awaiting-apply":
        deadline = now + FRONT_FACING_RECOVERY_HOLD_SECONDS
        timer_id = f"front-facing-recovery:{action.generation}"
        watchdog = action.timer_id
        action = replace(
            action,
            stage="recovery",
            deadline=deadline,
            timer_id=timer_id,
            apply_effect_id=None,
        )
        return LiveVisualReduction(
            replace(state, action=action),
            (
                *((CancelLiveTimerEffect(watchdog),) if watchdog is not None else ()),
                ScheduleLiveTimerEffect(
                    timer_id=timer_id,
                    kind="front-facing-recovery",
                    deadline=deadline,
                ),
            ),
        )
    if (state.preserve_scene_state and action.stage in {"settling", "none"}) or (
        action.scene_candidate is not None and action.stage == "settling"
    ):
        if action.scene_candidate is not None:
            state = replace(
                state,
                queue_snapshot=state.queue_snapshot.with_stable_scene(action.scene_candidate),
            )
        if action.stage == "none":
            return LiveVisualReduction(
                replace(state, action=LiveActionState(generation=action.generation + 1))
            )
    if action.stage == "settling":
        watchdog = action.timer_id
        cancelled = (CancelLiveTimerEffect(watchdog),) if watchdog is not None else ()
        deferred = action.deferred_action
        state = replace(
            state,
            action=LiveActionState(generation=action.generation + 1),
        )
        if action.authority == "reference" and action.serial_step_follows:
            state = replace(state, serial_step_due=now + _LATE_ACTION_RELEASE_SECONDS)
        if deferred is not None and _deferred_turn_is_current(state, deferred):
            state, effects = _deferred_action_for_prompt(state, deferred, now=now)
            return LiveVisualReduction(state, (*cancelled, *effects))
        return LiveVisualReduction(state, cancelled)
    return LiveVisualReduction(state)


def _freeze_departure_boundary(
    state: LiveVisualState,
    departure: PendingReferenceDeparture,
    event: PromptEffectApplied,
    *,
    now: float,
) -> LiveVisualReduction:
    budget = validate_transition_budget(event.transition_budget_seconds)
    if event.media_boundary is None or budget is None:
        return _fail_reference_departure(
            state,
            now=now,
            reason=reference_departure_failure_reason(event, stage=departure.stage),
        )
    if not isinstance(event.media_boundary, NativeMediaBoundary):
        raise TypeError("media_boundary must be a NativeMediaBoundary")
    pending = state.pending_reference
    assert pending is not None
    timer_id = f"{departure.timer_id}:media"
    deadline = now + budget + departure.timeout_seconds
    frozen = replace(
        departure,
        stage="awaiting-media",
        boundary=event.media_boundary,
        budget_seconds=budget,
        timer_id=timer_id,
        deadline=deadline,
        deadline_after_resend=None,
    )
    effects: tuple[LiveVisualEffect, ...] = (
        *((CancelLiveTimerEffect(departure.timer_id),) if departure.timer_id else ()),
        ScheduleLiveTimerEffect(timer_id, "reference-departure", deadline),
    )
    state = replace(state, pending_reference=replace(pending, departure=frozen))
    if state.phase_dirty:
        state, resent = _phase_prompt_effect(
            state, reason="speech phase held back while the departure prompt awaited its ACK"
        )
        state = replace(state, phase_dirty=True)
        effects = (*effects, *resent)
    return LiveVisualReduction(state, effects)


def _reduce_prompt_failed(
    state: LiveVisualState,
    event: PromptEffectFailed,
) -> LiveVisualReduction:
    _timestamp("now", event.now)
    _non_negative("revision", event.revision)
    _non_negative("queue_revision", event.queue_revision)
    _non_negative("epoch", event.epoch)
    _non_negative("chunk_seq", event.chunk_seq)
    if event.effect_id != state.pending_prompt_effect_id:
        return LiveVisualReduction(state)
    departure = _active_departure(state)
    if (
        departure is not None
        and departure.stage == "awaiting-ack"
        and event.effect_id == departure.prompt_effect_id
    ):
        return _fail_reference_departure(
            state,
            now=event.now,
            reason=reference_departure_failure_reason(event, stage=departure.stage),
        )
    state = replace(state, pending_prompt_effect_id=None)
    action = state.action
    if event.effect_id != action.apply_effect_id:
        return LiveVisualReduction(replace(state, phase_dirty=True))
    state, cancelled = _cancel_action_timer(state)
    if action.posture_before is not None and action.posture_before != (
        state.queue_snapshot.posture_state or BodyPostureState()
    ):
        state = replace(
            state,
            queue_snapshot=state.queue_snapshot.with_posture_state(action.posture_before),
        )
    if state.pending_reference is not None or state.pending_reference_intent_id is not None:
        return LiveVisualReduction(
            replace(state, phase_dirty=True),
            cancelled,
        )
    state, effect = _apply_prompt(
        state,
        _resolved_prompt(state),
        authority="lifecycle",
        neutral_body=True,
        retires_previous_action=True,
        reason=f"failed prompt effect rolled back: {event.reason}",
    )
    return LiveVisualReduction(state, (*cancelled, effect))


def _clean_performance(prompt: Mapping[str, object]) -> str:
    """The turn's Performance, with the engine's "(none)" / "None" read as empty."""

    text = str(prompt.get("Performance") or "").strip()
    return "" if text.strip("()").casefold() in ("", "none") else text


def _reached_camera(prompt: Mapping[str, object]) -> str:
    """The camera framing a planned move leaves behind, or "" when the turn is not one."""

    from ..motion.motion_plan import decode_op

    plan = decode_op(prompt.get(INTERFACE_OP_KEY))
    return plan.after_camera if plan is not None else ""


def _settle_action(
    state: LiveVisualState,
    *,
    now: float,
    reason: str,
) -> LiveVisualReduction:
    action = state.action
    settled = action.settled_prompt or _resolved_prompt(state)
    if state.preserve_scene_state and action.stage == "awaiting-apply":
        settled = _resolved_prompt(state)
        action = replace(action, scene_candidate=None, settled_prompt=settled)
    state, effect = _apply_prompt(
        state,
        settled,
        authority="lifecycle",
        neutral_body=True,
        retires_previous_action=True,
        reason=reason,
    )
    action, scheduled = _ack_gated_stage(
        action,
        stage="settling",
        effect_id=effect.effect_id,
        now=now,
    )
    state = _without_reference_phase_debt(state)
    return LiveVisualReduction(replace(state, action=action), (scheduled, effect))


def _reduce_timer(
    state: LiveVisualState,
    event: LiveTimerFired,
) -> LiveVisualReduction:
    now = _timestamp("now", event.now)
    action = state.action
    if event.timer_id.startswith(_LATE_ACTION_TIMER_PREFIX):
        late = state.late_action
        if late is None or event.timer_id != late.timer_id:
            return LiveVisualReduction(state)
        if late.deadline is not None and now < late.deadline:
            return LiveVisualReduction(state)
        return _release_late_action(state, late, now=now)
    departure = _active_departure(state)
    if departure is not None and event.timer_id == departure.timer_id:
        if departure.deadline is not None and now < departure.deadline:
            return LiveVisualReduction(state)
        if departure.stage == "awaiting-ack" and departure.deadline_after_resend is not None:
            return _resend_departure_prompt(state, departure)
        return _fail_reference_departure(
            state,
            now=now,
            reason=reference_departure_failure_reason(event, stage=departure.stage),
        )
    if event.timer_id != action.timer_id:
        return LiveVisualReduction(state)
    if action.deadline is not None and now < action.deadline:
        return LiveVisualReduction(state)
    if action.deadline_after_resend is not None:
        if now < action.deadline_after_resend:
            if action.stage == "awaiting-apply":
                return _resend_action_prompt(state, now=now)
            return _wake_reference_settle(state, now=now)
        action = replace(action, deadline=action.deadline_after_resend, deadline_after_resend=None)
        state = replace(state, action=action)
    deferred = action.deferred_action
    if (
        action.authority == "reference"
        and deferred is not None
        and _deferred_turn_is_current(state, deferred)
    ):
        state = replace(
            state,
            action=LiveActionState(generation=action.generation + 1),
        )
        state, effects = _deferred_action_for_prompt(state, deferred, now=now)
        return LiveVisualReduction(state, effects)
    next_step = _next_planned_step(state, now=now)
    if next_step is not None:
        return next_step
    if state.preserve_scene_state and action.stage == "awaiting-apply":
        return _settle_action(state, now=now, reason="unacknowledged action rolled back")
    if action.stage in {"holding", "awaiting-apply"} and action.recovery_prompt is not None:
        state, effect = _apply_prompt(
            state,
            action.recovery_prompt,
            authority="lifecycle",
            neutral_body=False,
            retires_previous_action=True,
            reason="body turn hold completed; recover front-facing",
        )
        recovering, scheduled = _ack_gated_stage(
            action,
            stage="recovery-awaiting-apply",
            effect_id=effect.effect_id,
            now=now,
        )
        return LiveVisualReduction(
            replace(_without_reference_phase_debt(state), action=recovering),
            (scheduled, effect),
        )
    if action.stage in {"holding", "recovery", "awaiting-apply"}:
        return _settle_action(
            state,
            now=now,
            reason="action lifecycle completed against latest resolved baseline",
        )
    if action.stage == "settling":
        pending_effect = state.pending_prompt_effect_id
        if pending_effect is not None and pending_effect == action.apply_effect_id:
            return _reduce_prompt_failed(
                state,
                PromptEffectFailed(
                    event_id=event.event_id,
                    effect_id=pending_effect,
                    revision=state.waterline.revision,
                    queue_revision=state.waterline.queue_revision,
                    epoch=state.waterline.epoch,
                    chunk_seq=state.waterline.chunk_seq,
                    reason="settling prompt was not acknowledged before its deadline",
                    now=now,
                ),
            )
        return LiveVisualReduction(
            replace(
                state,
                action=LiveActionState(generation=action.generation + 1),
            )
        )
    return LiveVisualReduction(state)


def _reduce_idle(
    state: LiveVisualState,
    event: LiveIdleElapsed,
) -> LiveVisualReduction:
    _timestamp("now", event.now)
    if (
        state.pending_reference is not None
        or state.pending_reference_intent_id is not None
        or state.speech.response_active
        or state.speech.drain_pending
        or state.action.active
    ):
        return LiveVisualReduction(state)
    state, effect = _apply_prompt(
        state,
        _resolved_prompt(state),
        authority="lifecycle",
        neutral_body=True,
        reason="idle elapsed with no higher-priority work",
    )
    return LiveVisualReduction(state, (effect,))


def reduce_live_visual_state(
    state: LiveVisualState,
    event: LiveVisualEvent,
) -> LiveVisualReduction:
    """Apply one event exactly once and return a new state plus transport effects."""

    if not isinstance(state, LiveVisualState):
        raise TypeError("state must be a LiveVisualState")
    event_id = _event_id(event)
    if event_id in state.seen_event_ids:
        return LiveVisualReduction(state)
    if state.closed:
        return LiveVisualReduction(_remember(state, event_id))

    entered = state
    if isinstance(event, FacialExpressionConfigured):
        result = _reduce_facial_expression_configured(state, event)
    elif isinstance(event, ActionRequested):
        result = _reduce_action_requested(state, event)
    elif isinstance(event, ActionReady):
        result = _reduce_action_ready(state, event)
    elif isinstance(event, ActionStopRequested):
        state, dropped = _drop_late_action(end_serial_reference_instruction(state))
        result = _reduce_action_stop(state, event)
        result = LiveVisualReduction(result.state, (*dropped, *result.effects))
    elif isinstance(event, ProvidedPromptReady):
        result = _reduce_provided_prompt(state, event)
    elif isinstance(event, ReferenceIntentStarted):
        result = _reduce_reference_intent_started(state, event)
    elif isinstance(event, ReferenceIntentFailed):
        result = _reduce_reference_intent_failed(state, event)
    elif isinstance(event, ReferenceSnapshotRequested):
        result = _reduce_reference_requested(state, event)
    elif isinstance(event, ReferenceBoundaryApplied):
        result = _reduce_reference_applied(state, event)
    elif isinstance(event, ReferenceBoundaryFailed):
        result = _reduce_reference_failed(state, event)
    elif isinstance(event, SpeechResponseStarted):
        result = _reduce_speech_started(state, event)
    elif isinstance(event, SpeechAudioStarted):
        result = _reduce_speech_audio(state, event)
    elif isinstance(event, SpeechResponseDone):
        result = _reduce_speech_done(state, event)
    elif isinstance(event, SpeechAudioDrained):
        result = _reduce_speech_drained(state, event)
    elif isinstance(event, SpeechInterrupted):
        dropped: tuple[LiveVisualEffect, ...] = ()
        if not (state.action.active and state.action.authority == "reference"):
            state, dropped = _drop_late_action(state)
        result = _reduce_speech_interrupted(state, event)
        result = LiveVisualReduction(result.state, (*dropped, *result.effects))
    elif isinstance(event, PromptEffectApplied):
        result = _reduce_prompt_applied(state, event)
    elif isinstance(event, PromptEffectFailed):
        result = _reduce_prompt_failed(state, event)
    elif isinstance(event, LiveTimerFired):
        result = _reduce_timer(state, event)
    elif isinstance(event, LiveIdleElapsed):
        result = _reduce_idle(state, event)
    elif isinstance(event, BodyStateObserved):
        result = _reduce_body_state_observed(state, event)
    elif isinstance(event, ReferenceDepartureMediaObserved):
        result = _reduce_departure_media(state, event)
    elif isinstance(event, ReferenceDepartureFailed):
        result = _reduce_departure_failed(state, event)
    elif isinstance(event, LiveSessionClosed):
        state, cancelled = _cancel_action_timer(state)
        departure = _active_departure(state)
        if departure is not None and departure.timer_id is not None:
            cancelled = (*cancelled, CancelLiveTimerEffect(departure.timer_id))
        state, late_cancelled = _drop_late_action(state)
        cancelled = (*cancelled, *late_cancelled)
        result = LiveVisualReduction(
            replace(
                state,
                closed=True,
                epoch=state.epoch + 1,
                pending_reference=None,
                pending_reference_intent_id=None,
                serial_step_due=None,
            ),
            (*cancelled, TerminateLiveSessionEffect(event.reason)),
        )
    else:
        raise TypeError(f"unsupported live visual event: {type(event)!r}")
    result = _time_late_action(result, now=_event_now(event, result.state))
    effects = result.effects
    return LiveVisualReduction(
        _remember(_with_body_motion(entered, result.state, effects), event_id),
        effects,
    )


def replay_live_visual_history(
    initial_state: LiveVisualState,
    history: Sequence[LiveVisualEvent],
) -> LiveVisualReduction:
    """Replay caller-retained history without any hidden process state."""

    state = initial_state
    effects: list[LiveVisualEffect] = []
    for event in history:
        result = reduce_live_visual_state(state, event)
        state = result.state
        effects.extend(result.effects)
    return LiveVisualReduction(state, tuple(effects))


def live_visual_recovery_event(
    state: LiveVisualState,
    *,
    event_id: str,
    now: float,
    reason: str = "transport reconnected before effect acknowledgement",
) -> LiveVisualEvent | None:
    """Return the local recovery event for an unacknowledged transport state after reconnect, or `None`
    if nothing awaits acknowledgement."""

    if state.pending_reference is not None:
        return ReferenceBoundaryFailed(
            event_id=event_id,
            effect_id=state.pending_reference.effect_id,
            reason=reason,
            now=now,
        )
    if state.pending_reference_intent_id is not None:
        return ReferenceIntentFailed(
            event_id=event_id,
            intent_id=state.pending_reference_intent_id,
            reason=reason,
            now=now,
        )
    if state.pending_prompt_effect_id is not None:
        waterline = state.waterline
        return PromptEffectFailed(
            event_id=event_id,
            effect_id=state.pending_prompt_effect_id,
            revision=waterline.revision,
            queue_revision=waterline.queue_revision,
            epoch=waterline.epoch,
            chunk_seq=waterline.chunk_seq,
            reason=reason,
            now=now,
        )
    return None


def recover_live_visual_transport(
    state: LiveVisualState,
    *,
    event_id: str,
    now: float,
    reason: str = "transport reconnected before effect acknowledgement",
) -> LiveVisualReduction:
    """Resolve an unacknowledged transport boundary after reconnect."""

    event = live_visual_recovery_event(state, event_id=event_id, now=now, reason=reason)
    if event is None:
        return LiveVisualReduction(state)
    return reduce_live_visual_state(state, event)


def end_serial_reference_instruction(state: LiveVisualState) -> LiveVisualState:
    """Mark the currently running reference step as the final step of a serial instruction after the
    adapter drops unsent remaining steps."""

    if not isinstance(state, LiveVisualState):
        raise TypeError("state must be a LiveVisualState")
    action = state.action
    if action.serial_step_follows:
        state = replace(state, action=replace(action, serial_step_follows=False))
    pending = state.pending_reference
    if pending is not None and pending.serial_step_follows:
        state = replace(state, pending_reference=replace(pending, serial_step_follows=False))
    if state.serial_step_due is not None:
        state = replace(state, serial_step_due=None)
    return state


def reduce_live_visual_events(
    state: LiveVisualState,
    events: Sequence[LiveVisualEvent],
) -> LiveVisualReduction:
    """Reduce a burst of ingress events in order and discard effects superseded within the same
    inference interval."""

    current = state
    effects: list[LiveVisualEffect] = []
    for event in events:
        reduction = reduce_live_visual_state(current, event)
        current = reduction.state
        effects.extend(reduction.effects)
    return LiveVisualReduction(
        current,
        coalesce_live_visual_effects(current, effects),
    )


def coalesce_live_visual_effects(
    state: LiveVisualState,
    effects: Sequence[LiveVisualEffect],
) -> tuple[LiveVisualEffect, ...]:
    """Retain only effects that remain authoritative for ``state``."""

    if not isinstance(state, LiveVisualState):
        raise TypeError("state must be a LiveVisualState")
    pending_reference_id = (
        state.pending_reference.effect_id if state.pending_reference is not None else None
    )
    pending_prompt_id = state.pending_prompt_effect_id
    active_timer_id = state.action.timer_id
    departure = _active_departure(state)
    departure_prompt_id = (
        pending_prompt_id if departure is not None and departure.stage != "media-covered" else None
    )
    departure_timer_id = departure.timer_id if departure is not None else None
    seen_cancellations: set[str] = set()
    coalesced: list[LiveVisualEffect] = []
    for effect in effects:
        if isinstance(effect, ApplyReferenceBoundaryEffect):
            if effect.effect_id == pending_reference_id:
                coalesced.append(replace(effect, speech_phase=state.speech.phase))
        elif isinstance(effect, ApplyPromptEffect):
            if effect.effect_id == pending_prompt_id and (
                pending_reference_id is None
                or (effect.effect_id == departure_prompt_id and effect.reference_departure)
            ):
                coalesced.append(effect)
        elif isinstance(effect, ScheduleLiveTimerEffect):
            if effect.timer_id in {
                active_timer_id,
                departure_timer_id,
                state.late_action.timer_id if state.late_action is not None else None,
            }:
                coalesced.append(effect)
        elif isinstance(effect, CancelLiveTimerEffect):
            if effect.timer_id not in seen_cancellations:
                seen_cancellations.add(effect.timer_id)
                coalesced.append(effect)
        elif isinstance(effect, WaitForAudioDrainEffect):
            if (
                state.speech.drain_pending
                and effect.speech_generation == state.speech.generation
                and effect.response_id == state.speech.response_id
            ):
                coalesced.append(effect)
        elif isinstance(effect, TerminateLiveSessionEffect):
            if state.closed:
                coalesced.append(effect)
    return tuple(coalesced)


def prepare_video_prompt_effect(
    effect: ApplyPromptEffect,
    *,
    prompt_format: ViduPromptFormat = "markdown",
    caption_profile: R2VCaptionProfile = DEFAULT_R2V_CAPTION_PROFILE,
    caption_window_seconds: float = 5.0,
    input_aspect_ratio: float | None = None,
    expression_state: FacialExpressionState | None = None,
    expression_configured_turn: int = 0,
    expression_turn: int = 0,
) -> PreparedReferencePrompt:
    """Attach `transition_budget_seconds` to an outgoing prompt effect when encoding a reference
    departure prompt."""

    return PreparedReferencePrompt(
        encode_live_prompt_effect(
            effect,
            prompt_format=prompt_format,
            caption_profile=caption_profile,
            caption_window_seconds=caption_window_seconds,
            input_aspect_ratio=input_aspect_ratio,
            expression_state=expression_state,
            expression_configured_turn=expression_configured_turn,
            expression_turn=expression_turn,
        )
    )


def encode_live_prompt_effect(
    effect: ApplyPromptEffect,
    *,
    prompt_format: ViduPromptFormat = "markdown",
    caption_profile: R2VCaptionProfile = DEFAULT_R2V_CAPTION_PROFILE,
    caption_window_seconds: float = 5.0,
    input_aspect_ratio: float | None = None,
    expression_state: FacialExpressionState | None = None,
    expression_configured_turn: int = 0,
    expression_turn: int = 0,
) -> dict[str, Any]:
    """Encode a reducer prompt while retaining active ImageN authority."""

    caption_window_seconds = _default_caption_window_seconds(effect.prompt, caption_window_seconds)
    prompt, expression_requested = pop_expression_requested(effect.prompt)
    accessory_transition = str(prompt.get(ACCESSORY_TRANSITION_KEY) or "")
    interface_op = str(prompt.get(INTERFACE_OP_KEY) or "")
    prompt = effect.queue_snapshot.compose_turn_prompt(prompt)
    if interface_op:
        prompt[INTERFACE_OP_KEY] = interface_op
    if expression_requested:
        prompt["_expression_requested"] = True
    if accessory_transition:
        prompt[ACCESSORY_TRANSITION_KEY] = accessory_transition
    prompt = _with_expression(
        prompt,
        expression_state,
        turn=expression_turn,
        configured_turn=expression_configured_turn,
    )
    action_snapshot = replace(effect.queue_snapshot, active_prompt=prompt)
    return encode_r2v_queue_prompt(
        action_snapshot,
        speech_phase=effect.speech_phase,
        neutral_body=effect.neutral_body,
        prompt_format=prompt_format,
        caption_profile=caption_profile,
        caption_window_seconds=caption_window_seconds,
        input_aspect_ratio=input_aspect_ratio,
    )


def _windowed_expression(
    state: FacialExpressionState | None,
    *,
    turn: int,
    configured_turn: int,
) -> FacialExpressionState | None:
    """Evaluate the standing expression directive against its `TimingWindow` using the live session's
    turn count."""

    if state is None or not state.active:
        return state
    return (
        state
        if state.timing.applies_on(max(0, turn - configured_turn))
        else (FacialExpressionState())
    )


def _with_expression(
    prompt: Mapping[str, Any],
    state: FacialExpressionState | None,
    *,
    turn: int = 0,
    configured_turn: int = 0,
) -> dict[str, Any]:
    """Apply a standing expression directive to a rendered prompt document's Subject and clear
    `Emotion` when the Subject takes over facial expression."""

    state = _windowed_expression(state, turn=turn, configured_turn=configured_turn)
    if state is None or not state.active:
        return dict(prompt)
    subject = prompt.get("Subject")
    if not isinstance(subject, str) or not subject.strip():
        return dict(prompt)
    existing_emotion = str(prompt.get("Emotion") or "").strip()
    if state.mode == "fallback" and existing_emotion:
        return dict(prompt)
    result = dict(prompt)
    result["Subject"] = apply_facial_expression_to_subject(subject, state)
    result["_expression_requested"] = True
    if "Emotion" in result:
        result["Emotion"] = ""
    return result


def encode_live_reference_boundary_effect(
    effect: ApplyReferenceBoundaryEffect,
    *,
    prompt_format: ViduPromptFormat = "markdown",
    caption_profile: R2VCaptionProfile = DEFAULT_R2V_CAPTION_PROFILE,
    caption_window_seconds: float = 5.0,
    input_aspect_ratio: float | None = None,
    expression_state: FacialExpressionState | None = None,
    expression_configured_turn: int = 0,
    expression_turn: int = 0,
) -> dict[str, Any]:
    """Encode the transition prompt paired with one atomic reference batch."""

    return dict(
        prepare_live_reference_boundary_effect(
            effect,
            prompt_format=prompt_format,
            caption_profile=caption_profile,
            caption_window_seconds=caption_window_seconds,
            input_aspect_ratio=input_aspect_ratio,
            expression_state=expression_state,
            expression_configured_turn=expression_configured_turn,
            expression_turn=expression_turn,
        ).wire_prompt
    )


def prepare_live_reference_boundary_effect(
    effect: ApplyReferenceBoundaryEffect,
    *,
    prompt_format: ViduPromptFormat = "markdown",
    caption_profile: R2VCaptionProfile = DEFAULT_R2V_CAPTION_PROFILE,
    caption_window_seconds: float = 5.0,
    input_aspect_ratio: float | None = None,
    expression_state: FacialExpressionState | None = None,
    expression_configured_turn: int = 0,
    expression_turn: int = 0,
) -> PreparedReferencePrompt:
    """Encode the transition prompt paired with one atomic reference batch."""

    caption_window_seconds = validate_caption_window_seconds(caption_window_seconds)
    if not isinstance(effect, ApplyReferenceBoundaryEffect):
        raise TypeError("effect must be an ApplyReferenceBoundaryEffect")
    validate_r2v_main_cache_policy(effect.plan.main_cache_policy)
    transition = not effect.settled
    plan = effect.plan
    if expression_state is not None and expression_state.active:
        expressed = _with_expression(
            plan.transition_prompt if transition else plan.settled_prompt,
            expression_state,
            turn=expression_turn,
            configured_turn=expression_configured_turn,
        )
        plan = (
            replace(plan, transition_prompt=expressed)
            if transition
            else replace(plan, settled_prompt=expressed)
        )
    return prepare_r2v_queue_prompt(
        plan,
        speech_phase=effect.speech_phase,
        transition=transition,
        prompt_format=prompt_format,
        caption_profile=caption_profile,
        caption_window_seconds=caption_window_seconds,
        input_aspect_ratio=input_aspect_ratio,
    )


def _unless_none(field: str, value: Any) -> dict[str, Any]:
    """One serialization entry, omitted entirely when its value is ``None``."""

    return {} if value is None else {field: value}


def _unless_empty(field: str, value: Any) -> dict[str, Any]:
    """One serialization entry, omitted entirely when its value is empty."""

    return {field: value} if value else {}


def _departure_payload(departure: PendingReferenceDeparture) -> dict[str, Any]:
    boundary = departure.boundary
    return {
        "reference_ids": list(departure.reference_ids),
        "stage": departure.stage,
        "prompt_effect_id": departure.prompt_effect_id,
        "timer_id": departure.timer_id,
        "deadline": departure.deadline,
        "timeout_seconds": departure.timeout_seconds,
        "boundary": (
            None
            if boundary is None
            else {
                "epoch": boundary.epoch,
                "chunk_seq": boundary.chunk_seq,
                "pts_ms": boundary.pts_ms,
            }
        ),
        "budget_seconds": departure.budget_seconds,
        **_unless_none("deadline_after_resend", departure.deadline_after_resend),
    }


def _departure_from_payload(raw: object) -> PendingReferenceDeparture:
    if not isinstance(raw, Mapping):
        raise ValueError("serialized reference departure must be a mapping")
    boundary_raw = raw.get("boundary")
    if boundary_raw is not None and not isinstance(boundary_raw, Mapping):
        raise ValueError("serialized departure boundary must be a mapping")
    return PendingReferenceDeparture(
        reference_ids=tuple(raw.get("reference_ids") or ()),
        stage=raw.get("stage") or "awaiting-ack",
        prompt_effect_id=raw.get("prompt_effect_id"),
        timer_id=raw.get("timer_id"),
        deadline=raw.get("deadline"),
        timeout_seconds=raw.get("timeout_seconds") or REFERENCE_DEPARTURE_TIMEOUT_SECONDS,
        boundary=(
            None
            if boundary_raw is None
            else NativeMediaBoundary(
                epoch=int(boundary_raw.get("epoch") or 0),
                chunk_seq=int(boundary_raw.get("chunk_seq") or 0),
                pts_ms=int(boundary_raw.get("pts_ms") or 0),
            )
        ),
        budget_seconds=raw.get("budget_seconds"),
        deadline_after_resend=raw.get("deadline_after_resend"),
    )


def live_visual_state_to_dict(state: LiveVisualState) -> dict[str, Any]:
    """Serialize the complete reducer state for opaque caller persistence."""

    def reference_payload(layer: R2VReferenceLayer) -> dict[str, Any]:
        reference = layer.reference
        return {
            "semantic_slot": layer.semantic_slot,
            "reference": {
                "id": reference.id,
                "kind": reference.kind,
                "description": reference.description,
                **_unless_empty("source_description", reference.source_description),
                "transition": reference.transition,
                **(
                    {"garment_change_mode": reference.garment_change_mode}
                    if reference.garment_change_mode != "instant"
                    else {}
                ),
                "content_type": reference.content_type,
                "image_base64": (
                    base64.b64encode(reference.image).decode("ascii")
                    if reference.image is not None
                    else None
                ),
                "analysis_confidence": reference.analysis_confidence,
                "application_kind": reference.application_kind,
                "aliases": list(reference.aliases),
            },
        }

    def queue_payload(snapshot: R2VReferenceQueueSnapshot) -> dict[str, Any]:
        return {
            "revision": snapshot.revision,
            "initial_prompt": dict(snapshot.initial_prompt),
            "stable_scene": dict(snapshot.stable_scene),
            **_unless_empty(
                "current_body_prompt", r2v_requested_body_rest(snapshot.active_prompt)
            ),
            "layers": [reference_payload(layer) for layer in snapshot.layers],
            **_unless_empty(
                "held_over_layers",
                [reference_payload(layer) for layer in snapshot.held_over_layers],
            ),
            "accessory_feedback": snapshot.accessory_feedback.as_dict(),
            **_unless_none(
                "accessory_phrases",
                None
                if not snapshot.accessory_feedback.phrases
                else snapshot.accessory_feedback.phrase_dict(),
            ),
            **_unless_none(
                "posture_state",
                snapshot.posture_state.as_dict() if snapshot.posture_state.active else None,
            ),
            "appearance_policy": {
                "persist_accessories": snapshot.appearance_policy.persist_accessories,
                "persist_garments": snapshot.appearance_policy.persist_garments,
                **(
                    {"persist_postures": False}
                    if not snapshot.appearance_policy.persist_postures
                    else {}
                ),
                **_unless_none(
                    "transient_hold_seconds",
                    snapshot.appearance_policy.transient_hold_seconds,
                ),
            },
            "max_size": snapshot.max_size,
            "max_held_objects": snapshot.max_held_objects,
            **({"adaptive_hand_placement": True} if snapshot.adaptive_hand_placement else {}),
            "reference_main_cache_policy": validate_r2v_main_cache_policy(
                snapshot.reference_main_cache_policy
            ),
            **_unless_empty("retired_props", list(snapshot.retired_props)),
        }

    def plan_payload(
        plan: R2VQueueMutationPlan, *, include_previous_layers: bool = False
    ) -> dict[str, Any]:
        return {
            "base_revision": plan.base_revision,
            **_unless_none(
                "previous_layers",
                (
                    [reference_payload(layer) for layer in plan.previous_layers]
                    if include_previous_layers
                    else None
                ),
            ),
            **_unless_empty("reasserted_reference_ids", list(plan.reasserted_reference_ids)),
            **_unless_empty(
                "rehomed_off_absent_surface_ids", list(plan.rehomed_off_absent_surface_ids)
            ),
            "removed_layers": [reference_payload(layer) for layer in plan.removed_layers],
            "instruction_continues": plan.instruction_continues,
            "mutations": [
                {
                    "action": mutation.action,
                    "reference_id": (
                        mutation.reference.id
                        if mutation.reference is not None
                        else mutation.reference_id
                    ),
                }
                for mutation in plan.mutations
            ],
            "expected_reference_ids": list(plan.expected_reference_ids),
            "removed_reference_ids": list(plan.removed_reference_ids),
            **_unless_empty("released_held_over_ids", list(plan.released_held_over_ids)),
            "transition_prompt": dict(plan.transition_prompt),
            "settled_prompt": dict(plan.settled_prompt),
            **_unless_none(
                "settled_before_posture",
                None
                if plan.settled_before_posture is None
                else dict(plan.settled_before_posture),
            ),
            **_unless_none(
                "planned_posture_state",
                None
                if plan.planned_posture_state is None
                else plan.planned_posture_state.as_dict(),
            ),
            **_unless_none(
                "transition_source_prompt",
                None
                if plan.transition_source_prompt is None
                else dict(plan.transition_source_prompt),
            ),
            "multimodal_description": plan.multimodal_description,
            "accessory_feedback": plan.accessory_feedback.as_dict(),
            "main_cache_policy": validate_r2v_main_cache_policy(plan.main_cache_policy),
            **_unless_empty("held_over_reference_ids", list(plan.held_over_reference_ids)),
            **_unless_empty(
                "reference_replacements",
                [
                    {
                        "previous_reference_id": item.previous_reference_id,
                        "reference_id": item.reference_id,
                        "previous_slot": item.previous_slot,
                    }
                    for item in plan.reference_replacements
                ],
            ),
            **_unless_empty("departing_reference_ids", list(plan.departing_reference_ids)),
        }

    def item_feedback_payload(feedback: ItemFeedback | None) -> dict[str, Any] | None:
        if feedback is None:
            return None
        return {
            "holding_subject": feedback.holding_subject,
            "item": feedback.item,
            "reference_id": feedback.reference_id,
        }

    def deferred_payload(deferred: DeferredLiveAction) -> dict[str, Any]:
        return {
            "turn_id": deferred.turn_id,
            "prompt": dict(deferred.prompt),
            "remaining_seconds": deferred.remaining_seconds,
            "authority": deferred.authority,
            "accessory_feedback": (
                deferred.accessory_feedback.as_dict()
                if deferred.accessory_feedback is not None
                else None
            ),
            "item_feedback": item_feedback_payload(deferred.item_feedback),
            **_unless_none(
                "posture_state",
                None
                if deferred.posture_state is None
                else deferred.posture_state.as_dict(),
            ),
            **_unless_none("source_queue_revision", deferred.source_queue_revision),
            **({"paused": True} if deferred.paused else {}),
        }

    action = state.action
    pending = state.pending_reference
    return {
        "schema": LIVE_VISUAL_STATE_SCHEMA,
        "schema_version": state.schema_version,
        "trace_id": state.trace_id,
        "queue": queue_payload(state.queue_snapshot),
        "item_feedback": item_feedback_payload(state.item_feedback),
        "preserve_scene_state": state.preserve_scene_state,
        "action": {
            "scene_candidate": (
                dict(action.scene_candidate) if action.scene_candidate is not None else None
            ),
            "generation": action.generation,
            "stage": action.stage,
            "turn_id": action.turn_id,
            "prompt": dict(action.prompt) if action.prompt is not None else None,
            "settled_prompt": (
                dict(action.settled_prompt) if action.settled_prompt is not None else None
            ),
            "recovery_prompt": (
                dict(action.recovery_prompt) if action.recovery_prompt is not None else None
            ),
            "hold_seconds": action.hold_seconds,
            "deadline": action.deadline,
            "timer_id": action.timer_id,
            "apply_effect_id": action.apply_effect_id,
            "authority": action.authority,
            **_unless_none(
                "reference_settle_timeout_seconds", action.reference_settle_timeout_seconds
            ),
            **_unless_none(
                "reference_transition",
                (
                    plan_payload(action.reference_transition, include_previous_layers=True)
                    if action.reference_transition is not None
                    else None
                ),
            ),
            **({"budgeted_transition": True} if action.budgeted_transition else {}),
            **({"from_late_turn": True} if action.from_late_turn else {}),
            **({"serial_step_follows": True} if action.serial_step_follows else {}),
            **_unless_none("deadline_after_resend", action.deadline_after_resend),
            "deferred_action": (
                deferred_payload(action.deferred_action)
                if action.deferred_action is not None
                else None
            ),
        },
        "pending_reference": (
            {
                "effect_id": pending.effect_id,
                "target_queue": queue_payload(pending.target_snapshot),
                "plan": plan_payload(pending.plan),
                "requested_speech_generation": pending.requested_speech_generation,
                "deferred_action": (
                    deferred_payload(pending.deferred_action)
                    if pending.deferred_action is not None
                    else None
                ),
                **(
                    {"departure": _departure_payload(pending.departure)}
                    if pending.departure is not None
                    else {}
                ),
                **({"serial_step_follows": True} if pending.serial_step_follows else {}),
            }
            if pending is not None
            else None
        ),
        "pending_reference_intent_id": state.pending_reference_intent_id,
        "current_prompt": dict(state.current_prompt),
        "speech": {
            "phase": state.speech.phase.value,
            "generation": state.speech.generation,
            "response_id": state.speech.response_id,
            "response_active": state.speech.response_active,
            "drain_pending": state.speech.drain_pending,
        },
        "latest_requested_turn": state.latest_requested_turn,
        "active_turn_id": state.active_turn_id,
        "epoch": state.epoch,
        "effect_sequence": state.effect_sequence,
        "pending_prompt_effect_id": state.pending_prompt_effect_id,
        "phase_dirty": state.phase_dirty,
        "closed": state.closed,
        "seen_event_ids": list(state.seen_event_ids),
        "waterline": {
            "revision": state.waterline.revision,
            "queue_revision": state.waterline.queue_revision,
            "epoch": state.waterline.epoch,
            "chunk_seq": state.waterline.chunk_seq,
            "authority": state.waterline.authority,
        },
        **_unless_empty(
            "reference_sources",
            [_source_context_payload(source) for source in state.reference_sources],
        ),
        **(
            {"late_action": deferred_payload(state.late_action.action)}
            if state.late_action is not None
            else {}
        ),
        **({"serial_step_due": state.serial_step_due} if state.serial_step_due is not None else {}),
        **({"body_generation": state.body_generation} if state.body_generation else {}),
        **(
            {"body_observation": state.body_observation.as_dict()}
            if state.body_observation is not None
            else {}
        ),
        # A default snapshot keeps its historical byte-exact payload; a
        # configured directive is persisted even when its mode is not active.
        **(
            {
                "expression_state": state.expression_state.as_dict(),
                "expression_configured_turn": state.expression_configured_turn,
            }
            if state.expression_state != FacialExpressionState()
            or state.expression_configured_turn
            else {}
        ),
    }


def _source_context_payload(source: Mapping[str, object]) -> dict[str, Any]:
    """A detached, JSON-safe copy of one retained source reference context."""

    def layers(key: str) -> list[dict[str, Any]]:
        raw = source.get(key)
        return [
            {**dict(layer), "aliases": list(layer.get("aliases") or ())}
            for layer in (raw if isinstance(raw, (list, tuple)) else ())
            if isinstance(layer, Mapping)
        ]

    return {
        "schema": source.get("schema"),
        "revision": source.get("revision"),
        "layers": layers("layers"),
        "held_over_layers": layers("held_over_layers"),
    }


def _restored_expression(raw: object) -> FacialExpressionState:
    """Restore a persisted standing expression directive; snapshots without one are inactive."""

    if not isinstance(raw, Mapping):
        return FacialExpressionState()
    timing = raw.get("timing")
    window = (
        TimingWindow(
            **{
                field: timing[field]
                for field in ("total_turns", "interval_turns", "active_turns")
                if field in timing
            }
        )
        if isinstance(timing, Mapping)
        else TimingWindow()
    )
    return FacialExpressionState(raw.get("text"), raw.get("mode", "fallback"), window)


def live_visual_state_from_dict(payload: Mapping[str, Any]) -> LiveVisualState:
    """Restore a stable reducer snapshot produced by :func:`live_visual_state_to_dict`."""

    if not isinstance(payload, Mapping):
        raise TypeError("live visual state payload must be a mapping")
    if payload.get("schema") != LIVE_VISUAL_STATE_SCHEMA:
        raise ValueError(
            "live visual state payload does not use the "
            f"{LIVE_VISUAL_STATE_SCHEMA!r} schema"
        )
    schema_version = payload.get("schema_version")
    if (
        type(schema_version) is not int
        or schema_version != LIVE_VISUAL_STATE_SCHEMA_VERSION
    ):
        raise ValueError(f"unsupported live visual state schema: {schema_version!r}")
    queue = payload.get("queue")
    if not isinstance(queue, Mapping):
        raise ValueError("live visual state payload is missing queue")

    def restored_cache_policy(raw: Mapping[str, Any], key: str) -> R2VMainCachePolicy:
        if key not in raw:
            raise ValueError(
                f"serialized {key} is required; start a new session using preserve_main"
            )
        return validate_r2v_main_cache_policy(raw[key])

    def layers_from_payload(raw_layers: object) -> tuple[R2VReferenceLayer, ...]:
        layers = []
        if raw_layers is not None and not isinstance(raw_layers, (list, tuple)):
            raise ValueError("serialized reference layers must be a sequence")
        for raw_layer in raw_layers or ():
            if not isinstance(raw_layer, Mapping):
                raise ValueError("serialized reference layer must be a mapping")
            raw_reference = raw_layer.get("reference")
            if not isinstance(raw_reference, Mapping):
                raise ValueError("serialized reference is missing")
            encoded_image = raw_reference.get("image_base64")
            reference = R2VReference(
                id=str(raw_reference.get("id") or ""),
                kind=str(raw_reference.get("kind") or ""),  # type: ignore[arg-type]
                description=str(raw_reference.get("description") or ""),
                source_description=raw_reference.get("source_description"),
                transition=str(raw_reference.get("transition") or "direct"),  # type: ignore[arg-type]
                garment_change_mode=raw_reference.get("garment_change_mode", "instant"),
                content_type=raw_reference.get("content_type"),
                image=(
                    base64.b64decode(str(encoded_image), validate=True)
                    if encoded_image is not None
                    else None
                ),
                analysis_confidence=raw_reference.get("analysis_confidence"),
                application_kind=raw_reference.get("application_kind"),
                aliases=tuple(raw_reference.get("aliases") or ()),
            )
            layers.append(
                R2VReferenceLayer(
                    reference,
                    str(raw_layer.get("semantic_slot") or ""),
                )
            )
        return tuple(layers)

    def posture_from_payload(raw: object) -> BodyPostureState:
        if raw is None:
            return BodyPostureState()
        if not isinstance(raw, Mapping):
            raise ValueError("serialized posture state must be a mapping")
        posture = raw.get("posture")
        support = raw.get("support")
        if support is not None and not isinstance(support, str):
            raise ValueError("serialized posture support must be a string")
        return BodyPostureState(str(posture) if posture is not None else None, support)

    def feedback_states_from_payload(
        raw: object,
        *,
        subject: str,
        optional: bool,
    ) -> tuple[tuple[str, bool], ...] | None:
        if raw is None:
            return None if optional else ()
        if not isinstance(raw, Mapping):
            raise ValueError(f"serialized {subject} must be a mapping")
        states = []
        for kind, present in raw.items():
            if not isinstance(present, bool):
                raise ValueError(f"serialized {subject} values must be bool")
            states.append((str(kind), present))
        return tuple(states)

    def queue_from_payload(raw_queue: Mapping[str, Any]) -> R2VReferenceQueueSnapshot:
        layers = layers_from_payload(raw_queue.get("layers") or ())
        held_over = layers_from_payload(raw_queue.get("held_over_layers") or ())
        feedback_states = feedback_states_from_payload(
            raw_queue.get("accessory_feedback") or {},
            subject="accessory feedback",
            optional=False,
        )
        raw_phrases = raw_queue.get("accessory_phrases") or {}
        if not isinstance(raw_phrases, Mapping):
            raise ValueError("serialized accessory phrases must be a mapping")
        feedback_phrases = [
            (str(kind), str(phrase))
            for kind, phrase in raw_phrases.items()
            if str(phrase or "").strip()
        ]
        raw_policy = raw_queue.get("appearance_policy") or {}
        if not isinstance(raw_policy, Mapping):
            raise ValueError("serialized appearance policy must be a mapping")
        persist_accessories = raw_policy.get("persist_accessories", True)
        persist_garments = raw_policy.get("persist_garments", True)
        persist_postures = raw_policy.get("persist_postures", True)
        if (
            not isinstance(persist_accessories, bool)
            or not isinstance(persist_garments, bool)
            or not isinstance(persist_postures, bool)
        ):
            raise ValueError("serialized appearance policy values must be bool")
        return build_r2v_queue_snapshot(
            raw_queue.get("initial_prompt") or {},
            revision=int(raw_queue.get("revision") or 0),
            layers=layers,
            held_over_layers=held_over,
            accessory_feedback=AccessoryFeedback(feedback_states, tuple(feedback_phrases)),
            posture_state=posture_from_payload(raw_queue.get("posture_state")),
            appearance_policy=AppearancePersistencePolicy(
                persist_accessories=persist_accessories,
                persist_garments=persist_garments,
                persist_postures=persist_postures,
                transient_hold_seconds=raw_policy.get("transient_hold_seconds"),
            ),
            max_size=int(raw_queue.get("max_size") or 3),
            max_held_objects=int(raw_queue.get("max_held_objects") or 2),
            stable_scene=raw_queue.get("stable_scene"),
            current_body_prompt=raw_queue.get("current_body_prompt"),
            adaptive_hand_placement=bool(raw_queue.get("adaptive_hand_placement", False)),
            reference_main_cache_policy=restored_cache_policy(
                raw_queue, "reference_main_cache_policy"
            ),
            retired_props=tuple(raw_queue.get("retired_props") or ()),
        )

    def plan_from_payload(
        plan_raw: object,
        *,
        target_layers: tuple[R2VReferenceLayer, ...],
        previous_layers: tuple[R2VReferenceLayer, ...] = (),
    ) -> R2VQueueMutationPlan:
        if not isinstance(plan_raw, Mapping):
            raise ValueError("serialized reference plan must be a mapping")
        transition_source = plan_raw.get("transition_source_prompt")
        if transition_source is not None and (
            not isinstance(transition_source, Mapping)
            or any(
                not isinstance(key, str) or not isinstance(value, str)
                for key, value in transition_source.items()
            )
        ):
            raise ValueError("serialized transition source prompt must be a string mapping")
        target_by_id = {layer.id: layer.reference for layer in target_layers}
        mutations = []
        for raw_mutation in plan_raw.get("mutations") or ():
            if not isinstance(raw_mutation, Mapping):
                raise ValueError("serialized reference mutation must be a mapping")
            action_name = str(raw_mutation.get("action") or "")
            reference_id = str(raw_mutation.get("reference_id") or "")
            if action_name == "append":
                reference = target_by_id.get(reference_id)
                if reference is None:
                    raise ValueError("serialized append mutation is missing its target reference")
                mutations.append(
                    R2VQueueMutation(
                        action="append",
                        reference=reference,
                    )
                )
            elif action_name == "pop":
                mutations.append(
                    R2VQueueMutation(
                        action="pop",
                        reference_id=reference_id,
                    )
                )
            else:
                raise ValueError("serialized reference mutation action is invalid")
        plan_feedback_states = feedback_states_from_payload(
            plan_raw.get("accessory_feedback") or {},
            subject="plan accessory feedback",
            optional=False,
        )
        main_cache_policy = restored_cache_policy(plan_raw, "main_cache_policy")
        return R2VQueueMutationPlan(
            base_revision=int(plan_raw.get("base_revision") or 0),
            removed_layers=layers_from_payload(plan_raw.get("removed_layers")),
            instruction_continues=bool(plan_raw.get("instruction_continues", False)),
            mutations=tuple(mutations),
            next_layers=target_layers,
            expected_reference_ids=tuple(
                str(item) for item in plan_raw.get("expected_reference_ids") or ()
            ),
            removed_reference_ids=tuple(
                str(item) for item in plan_raw.get("removed_reference_ids") or ()
            ),
            released_held_over_ids=tuple(
                str(item) for item in plan_raw.get("released_held_over_ids") or ()
            ),
            transition_prompt=plan_raw.get("transition_prompt") or {},
            previous_layers=(
                layers_from_payload(plan_raw["previous_layers"])
                if "previous_layers" in plan_raw
                else previous_layers
            ),
            reasserted_reference_ids=tuple(plan_raw.get("reasserted_reference_ids") or ()),
            rehomed_off_absent_surface_ids=tuple(
                plan_raw.get("rehomed_off_absent_surface_ids") or ()
            ),
            held_over_reference_ids=tuple(plan_raw.get("held_over_reference_ids") or ()),
            reference_replacements=tuple(
                R2VReferenceReplacement(
                    previous_reference_id=str(item["previous_reference_id"]),
                    reference_id=str(item["reference_id"]),
                    previous_slot=item.get("previous_slot"),
                )
                for item in plan_raw.get("reference_replacements") or ()
            ),
            departing_reference_ids=tuple(plan_raw.get("departing_reference_ids") or ()),
            settled_prompt=plan_raw.get("settled_prompt") or {},
            settled_before_posture=(
                _prompt(plan_raw["settled_before_posture"])
                if plan_raw.get("settled_before_posture") is not None
                else None
            ),
            planned_posture_state=(
                posture_from_payload(plan_raw["planned_posture_state"])
                if plan_raw.get("planned_posture_state") is not None
                else None
            ),
            transition_source_prompt=(
                dict(transition_source) if transition_source is not None else None
            ),
            multimodal_description=str(plan_raw.get("multimodal_description") or ""),
            accessory_feedback=AccessoryFeedback(plan_feedback_states),
            main_cache_policy=main_cache_policy,
        )

    snapshot = queue_from_payload(queue)

    def optional_feedback_from_payload(
        raw: object,
        *,
        label: str,
    ) -> AccessoryFeedback | None:
        states = feedback_states_from_payload(
            raw,
            subject=f"{label} accessory feedback",
            optional=True,
        )
        return None if states is None else AccessoryFeedback(states)

    def item_feedback_from_payload(
        raw: object,
        *,
        label: str,
        optional: bool,
    ) -> ItemFeedback | None:
        if raw is None:
            return None if optional else ItemFeedback()
        if not isinstance(raw, Mapping):
            raise ValueError(f"serialized {label} item feedback must be a mapping")
        return ItemFeedback(
            holding_subject=str(raw.get("holding_subject") or ""),
            item=str(raw.get("item") or ""),
            reference_id=(
                str(raw["reference_id"]) if raw.get("reference_id") is not None else None
            ),
        )

    speech_raw = payload.get("speech") or {}
    waterline_raw = payload.get("waterline") or {}
    action_raw = payload.get("action") or {}
    def deferred_from_payload(
        raw: object, *, label: str, subject: str
    ) -> DeferredLiveAction | None:
        if raw is None:
            return None
        if not isinstance(raw, Mapping):
            raise ValueError(f"serialized {subject} must be a mapping")
        return DeferredLiveAction(
            turn_id=int(raw.get("turn_id") or 0),
            prompt=raw.get("prompt") or {},
            remaining_seconds=raw.get("remaining_seconds"),
            authority=raw.get("authority") or "recap",
            accessory_feedback=optional_feedback_from_payload(
                raw.get("accessory_feedback"),
                label=label,
            ),
            item_feedback=item_feedback_from_payload(
                raw.get("item_feedback"),
                label=label,
                optional=True,
            ),
            posture_state=(
                posture_from_payload(raw["posture_state"])
                if raw.get("posture_state") is not None
                else None
            ),
            source_queue_revision=raw.get("source_queue_revision"),
            paused=raw.get("paused", False),
        )

    action_deferred = deferred_from_payload(
        action_raw.get("deferred_action"),
        label="action deferred",
        subject="action deferred action",
    )
    action = LiveActionState(
        generation=int(action_raw.get("generation") or 0),
        scene_candidate=action_raw.get("scene_candidate"),
        stage=action_raw.get("stage") or "none",
        turn_id=action_raw.get("turn_id"),
        prompt=action_raw.get("prompt"),
        settled_prompt=action_raw.get("settled_prompt"),
        recovery_prompt=action_raw.get("recovery_prompt"),
        hold_seconds=float(action_raw.get("hold_seconds") or 0),
        deadline=action_raw.get("deadline"),
        timer_id=action_raw.get("timer_id"),
        apply_effect_id=action_raw.get("apply_effect_id"),
        authority=action_raw.get("authority") or "recap",
        reference_settle_timeout_seconds=action_raw.get("reference_settle_timeout_seconds"),
        deferred_action=action_deferred,
        reference_transition=(
            plan_from_payload(action_raw["reference_transition"], target_layers=snapshot.layers)
            if action_raw.get("reference_transition") is not None
            else None
        ),
        budgeted_transition=action_raw.get("budgeted_transition", False),
        from_late_turn=action_raw.get("from_late_turn", False),
        serial_step_follows=action_raw.get("serial_step_follows", False),
        deadline_after_resend=action_raw.get("deadline_after_resend"),
    )
    late_raw = payload.get("late_action")
    late_deferred = deferred_from_payload(
        late_raw, label="late action", subject="late action"
    )
    late_action = None if late_deferred is None else LateLiveAction(late_deferred)
    pending_raw = payload.get("pending_reference")
    pending = None
    if pending_raw is not None:
        if not isinstance(pending_raw, Mapping):
            raise ValueError("serialized pending reference must be a mapping")
        target_raw = pending_raw.get("target_queue")
        if not isinstance(target_raw, Mapping):
            raise ValueError("serialized pending reference is missing target_queue")
        target = queue_from_payload(target_raw)
        if target.revision != snapshot.revision + 1:
            raise ValueError("pending target queue revision must advance exactly once")
        plan = plan_from_payload(
            pending_raw.get("plan"),
            target_layers=target.layers,
            previous_layers=(*snapshot.held_over_layers, *snapshot.layers),
        )
        deferred = deferred_from_payload(
            pending_raw.get("deferred_action"),
            label="pending deferred",
            subject="deferred action",
        )
        pending = PendingReferenceBoundary(
            effect_id=str(pending_raw.get("effect_id") or ""),
            plan=plan,
            target_snapshot=target,
            requested_speech_generation=int(pending_raw.get("requested_speech_generation") or 0),
            deferred_action=deferred,
            departure=(
                _departure_from_payload(pending_raw["departure"])
                if pending_raw.get("departure") is not None
                else None
            ),
            serial_step_follows=pending_raw.get("serial_step_follows", False),
        )
    sources_raw = payload.get("reference_sources") or ()
    if not isinstance(sources_raw, (list, tuple)):
        raise ValueError("serialized reference_sources must be a sequence")
    reference_sources = []
    for raw_source in sources_raw:
        if not isinstance(raw_source, Mapping):
            raise ValueError("serialized reference source must be a mapping")
        source = _source_context_payload(raw_source)
        _source_reference_snapshot(
            source, _non_negative("reference source revision", source["revision"]), snapshot
        )
        reference_sources.append(source)
    return LiveVisualState(
        schema_version=LIVE_VISUAL_STATE_SCHEMA_VERSION,
        trace_id=str(payload.get("trace_id") or ""),
        queue_snapshot=snapshot,
        reference_sources=tuple(reference_sources),
        late_action=late_action,
        serial_step_due=payload.get("serial_step_due"),
        body_generation=payload.get("body_generation", 0),
        body_observation=(
            BodyStateObservation.from_dict(payload["body_observation"])
            if payload.get("body_observation") is not None
            else None
        ),
        current_prompt=payload.get("current_prompt") or snapshot.active_prompt,
        expression_state=_restored_expression(payload.get("expression_state")),
        expression_configured_turn=int(payload.get("expression_configured_turn") or 0),
        item_feedback=item_feedback_from_payload(
            payload.get("item_feedback"),
            label="live visual",
            optional=False,
        )
        or ItemFeedback(),
        speech=LiveSpeechState(
            phase=SpeechPromptPhase(speech_raw.get("phase") or "idle"),
            generation=int(speech_raw.get("generation") or 0),
            response_id=speech_raw.get("response_id"),
            response_active=bool(speech_raw.get("response_active")),
            drain_pending=bool(speech_raw.get("drain_pending")),
        ),
        action=action,
        preserve_scene_state=payload.get("preserve_scene_state", False),
        pending_reference=pending,
        pending_reference_intent_id=payload.get("pending_reference_intent_id"),
        latest_requested_turn=int(payload.get("latest_requested_turn") or 0),
        active_turn_id=payload.get("active_turn_id"),
        epoch=int(payload.get("epoch") or 0),
        effect_sequence=int(payload.get("effect_sequence") or 0),
        pending_prompt_effect_id=payload.get("pending_prompt_effect_id"),
        phase_dirty=bool(payload.get("phase_dirty")),
        closed=bool(payload.get("closed")),
        seen_event_ids=tuple(str(item) for item in payload.get("seen_event_ids") or ()),
        waterline=LivePromptWaterline(
            revision=int(waterline_raw.get("revision") or 0),
            queue_revision=int(waterline_raw.get("queue_revision") or 0),
            epoch=int(waterline_raw.get("epoch") or 0),
            chunk_seq=int(waterline_raw.get("chunk_seq") or 0),
            authority=waterline_raw.get("authority") or "speech-phase",
        ),
    )


def withhold_video_prompt_effect(
    before: LiveVisualState,
    event: LiveVisualEvent,
    reduction: LiveVisualReduction,
    effect_id: str,
) -> LiveVisualReduction:
    """Roll back an unsent prompt effect from a reduced state after transport failure without
    fabricating native outcomes."""

    effect_id = _identifier("effect_id", effect_id)
    state = reduction.state
    departure = _active_departure(state)
    if (
        departure is not None
        and departure.stage == "awaiting-ack"
        and departure.prompt_effect_id == effect_id
        and not (
            before.pending_reference is not None
            and before.pending_reference.departure is not None
            and before.pending_reference.departure.prompt_effect_id is not None
            and before.pending_reference.departure.prompt_effect_id != effect_id
        )
    ):
        kept = tuple(
            effect
            for effect in reduction.effects
            if not (isinstance(effect, ApplyPromptEffect) and effect.effect_id == effect_id)
            and not (
                isinstance(effect, ScheduleLiveTimerEffect)
                and effect.timer_id == departure.timer_id
            )
        )
        failed = _fail_reference_departure(
            state,
            now=_event_now(event, state) or 0.0,
            reason="the departure prompt was never sent",
        )
        return LiveVisualReduction(failed.state, (*kept, *failed.effects))
    action = state.action
    gate = action.apply_effect_id == effect_id
    prior = (
        before.action.apply_effect_id
        if gate
        and before.action.generation == action.generation
        and before.action.stage == action.stage
        and before.action.apply_effect_id != effect_id
        else None
    )
    ends_action = gate and prior is None and action.stage in _ACK_GATED_STAGES
    withheld = next(
        (
            effect
            for effect in reduction.effects
            if isinstance(effect, ApplyPromptEffect) and effect.effect_id == effect_id
        ),
        None,
    )
    superseded = None if withheld is None else withheld.supersedes
    effects: list[LiveVisualEffect] = []
    for effect in reduction.effects:
        if isinstance(effect, ApplyPromptEffect):
            if effect.effect_id == effect_id:
                continue
            if effect.supersedes == effect_id:
                effect = replace(effect, supersedes=superseded)
        elif (
            ends_action
            and isinstance(effect, ScheduleLiveTimerEffect)
            and effect.timer_id == action.timer_id
        ):
            continue
        effects.append(effect)
    if state.pending_prompt_effect_id == effect_id:
        state = replace(state, pending_prompt_effect_id=superseded)
    if gate:
        if ends_action:
            state = replace(state, action=LiveActionState(generation=action.generation + 1))
            if action.timer_id is not None:
                effects.append(CancelLiveTimerEffect(action.timer_id))
        else:
            state = replace(state, action=replace(action, apply_effect_id=prior))
    if withheld is not None and withheld.resend_of is not None and before.phase_dirty:
        state = replace(state, phase_dirty=True)
    departure = _active_departure(state)
    earlier = None if before.pending_reference is None else before.pending_reference.departure
    if (
        departure is not None
        and departure.prompt_effect_id == effect_id
        and earlier is not None
        and earlier.prompt_effect_id is not None
    ):
        pending = state.pending_reference
        assert pending is not None
        state = replace(
            state,
            pending_reference=replace(
                pending,
                departure=replace(departure, prompt_effect_id=earlier.prompt_effect_id),
            ),
        )
    return LiveVisualReduction(state, tuple(effects))


class LiveVisualReducer:
    """Namespaced public facade with no retained mutable state."""

    initialize = staticmethod(initialize_live_visual_state)
    start = staticmethod(start_live_visual_session)
    reduce = staticmethod(reduce_live_visual_state)
    reduce_many = staticmethod(reduce_live_visual_events)
    replay = staticmethod(replay_live_visual_history)
    encode_prompt_effect = staticmethod(encode_live_prompt_effect)
    encode_reference_effect = staticmethod(encode_live_reference_boundary_effect)
    coalesce_effects = staticmethod(coalesce_live_visual_effects)
    dump_state = staticmethod(live_visual_state_to_dict)
    load_state = staticmethod(live_visual_state_from_dict)


def _body_observation_matches(state: LiveVisualState, observation: BodyStateObservation) -> bool:
    return (
        observation.queue_revision == state.queue_snapshot.revision
        and observation.body_generation == state.body_generation
    )


def _body_may_be_moving(state: LiveVisualState) -> bool:
    """An action or reference work is running."""

    return (
        state.closed
        or state.action.active
        or state.pending_reference is not None
        or state.pending_reference_intent_id is not None
    )


_BODY_PROMPT_FIELDS = ("Subject", "Performance")


def _body_field(prompt: Mapping[str, str], field: str) -> str:
    """A field as far as the body goes: the Subject without its face sentences."""

    text = str(prompt.get(field) or "")
    if field == "Subject":
        text = without_facial_state_sentences(text)
    text = " ".join(text.split())
    return "" if text.casefold() in {"none", "(none)"} else text


def _prompt_moves_body(effect: ApplyPromptEffect, before: LiveVisualState) -> bool:
    """Return whether sending the prompt may move the subject's body rather than merely updating speech
    phase, camera, expression, or neutral restatements."""

    if effect.released_action or before.phase_dirty:
        return True
    if effect.authority == "speech-phase" or effect.neutral_body:
        return False
    return any(
        _body_field(effect.prompt, field) != _body_field(before.current_prompt, field)
        for field in _BODY_PROMPT_FIELDS
    )


def _with_body_motion(
    before: LiveVisualState,
    after: LiveVisualState,
    effects: Sequence[LiveVisualEffect],
) -> LiveVisualState:
    """Advance the body generation counter when a reduction starts or ends body-moving work, commits
    posture or queue changes, or sends a body-moving prompt."""

    moved = (
        after.queue_snapshot.revision != before.queue_snapshot.revision
        or after.queue_snapshot.posture_state != before.queue_snapshot.posture_state
        or (after.action.active and not before.action.active)
        or (after.pending_reference is not None and before.pending_reference is None)
        or any(
            isinstance(effect, ApplyReferenceBoundaryEffect)
            or (isinstance(effect, ApplyPromptEffect) and _prompt_moves_body(effect, before))
            for effect in effects
        )
    )
    if not moved:
        return after
    return replace(after, body_generation=after.body_generation + 1, body_observation=None)


def _reduce_body_state_observed(
    state: LiveVisualState, event: BodyStateObserved
) -> LiveVisualReduction:
    _timestamp("now", event.now)
    if not isinstance(event.observation, BodyStateObservation):
        raise TypeError("observation must be a BodyStateObservation")
    if state.closed or not _body_observation_matches(state, event.observation):
        return LiveVisualReduction(state)
    return LiveVisualReduction(replace(state, body_observation=event.observation))


def current_body_observation(state: LiveVisualState) -> BodyStateObservation | None:
    """Return the stored body observation if no body motion has occurred since it was recorded, or
    None."""

    observation = state.body_observation
    if (
        observation is None
        or _body_may_be_moving(state)
        or not _body_observation_matches(state, observation)
    ):
        return None
    return observation


def settled_body_state_moment(
    state: LiveVisualState,
    *,
    epoch: int,
    queue_revision: int | None,
) -> BodyStateMoment | None:
    """Return the settled body-state moment for media matching the current epoch and queue revision
    once no body motion or unacknowledged prompt is pending, or None."""

    if (
        _body_may_be_moving(state)
        or state.pending_prompt_effect_id is not None
        or epoch != state.waterline.epoch
        or (queue_revision is not None and queue_revision != state.queue_snapshot.revision)
    ):
        return None
    return BodyStateMoment(
        epoch=state.waterline.epoch,
        queue_revision=state.queue_snapshot.revision,
        body_generation=state.body_generation,
    )


def current_body_state_sentences(state: LiveVisualState) -> BodyStateSentences | None:
    """Format the current body observation as one sentence per body part using committed queue
    hand-slot assignments and caption names, or return None."""

    observation = current_body_observation(state)
    if observation is None:
        return None
    snapshot = state.queue_snapshot
    held = tuple(
        HeldHand(side, reference_name(layer.reference.description), layer.reference.description)
        for layer in (*snapshot.layers, *snapshot.held_over_layers)
        if layer.application_kind == "object"
        for side in sorted(r2v_slot_occupied_hands(layer.semantic_slot))
    )
    pronoun, be, possessive = subject_pronouns(str(snapshot.initial_prompt.get("Subject") or ""))
    return body_state_sentences(
        observation, pronoun=pronoun, be=be, possessive=possessive, held_hands=held
    )


def live_visual_media_is_current(
    state: LiveVisualState,
    *,
    epoch: int,
    queue_revision: int | None,
) -> bool:
    """Reject media known to predate the package's committed boundary."""

    media_epoch = _non_negative("epoch", epoch)
    if media_epoch < state.waterline.epoch:
        return False
    if queue_revision is not None and queue_revision != state.queue_snapshot.revision:
        return False
    return True


__all__ = [
    "LIVE_VISUAL_STATE_SCHEMA",
    "LIVE_VISUAL_STATE_SCHEMA_VERSION",
    "REFERENCE_DEPARTURE_ACK_TIMEOUT_SECONDS",
    "REFERENCE_DEPARTURE_RESEND_SECONDS",
    "REFERENCE_DEPARTURE_TIMEOUT_SECONDS",
    "ActionReady",
    "ActionRequested",
    "ActionStopRequested",
    "ApplyPromptEffect",
    "ApplyReferenceBoundaryEffect",
    "CancelLiveTimerEffect",
    "DeferredLiveAction",
    "LateLiveAction",
    "LiveActionState",
    "LiveIdleElapsed",
    "LivePromptWaterline",
    "LiveSessionClosed",
    "LiveSpeechState",
    "LiveTimerFired",
    "LiveVisualEffect",
    "LiveVisualEvent",
    "LiveVisualReducer",
    "LiveVisualReduction",
    "LiveVisualState",
    "NativeMediaBoundary",
    "PendingReferenceBoundary",
    "PendingReferenceDeparture",
    "ReferenceDepartureFailed",
    "BodyStateObserved",
    "current_body_observation",
    "current_body_state_sentences",
    "settled_body_state_moment",
    "ReferenceDepartureMediaObserved",
    "PromptEffectApplied",
    "PromptEffectFailed",
    "ProvidedPromptReady",
    "ReferenceBoundaryApplied",
    "ReferenceBoundaryFailed",
    "ReferenceIntentFailed",
    "ReferenceIntentStarted",
    "ReferenceSnapshotRequested",
    "ScheduleLiveTimerEffect",
    "SpeechAudioDrained",
    "SpeechAudioStarted",
    "SpeechInterrupted",
    "SpeechResponseDone",
    "SpeechResponseStarted",
    "TerminateLiveSessionEffect",
    "WaitForAudioDrainEffect",
    "coalesce_live_visual_effects",
    "encode_live_reference_boundary_effect",
    "encode_live_prompt_effect",
    "end_serial_reference_instruction",
    "prepare_video_prompt_effect",
    "prepare_live_reference_boundary_effect",
    "initialize_live_visual_state",
    "live_visual_state_from_dict",
    "live_visual_media_is_current",
    "live_visual_state_to_dict",
    "reduce_live_visual_events",
    "reduce_live_visual_state",
    "live_visual_recovery_event",
    "r2v_departure_reference_ids",
    "recover_live_visual_transport",
    "reference_departure_failure_reason",
    "replay_live_visual_history",
    "start_live_visual_session",
    "withhold_video_prompt_effect",
]
