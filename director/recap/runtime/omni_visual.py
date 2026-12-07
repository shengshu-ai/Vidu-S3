"""Package-owned Omni context and lifecycle for committed live visual state."""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, ClassVar, Union

from ..state.posture import posture_label
from ..reference.queue import (
    R2VReferenceQueueSnapshot,
    R2VReferenceQueueState,
    compose_r2v_queue_multimodal_description,
    is_r2v_reference_layer_visible,
    resolve_r2v_queue_intent,
)
from ..reference.references import R2VIntentDecision

if TYPE_CHECKING:
    from .session_reducer import LiveVisualState


@dataclass(frozen=True)
class OmniVisualTurnPlan:
    """Complete package decision for one Omni user turn."""

    instructions: str
    visual_context: str
    queue_revision: int
    active_reference_ids: tuple[str, ...]
    intent_decision: R2VIntentDecision | None = None
    guidance: str = ""
    """The turn-specific part of ``instructions``, without the base persona.

    Providers that replace their instructions wholesale send ``instructions``.
    Providers whose only writable channel appends to an immutable session send
    this instead, so the persona is not repeated on every turn.
    """


@dataclass(frozen=True)
class LiveVisualReferenceCaption:
    """One ACK-committed reference exposed to client-side tools."""

    reference_id: str
    kind: str
    application_kind: str
    semantic_slot: str
    description: str
    visible: bool = True


LIVE_VISUAL_CAPTION_BUNDLE_SCHEMA = "vidu-s3.director.live-visual-caption-bundle"


@dataclass(frozen=True)
class LiveVisualCaptionBundle:
    """Package-owned captions and structured facts for external tools."""

    schema: ClassVar[str] = LIVE_VISUAL_CAPTION_BUNDLE_SCHEMA
    schema_version: int
    queue_revision: int
    active_reference_ids: tuple[str, ...]
    references: tuple[LiveVisualReferenceCaption, ...]
    omni_caption: str
    renderer_multimodal_caption: str
    resolved_video_prompt: Mapping[str, str]
    recap_stage_captions: Mapping[str, str]
    pending_reference: bool
    speech_phase: str | None
    response_active: bool | None
    acknowledged_action: str | None
    holding_subject: str = ""
    held_item: str = ""
    holding_reference_id: str | None = None
    intent_decision: R2VIntentDecision | None = None


@dataclass(frozen=True)
class OmniVisualRoutingState:
    """Opaque lifecycle state for a temporary Omni instruction override."""

    base_instructions: str
    routed_instructions: str | None = None
    pending_turn_id: int | None = None
    active_response_id: str | None = None
    generation: int = 0
    push_on_change: bool = False
    """Set for providers whose instructions are append-only and whose replies
    Director cannot trigger. For them the user turn is too late a moment to deliver
    visual state; see OmniVisualStateChanged."""
    pushed_guidance: str | None = None
    deferred_visual_state: (
        LiveVisualState | R2VReferenceQueueSnapshot | R2VReferenceQueueState | None
    ) = None
    """Visual state that changed while the user was mid-utterance, held until
    the reply it would have suppressed is done."""

    def __post_init__(self) -> None:
        object.__setattr__(self, "base_instructions", str(self.base_instructions))
        if self.routed_instructions is not None:
            object.__setattr__(
                self,
                "routed_instructions",
                str(self.routed_instructions),
            )
        if self.pending_turn_id is not None:
            _positive_turn_id(self.pending_turn_id)
        if self.active_response_id is not None:
            object.__setattr__(
                self,
                "active_response_id",
                _identifier("response_id", self.active_response_id),
            )
        if isinstance(self.generation, bool) or not isinstance(self.generation, int):
            raise TypeError("Omni visual generation must be an integer")
        if self.generation < 0:
            raise ValueError("Omni visual generation must be non-negative")


@dataclass(frozen=True)
class OmniVisualUserTurn:
    turn_id: int
    text: str
    current_instructions: str
    visual_state: LiveVisualState | R2VReferenceQueueSnapshot | R2VReferenceQueueState

    def __post_init__(self) -> None:
        _positive_turn_id(self.turn_id)
        object.__setattr__(self, "text", str(self.text or "").strip())
        object.__setattr__(
            self,
            "current_instructions",
            str(self.current_instructions),
        )


@dataclass(frozen=True)
class OmniVisualResponseStarted:
    response_id: str
    turn_id: int | None = None

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "response_id",
            _identifier("response_id", self.response_id),
        )
        if self.turn_id is not None:
            _positive_turn_id(self.turn_id)


@dataclass(frozen=True)
class OmniVisualResponseCompleted:
    response_id: str
    current_instructions: str

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "response_id",
            _identifier("response_id", self.response_id),
        )
        object.__setattr__(
            self,
            "current_instructions",
            str(self.current_instructions),
        )


@dataclass(frozen=True)
class OmniVisualStateChanged:
    """Event emitted immediately when the renderer commits new visual state outside a user turn,
    ensuring both turn-based and full-duplex providers receive updated context in time."""

    current_instructions: str
    visual_state: LiveVisualState | R2VReferenceQueueSnapshot | R2VReferenceQueueState
    user_speaking: bool = False
    """Whether the microphone is currently detecting user speech.

    Full-duplex providers may misinterpret visual state updates pushed
    mid-utterance as immediate instructions and drop their reply. The app
    reports this state so downstream logic can defer updates until speech ends.
    """


OmniVisualRoutingEvent = Union[
    OmniVisualUserTurn,
    OmniVisualResponseStarted,
    OmniVisualResponseCompleted,
    OmniVisualStateChanged,
]


@dataclass(frozen=True)
class ApplyOmniInstructionsEffect:
    """Effect requesting a transport adapter to bind package instructions to Omni, scoped to
    ``turn_id`` when provided or applied at the session level when omitted."""

    instructions: str
    reason: str
    turn_id: int | None = None
    guidance: str = ""
    """The same decision expressed as an append, for sessions that cannot be rewritten.

    Empty when the effect restores the base persona, which an append cannot undo.
    """
    immediate: bool = False
    """Send now, unbound from any turn, because the next turn is already too late."""

    def __post_init__(self) -> None:
        object.__setattr__(self, "instructions", str(self.instructions))
        object.__setattr__(self, "reason", str(self.reason))
        object.__setattr__(self, "guidance", str(self.guidance))
        if self.turn_id is not None:
            _positive_turn_id(self.turn_id)


@dataclass(frozen=True)
class OmniVisualRoutingReduction:
    state: OmniVisualRoutingState
    effects: tuple[ApplyOmniInstructionsEffect, ...] = ()
    plan: OmniVisualTurnPlan | None = None


def initialize_omni_visual_routing_state(
    base_instructions: str,
    *,
    push_on_change: bool = False,
) -> OmniVisualRoutingState:
    """Initialize package-owned Omni visual routing state."""

    return OmniVisualRoutingState(
        base_instructions=str(base_instructions),
        push_on_change=bool(push_on_change),
    )


def compose_committed_live_visual_context(
    visual_state: LiveVisualState | R2VReferenceQueueSnapshot | R2VReferenceQueueState,
) -> str:
    """Describe only ACK-committed state that Omni may treat as visible truth."""

    snapshot, live_state = _resolve_visual_state(visual_state)
    lines = [
        "[Committed live visual state]",
        f"Reference queue revision: {snapshot.revision}.",
    ]
    scene = _committed_scene(snapshot)
    if scene:
        lines.append(f"The surroundings the renderer is drawing: {scene}")
        lines.append(
            "Those surroundings are the whole scene. Do not agree to put anything down on, "
            "lean against, pick anything up from, or otherwise use furniture, props, or "
            "scenery the description above does not mention, and do not describe any to the "
            "user as if they were there."
        )
    if snapshot.layers:
        lines.append(
            "The video renderer has committed the following state. Use it to answer questions "
            "about what the character currently holds, wears, or has as the background:"
        )
        for layer in snapshot.layers:
            role = _visual_role(layer.application_kind, layer.semantic_slot)
            if is_r2v_reference_layer_visible(layer, snapshot.accessory_feedback):
                lines.append(f"- {role}: {layer.reference.description.rstrip('. ')}.")
            else:
                lines.append(
                    f"- Not currently worn ({role} source remains queued for possible "
                    f"re-use): {layer.reference.description.rstrip('. ')}."
                )
        lines.append(
            "Queued references remain available until an explicit replace, pop, or clear. "
            "Their visible/dormant wearable state follows committed appearance actions."
        )
    else:
        lines.append("There are no committed live reference objects, garments, or backgrounds.")
    if snapshot.accessory_feedback.states:
        lines.append("Committed wearable appearance state:")
        for kind, present in snapshot.accessory_feedback.states:
            label = kind.replace("_", " ")
            lines.append(f"- {label}: {'currently worn' if present else 'not currently worn'}.")

    if snapshot.posture_state.active:
        lines.append(
            "Committed body posture: the character is currently "
            f"{posture_label(snapshot.posture_state.posture)} and holds that posture. "
            "Answer questions about what the character is doing or how they are positioned "
            "from this, and do not describe them as standing or sitting."
        )

    if live_state is not None:
        item_feedback = live_state.item_feedback
        if item_feedback.holding_subject:
            lines.append(f"Committed conversational holding state: {item_feedback.holding_subject}")
            if item_feedback.item:
                lines.append(f"Committed held-item appearance: {item_feedback.item}")
        if live_state.pending_reference is not None or live_state.pending_reference_intent_id:
            lines.append(
                "A reference update is pending. Do not describe its target as visible until it "
                "is acknowledged; the committed state above remains authoritative."
            )
        if live_state.action.stage in {"holding", "recovery"}:
            performance = str(live_state.current_prompt.get("Performance") or "").strip()
            if performance:
                lines.append(f"Current acknowledged action: {performance}")
        lines.append(
            "Current speech phase: "
            f"{live_state.speech.phase.value}; response_active="
            f"{str(live_state.speech.response_active).lower()}."
        )
    return "\n".join(lines)


def compose_live_visual_caption_bundle(
    visual_state: LiveVisualState | R2VReferenceQueueSnapshot | R2VReferenceQueueState,
    *,
    user_text: str = "",
) -> LiveVisualCaptionBundle:
    """Expose package-derived captions without asking tools to interpret state."""

    snapshot, live_state = _resolve_visual_state(visual_state)
    acknowledged_action = None
    if live_state is not None and live_state.action.stage in {"holding", "recovery"}:
        acknowledged_action = (
            str(live_state.current_prompt.get("Performance") or "").strip() or None
        )
    item_feedback = live_state.item_feedback if live_state is not None else None
    resolved_video_prompt = (
        live_state.settled_prompt if live_state is not None else snapshot.prompt()
    )
    return LiveVisualCaptionBundle(
        schema_version=1,
        queue_revision=snapshot.revision,
        active_reference_ids=snapshot.reference_ids,
        references=tuple(
            LiveVisualReferenceCaption(
                reference_id=layer.id,
                kind=layer.reference.kind,
                application_kind=layer.application_kind,
                semantic_slot=layer.semantic_slot,
                description=layer.reference.description,
                visible=is_r2v_reference_layer_visible(
                    layer,
                    snapshot.accessory_feedback,
                ),
            )
            for layer in snapshot.layers
        ),
        omni_caption=compose_committed_live_visual_context(visual_state),
        renderer_multimodal_caption=compose_r2v_queue_multimodal_description(
            snapshot.initial_prompt,
            snapshot.layers,
            accessory_feedback=snapshot.accessory_feedback,
        ),
        resolved_video_prompt=resolved_video_prompt,
        recap_stage_captions={
            stage: snapshot.stage_context(stage) for stage in ("subject", "performance", "item")
        },
        pending_reference=(
            live_state is not None
            and (
                live_state.pending_reference is not None
                or live_state.pending_reference_intent_id is not None
            )
        ),
        speech_phase=live_state.speech.phase.value if live_state is not None else None,
        response_active=(live_state.speech.response_active if live_state is not None else None),
        acknowledged_action=acknowledged_action,
        holding_subject=item_feedback.holding_subject if item_feedback is not None else "",
        held_item=item_feedback.item if item_feedback is not None else "",
        holding_reference_id=(item_feedback.reference_id if item_feedback is not None else None),
        intent_decision=(
            resolve_r2v_queue_intent(user_text, snapshot) if str(user_text or "").strip() else None
        ),
    )


def live_spoken_notice(
    user_text: str,
    visual_state: LiveVisualState | R2VReferenceQueueSnapshot | R2VReferenceQueueState,
) -> str:
    """Return the exact spoken correction sentence decided for the current turn, or an empty string if
    none applies."""

    snapshot, _live_state = _resolve_visual_state(visual_state)
    decision = resolve_r2v_queue_intent(user_text, snapshot)
    correcting = decision if decision is not None and decision.status == "correct" else None
    correcting = correcting or _refused_for_want_of_a_surface(user_text, snapshot)
    if correcting is None:
        return ""
    return str(correcting.spoken_notice or "").strip()


def plan_omni_visual_turn(
    base_instructions: str,
    user_text: str,
    visual_state: LiveVisualState | R2VReferenceQueueSnapshot | R2VReferenceQueueState,
) -> OmniVisualTurnPlan:
    """Compose one Omni turn from package-owned committed visual state."""

    snapshot, live_state = _resolve_visual_state(visual_state)
    should_bind_context = bool(
        snapshot.layers or snapshot.accessory_feedback.states or _committed_scene(snapshot)
    ) or (
        live_state is not None
        and (
            live_state.pending_reference is not None
            or live_state.pending_reference_intent_id is not None
            or live_state.action.active
            or bool(live_state.item_feedback.holding_subject)
        )
    )
    visual_context = (
        compose_committed_live_visual_context(visual_state) if should_bind_context else ""
    )
    decision = resolve_r2v_queue_intent(user_text, snapshot)
    correcting = decision if decision is not None and decision.status == "correct" else None
    correcting = correcting or _refused_for_want_of_a_surface(user_text, snapshot)
    turn_parts = [visual_context]
    if correcting is not None and correcting.spoken_notice:
        turn_parts.append(
            "[R2V routing correction for the next reply]\n"
            f"First tell the user exactly this correction: {correcting.spoken_notice}\n"
            f"The video system will actually perform: {correcting.effective_action}\n"
            "Do not claim that the incompatible requested operation was performed. Keep the "
            "correction brief, clear, and in the user's language."
        )
    guidance = "\n\n".join(part for part in turn_parts if part)
    parts = [str(base_instructions).strip(), guidance]
    return OmniVisualTurnPlan(
        instructions="\n\n".join(part for part in parts if part),
        visual_context=visual_context,
        queue_revision=snapshot.revision,
        active_reference_ids=snapshot.reference_ids,
        intent_decision=decision,
        guidance=guidance,
    )


def reduce_omni_visual_routing(
    state: OmniVisualRoutingState,
    event: OmniVisualRoutingEvent,
) -> OmniVisualRoutingReduction:
    """Reduce Omni instruction overrides without app-owned lifecycle decisions."""

    if not isinstance(state, OmniVisualRoutingState):
        raise TypeError("state must be an OmniVisualRoutingState")
    if isinstance(event, OmniVisualStateChanged):
        if not state.push_on_change:
            return OmniVisualRoutingReduction(state)
        if event.user_speaking:
            return OmniVisualRoutingReduction(
                replace(state, deferred_visual_state=event.visual_state)
            )
        return _push_visual_state(state, event.visual_state)
    if isinstance(event, OmniVisualUserTurn):
        base = (
            state.base_instructions
            if state.routed_instructions == event.current_instructions
            else event.current_instructions
        )
        plan = plan_omni_visual_turn(base, event.text, event.visual_state)
        if plan.instructions == event.current_instructions:
            return OmniVisualRoutingReduction(
                replace(
                    state,
                    base_instructions=base,
                    routed_instructions=None,
                    pending_turn_id=None,
                    active_response_id=None,
                ),
                plan=plan,
            )
        next_state = OmniVisualRoutingState(
            base_instructions=base,
            routed_instructions=plan.instructions,
            pending_turn_id=event.turn_id,
            generation=state.generation + 1,
        )
        return OmniVisualRoutingReduction(
            next_state,
            (
                ApplyOmniInstructionsEffect(
                    plan.instructions,
                    reason="bind committed live visual state to Omni user turn",
                    turn_id=event.turn_id,
                    guidance=plan.guidance,
                ),
            ),
            plan,
        )
    if isinstance(event, OmniVisualResponseStarted):
        if state.routed_instructions is None or state.pending_turn_id is None:
            return OmniVisualRoutingReduction(state)
        if event.turn_id is not None and event.turn_id != state.pending_turn_id:
            return OmniVisualRoutingReduction(state)
        return OmniVisualRoutingReduction(
            replace(state, active_response_id=event.response_id),
        )
    if isinstance(event, OmniVisualResponseCompleted):
        if state.deferred_visual_state is not None:
            return _push_visual_state(
                replace(state, deferred_visual_state=None),
                state.deferred_visual_state,
            )
        if state.routed_instructions is None or state.active_response_id != event.response_id:
            return OmniVisualRoutingReduction(state)
        if event.current_instructions != state.routed_instructions:
            return OmniVisualRoutingReduction(
                OmniVisualRoutingState(
                    base_instructions=event.current_instructions,
                    generation=state.generation,
                )
            )
        return OmniVisualRoutingReduction(
            OmniVisualRoutingState(
                base_instructions=state.base_instructions,
                generation=state.generation,
            ),
            (
                ApplyOmniInstructionsEffect(
                    state.base_instructions,
                    reason="restore Omni base instructions after visual-state reply",
                ),
            ),
        )
    raise TypeError(f"unsupported Omni visual routing event: {type(event).__name__}")


def _push_visual_state(
    state: OmniVisualRoutingState,
    visual_state: LiveVisualState | R2VReferenceQueueSnapshot | R2VReferenceQueueState,
) -> OmniVisualRoutingReduction:
    plan = plan_omni_visual_turn(state.base_instructions, "", visual_state)
    if not plan.guidance or plan.guidance == state.pushed_guidance:
        return OmniVisualRoutingReduction(state, plan=plan)
    return OmniVisualRoutingReduction(
        replace(state, pushed_guidance=plan.guidance),
        (
            ApplyOmniInstructionsEffect(
                plan.instructions,
                reason="push committed live visual state before the model answers",
                guidance=plan.guidance,
                immediate=True,
            ),
        ),
        plan,
    )


def _resolve_visual_state(
    visual_state: LiveVisualState | R2VReferenceQueueSnapshot | R2VReferenceQueueState,
) -> tuple[R2VReferenceQueueSnapshot, LiveVisualState | None]:
    from .session_reducer import LiveVisualState

    if isinstance(visual_state, LiveVisualState):
        return visual_state.queue_snapshot, visual_state
    if isinstance(visual_state, R2VReferenceQueueState):
        return visual_state.snapshot(), None
    if isinstance(visual_state, R2VReferenceQueueSnapshot):
        return visual_state, None
    raise TypeError("visual_state must be a LiveVisualState or R2V reference queue state/snapshot")


def _refused_for_want_of_a_surface(
    user_text: str,
    snapshot: R2VReferenceQueueSnapshot,
) -> R2VIntentDecision | None:
    """Return the refusal notice when an object cannot be set down due to a missing surface, allowing
    Omni to align its response with the queue state."""

    if not str(user_text or "").strip() or not snapshot.layers:
        return None
    from ..reference.pipeline import plan_spoken_reference_role_change

    decision, plan = plan_spoken_reference_role_change(snapshot, user_text)
    if plan is None or not plan.rehomed_off_absent_surface_ids:
        return None
    return decision


def _committed_scene(snapshot: R2VReferenceQueueSnapshot) -> str:
    """Extract the currently rendered scene description from the active prompt, including
    reference-swapped backgrounds."""

    for prompt in (snapshot.active_prompt, snapshot.initial_prompt):
        scene = str((prompt or {}).get("Environment", "") or "").strip()
        if scene:
            return _RENDERER_IMAGE_PREFIX_RE.sub("", scene).strip()
    return ""


_RENDERER_IMAGE_PREFIX_RE = re.compile(
    r"^The complete Image\d+ referenced environment:\s*",
)


def _visual_role(application_kind: str, semantic_slot: str) -> str:
    if application_kind == "object":
        return f"Held object in slot {semantic_slot}"
    if application_kind == "garment":
        return f"Worn garment in slot {semantic_slot}"
    return "Current background"


def _identifier(name: str, value: object) -> str:
    normalized = str(value or "").strip()
    if not normalized:
        raise ValueError(f"{name} cannot be blank")
    return normalized


def _positive_turn_id(value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError("turn_id must be an integer")
    if value <= 0:
        raise ValueError("turn_id must be positive")
    return value


__all__ = [
    "ApplyOmniInstructionsEffect",
    "LIVE_VISUAL_CAPTION_BUNDLE_SCHEMA",
    "LiveVisualCaptionBundle",
    "LiveVisualReferenceCaption",
    "OmniVisualResponseCompleted",
    "OmniVisualResponseStarted",
    "OmniVisualRoutingEvent",
    "OmniVisualRoutingReduction",
    "OmniVisualRoutingState",
    "OmniVisualTurnPlan",
    "OmniVisualUserTurn",
    "compose_committed_live_visual_context",
    "compose_live_visual_caption_bundle",
    "initialize_omni_visual_routing_state",
    "plan_omni_visual_turn",
    "reduce_omni_visual_routing",
]
