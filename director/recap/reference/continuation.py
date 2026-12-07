"""Manage continuation of physical reference instructions after their declaration settle ACK arrives."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Literal

from .references import R2VIntentDecision
from ..runtime.session_reducer import (
    ActionStopRequested,
    LiveSessionClosed,
    LiveVisualState,
    PromptEffectApplied,
    ReferenceBoundaryApplied,
)


class LiveReferenceBusy(RuntimeError):
    """Raised when a boundary is still awaiting its inference acknowledgement."""


def reference_busy_decision(decision: R2VIntentDecision) -> R2VIntentDecision:
    """Keep a refused overlapping spoken reference request observable."""

    return replace(
        decision,
        status="clarify",
        reason="a serial reference instruction is already in progress",
        effective_action="",
        spoken_notice="A reference change is still in progress; please try again once it finishes.",
    )


@dataclass(frozen=True)
class ReferenceContinuation:
    queue_revision: int
    action_generation: int
    epoch: int

    @classmethod
    def after_ack(
        cls,
        before: LiveVisualState,
        event: object,
        after: LiveVisualState,
    ) -> ReferenceContinuation | None:
        pending = before.pending_reference
        if (
            not isinstance(event, ReferenceBoundaryApplied)
            or event.transition_budget_seconds is None
            or pending is None
            or pending.effect_id != event.effect_id
            or after.pending_reference is not None
            or after.queue_snapshot.revision != event.queue_revision
            or after.action.authority != "reference"
            or after.action.stage != "holding"
            or after.action.reference_transition is None
        ):
            return None
        return cls(after.queue_snapshot.revision, after.action.generation, after.epoch)

    def observe(
        self,
        before: LiveVisualState,
        event: object,
        after: LiveVisualState,
    ) -> Literal["waiting", "ready", "cancelled"]:
        action = before.action
        if (
            isinstance(event, (ActionStopRequested, LiveSessionClosed))
            or after.closed
            or after.epoch != self.epoch
            or after.queue_snapshot.revision != self.queue_revision
            or action.generation != self.action_generation
        ):
            return "cancelled"
        if (
            isinstance(event, PromptEffectApplied)
            and action.authority == "reference"
            and action.stage == "settling"
            and event.effect_id == action.apply_effect_id
            and event.effect_id == before.pending_prompt_effect_id
            and after.pending_prompt_effect_id != event.effect_id
            and after.waterline.revision == event.revision
            and after.waterline.queue_revision == event.queue_revision == self.queue_revision
            and after.waterline.epoch == event.epoch
            and after.waterline.chunk_seq == event.chunk_seq
            and after.action.generation != self.action_generation
        ):
            return "ready"
        if (
            after.action.generation == self.action_generation
            and after.action.authority == "reference"
            and after.action.stage in {"holding", "settling"}
        ):
            return "waiting"
        return "cancelled"
