"""Admission helpers that reduce live visual events and pre-encode outgoing prompts before committing
state transitions."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from .session_reducer import (
    ApplyPromptEffect,
    LiveVisualEffect,
    LiveVisualEvent,
    LiveVisualReduction,
    LiveVisualState,
    coalesce_live_visual_effects,
    reduce_live_visual_state,
)

__all__ = [
    "CheckedLiveVisualReduction",
    "VideoPromptEncoder",
    "reduce_live_visual_checked",
    "reduce_live_visual_events_checked",
]

VideoPromptEncoder = Callable[[ApplyPromptEffect, LiveVisualState], Mapping[str, Any]]


@dataclass(frozen=True)
class CheckedLiveVisualReduction:
    """A reduction whose every outgoing prompt already has its encoded wire."""

    state: LiveVisualState
    effects: tuple[LiveVisualEffect, ...]
    wire_prompts: Mapping[str, Mapping[str, Any]]

    @property
    def reduction(self) -> LiveVisualReduction:
        return LiveVisualReduction(self.state, self.effects)


def _encode_all(
    effects: Sequence[LiveVisualEffect],
    state: LiveVisualState,
    encode_prompt: VideoPromptEncoder,
) -> dict[str, Mapping[str, Any]]:
    return {
        effect.effect_id: dict(encode_prompt(effect, state))
        for effect in effects
        if isinstance(effect, ApplyPromptEffect)
    }


def reduce_live_visual_checked(
    state: LiveVisualState,
    event: LiveVisualEvent,
    *,
    encode_prompt: VideoPromptEncoder,
    coalesce: bool = False,
) -> CheckedLiveVisualReduction:
    """Reduce a single live visual event and encode its outgoing prompts (optionally coalesced),
    propagating encoder errors before state installation."""

    if not isinstance(state, LiveVisualState):
        raise TypeError("state must be a LiveVisualState")
    reduction = reduce_live_visual_state(state, event)
    effects = (
        coalesce_live_visual_effects(reduction.state, reduction.effects)
        if coalesce
        else tuple(reduction.effects)
    )
    return CheckedLiveVisualReduction(
        reduction.state, tuple(effects), _encode_all(effects, reduction.state, encode_prompt)
    )


def reduce_live_visual_events_checked(
    state: LiveVisualState,
    events: Sequence[LiveVisualEvent],
    *,
    encode_prompt: VideoPromptEncoder,
    coalesce: bool = True,
) -> CheckedLiveVisualReduction:
    """Encode an ingress burst event by event, then keep the authoritative effects."""

    current = state
    effects: list[LiveVisualEffect] = []
    wires: dict[str, Mapping[str, Any]] = {}
    for event in events:
        checked = reduce_live_visual_checked(current, event, encode_prompt=encode_prompt)
        current = checked.state
        effects.extend(checked.effects)
        wires.update(checked.wire_prompts)
    retained = coalesce_live_visual_effects(current, effects) if coalesce else tuple(effects)
    kept = {effect.effect_id for effect in retained if isinstance(effect, ApplyPromptEffect)}
    return CheckedLiveVisualReduction(
        current,
        tuple(retained),
        {effect_id: wire for effect_id, wire in wires.items() if effect_id in kept},
    )
