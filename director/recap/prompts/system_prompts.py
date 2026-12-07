"""Catalog and resolver for model-facing system prompts, supporting `SystemPromptOverrides` and persona
layering while keeping locked parser-contract slots read-only."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, fields, replace
from typing import Any, Literal

from .personas import PersonaProfile, load_persona_profile, resolve_profile_subject_prompt
from .library import (
    compose_persona_default_action_performance_prompt,
    compose_persona_default_action_prompt,
    load_baseline_style_lighting_prompt,
    load_baseline_subject_environment_prompt,
    load_core_performance_prompt,
    load_r2v_placement_system_prompt,
    load_r2v_vlm_system_prompt,
    resolve_persona_subject_prompt,
    resolve_recap_system_prompts,
    validate_persona_default_action,
    validate_persona_performance,
)

TTS_REPLY_PLANNER_PROMPT = """\
Answer the user's spoken request as a natural realtime voice assistant.
Return exactly one compact JSON object with this schema:
{"text":"the exact words to speak","style":"a short TTS delivery instruction"}

The text must directly answer the user in the requested language and must not mention this schema.
The style must describe only audible delivery such as language or dialect, emotion, pace, volume,
and prosody. Do not put stage directions, Markdown, code fences, or extra keys in the response.
"""


SYSTEM_PROMPT_CATALOG_VERSION = "1"

SystemPromptMode = Literal["replace", "prepend", "fragment", "locked"]
SystemPromptSource = Literal[
    "package-default",
    "override",
    "injected",
    "business-default",
]

_MAX_PROMPT_LENGTH = 100_000
_MAX_FRAGMENT_LENGTH = 50_000


@dataclass(frozen=True)
class SystemPromptOverrides:
    """Caller-owned system prompt text; every unset field keeps the package default."""

    recap_subject_system: str | None = None
    recap_subject_persona: str | None = None
    recap_default_action_persona: str | None = None
    recap_performance_system: str | None = None
    recap_performance_persona: str | None = None
    recap_emotion_system: str | None = None
    recap_item_system: str | None = None
    baseline_subject_environment: str | None = None
    baseline_style_lighting: str | None = None
    r2v_reference_analysis_system: str | None = None
    r2v_placement_system: str | None = None
    tts_reply_planner_system: str | None = None
    omni_default_actions: str | None = None

    def __post_init__(self) -> None:
        for item in fields(self):
            value = getattr(self, item.name)
            if value is None:
                continue
            if not isinstance(value, str):
                raise TypeError(f"system prompt override {item.name} must be text or None")
            value = value.strip()
            if not value:
                raise ValueError(f"system prompt override {item.name} cannot be blank")
            limit = _MAX_FRAGMENT_LENGTH if item.name.endswith("_persona") else _MAX_PROMPT_LENGTH
            if len(value) > limit:
                raise ValueError(f"system prompt override {item.name} exceeds {limit} characters")
            object.__setattr__(self, item.name, value)
        if self.recap_performance_persona is not None:
            reason = validate_persona_performance(self.recap_performance_persona)
            if reason is not None:
                raise ValueError(reason)
        if self.recap_default_action_persona is not None:
            reason = validate_persona_default_action(self.recap_default_action_persona)
            if reason is not None:
                raise ValueError(reason)

    @classmethod
    def from_mapping(
        cls,
        value: SystemPromptOverrides | Mapping[str, object] | None,
    ) -> SystemPromptOverrides:
        """Accept an override object, a JSON-style mapping, or None."""

        if value is None:
            return cls()
        if isinstance(value, SystemPromptOverrides):
            return value
        if not isinstance(value, Mapping):
            raise TypeError("system prompt overrides must be a mapping or SystemPromptOverrides")
        known = {item.name for item in fields(cls)}
        unknown = sorted(str(key) for key in value if key not in known)
        if unknown:
            raise ValueError(f"unknown system prompt override fields: {', '.join(unknown)}")
        return cls(**{str(key): item for key, item in value.items() if item is not None})

    @property
    def is_empty(self) -> bool:
        return all(getattr(self, item.name) is None for item in fields(self))

    def merged(
        self,
        other: SystemPromptOverrides | Mapping[str, object] | None,
    ) -> SystemPromptOverrides:
        """Return these overrides with every field ``other`` sets taking precedence."""

        layer = SystemPromptOverrides.from_mapping(other)
        return replace(
            self,
            **{
                item.name: getattr(layer, item.name)
                for item in fields(layer)
                if getattr(layer, item.name) is not None
            },
        )

    def as_dict(self) -> dict[str, str]:
        """Only the fields that are set, in declaration order."""

        return {
            item.name: getattr(self, item.name)
            for item in fields(self)
            if getattr(self, item.name) is not None
        }


RESOLVED_SYSTEM_PROMPT_IDS = (
    "recap_subject_system",
    "recap_performance_system",
    "recap_emotion_system",
    "recap_item_system",
    "baseline_subject_environment",
    "baseline_style_lighting",
    "r2v_reference_analysis_system",
    "r2v_placement_system",
    "tts_reply_planner_system",
    "omni_default_actions",
    "recap_default_action_persona",
)


@dataclass(frozen=True)
class ResolvedSystemPrompts:
    """Resolved system prompt strings for each model call alongside the `recap_engine_kwargs` needed to
    construct a matching `RecapEngine`."""

    persona_profile_id: str | None
    overrides: SystemPromptOverrides
    prompts: Mapping[str, str]
    sources: Mapping[str, SystemPromptSource]
    recap_engine_kwargs: Mapping[str, str | bool | None] = field(repr=False)
    persona_subject_source: str = "package-default"
    persona_subject_rejected_reason: str | None = None

    @property
    def recap_stage_prompts(self) -> dict[str, str]:
        """The four Recap stage prompts in ``resolve_recap_system_prompts`` order."""

        return {
            key: self.prompts[key]
            for key in (
                "recap_subject_system",
                "recap_performance_system",
                "recap_emotion_system",
                "recap_item_system",
            )
        }

    def as_dict(self) -> dict[str, Any]:
        return {
            "catalog_version": SYSTEM_PROMPT_CATALOG_VERSION,
            "persona_profile_id": self.persona_profile_id,
            "overrides": self.overrides.as_dict(),
            "prompts": dict(self.prompts),
            "sources": dict(self.sources),
            "persona_subject_source": self.persona_subject_source,
            "persona_subject_rejected_reason": self.persona_subject_rejected_reason,
        }


def _source(value: str | None) -> SystemPromptSource:
    return "package-default" if value is None else "override"


def resolve_system_prompts(
    overrides: SystemPromptOverrides | Mapping[str, object] | None = None,
    *,
    persona_profile: PersonaProfile | str | None = None,
    subject_behavior_prompt: str = "",
) -> ResolvedSystemPrompts:
    """Resolve all overridable system prompts by layering `persona_profile`, `overrides`, and
    `subject_behavior_prompt` over package defaults."""

    layer = SystemPromptOverrides.from_mapping(overrides)
    profile = (
        load_persona_profile(persona_profile)
        if isinstance(persona_profile, str)
        else persona_profile
    )
    if profile is not None and not isinstance(profile, PersonaProfile):
        raise TypeError("persona_profile must be a PersonaProfile, a profile id, or None")
    persona = (
        resolve_persona_subject_prompt(injected_habits=layer.recap_subject_persona)
        if profile is None
        else resolve_profile_subject_prompt(profile, layer.recap_subject_persona)
    )
    subject_core_without_default_action = layer.recap_subject_system or persona.subject_prompt
    subject_core = layer.recap_subject_system or compose_persona_default_action_prompt(
        layer.recap_default_action_persona,
        persona.subject_prompt,
    )
    behavior = str(subject_behavior_prompt or "").strip()
    if behavior:
        subject_core = "\n\n".join((subject_core, behavior))
        subject_core_without_default_action = "\n\n".join(
            (subject_core_without_default_action, behavior)
        )
    profile_performance_persona = None
    profile_performance_prompt = None
    if profile is not None:
        profile_performance_persona = profile.performance_persona
        profile_performance_prompt = profile.performance_prompt
    performance_persona = layer.recap_performance_persona
    if (
        performance_persona is None
        and layer.recap_performance_system is None
        and profile is not None
    ):
        performance_persona = profile_performance_persona
    item_prompt = layer.recap_item_system
    if item_prompt is None and profile is not None:
        item_prompt = profile.item_prompt
    performance_prompt = layer.recap_performance_system
    if performance_prompt is None and profile is not None:
        performance_prompt = profile_performance_prompt
    # The Performance persona is appended exactly once, by resolve_recap_system_prompts, so the
    # default-action section is composed onto the bare core prompt here.
    performance_core = performance_prompt or load_core_performance_prompt()
    performance_prompt_without_default_action = performance_core
    if layer.recap_default_action_persona and layer.recap_performance_system is None:
        performance_prompt = compose_persona_default_action_performance_prompt(
            layer.recap_default_action_persona,
            performance_core,
        )
    recap_engine_kwargs = {
        "subject_prompt": subject_core,
        "performance_prompt": performance_prompt,
        "performance_persona": performance_persona,
        "emotion_prompt": layer.recap_emotion_system,
        "item_prompt": item_prompt,
    }
    resolved_stage_prompts = resolve_recap_system_prompts(
        **recap_engine_kwargs,
    )
    if layer.recap_default_action_persona and layer.recap_subject_system is None:
        closed_kwargs = dict(recap_engine_kwargs)
        closed_kwargs["subject_prompt"] = subject_core_without_default_action
        closed_kwargs["performance_prompt"] = performance_prompt_without_default_action
        closed_stage_prompts = resolve_recap_system_prompts(
            **closed_kwargs,
        )
        recap_engine_kwargs["subject_prompt_without_default_action"] = closed_stage_prompts[
            "recap_subject_system"
        ]
        recap_engine_kwargs["performance_prompt_without_default_action"] = closed_stage_prompts[
            "recap_performance_system"
        ]
    prompts = {
        **resolved_stage_prompts,
        "baseline_subject_environment": (
            layer.baseline_subject_environment or load_baseline_subject_environment_prompt()
        ),
        "baseline_style_lighting": (
            layer.baseline_style_lighting or load_baseline_style_lighting_prompt()
        ),
        "r2v_reference_analysis_system": (
            layer.r2v_reference_analysis_system or load_r2v_vlm_system_prompt()
        ),
        "r2v_placement_system": layer.r2v_placement_system or load_r2v_placement_system_prompt(),
        "tts_reply_planner_system": layer.tts_reply_planner_system or TTS_REPLY_PLANNER_PROMPT,
        "omni_default_actions": layer.omni_default_actions or "",
        "recap_default_action_persona": layer.recap_default_action_persona or "",
    }
    subject_source: SystemPromptSource = (
        "override" if layer.recap_subject_system is not None else persona.source
    )
    sources: dict[str, SystemPromptSource] = {
        "recap_subject_system": subject_source,
        "recap_performance_system": (
            "override"
            if layer.recap_performance_system is not None
            else "injected"
            if (
                layer.recap_performance_persona is not None
                or layer.recap_default_action_persona is not None
            )
            else "business-default"
            if (
                profile_performance_persona is not None
                or profile_performance_prompt is not None
            )
            else "package-default"
        ),
        "recap_emotion_system": _source(layer.recap_emotion_system),
        "recap_item_system": (
            "override"
            if layer.recap_item_system is not None
            else "business-default"
            if item_prompt is not None
            else "package-default"
        ),
        "baseline_subject_environment": _source(layer.baseline_subject_environment),
        "baseline_style_lighting": _source(layer.baseline_style_lighting),
        "r2v_reference_analysis_system": _source(layer.r2v_reference_analysis_system),
        "r2v_placement_system": _source(layer.r2v_placement_system),
        "tts_reply_planner_system": _source(layer.tts_reply_planner_system),
        "omni_default_actions": _source(layer.omni_default_actions),
        "recap_default_action_persona": (
            "injected" if layer.recap_default_action_persona is not None else "package-default"
        ),
    }
    return ResolvedSystemPrompts(
        persona_profile_id=None if profile is None else profile.id,
        overrides=layer,
        prompts={key: prompts[key] for key in RESOLVED_SYSTEM_PROMPT_IDS},
        sources={key: sources[key] for key in RESOLVED_SYSTEM_PROMPT_IDS},
        recap_engine_kwargs=recap_engine_kwargs,
        persona_subject_source=persona.source,
        persona_subject_rejected_reason=persona.rejected_reason,
    )


__all__ = [
    "RESOLVED_SYSTEM_PROMPT_IDS",
    "ResolvedSystemPrompts",
    "SystemPromptMode",
    "SystemPromptOverrides",
    "SystemPromptSource",
    "resolve_system_prompts",
]
