"""Shared server-owned Recap defaults for live and stateless construction."""

from __future__ import annotations

import math
import os
from collections.abc import Mapping
from dataclasses import dataclass
from dataclasses import replace as dataclass_replace
from pathlib import Path

from director.recap import (
    ResolvedSystemPrompts,
    render_behavior_prompt_block,
    resolve_system_prompts,
    validate_caption_window_seconds,
)
from director.recap.prompts.personas import PersonaProfile, load_persona_profile
from director.recap.runtime.stage_diagnostics import STAGE_NAMES

from .api_contract import SessionControl, behavior_prompt_specs


@dataclass(frozen=True)
class RecapStageTimeouts:
    subject: float = 3.0
    item: float = 3.0
    performance: float = 3.0
    emotion: float = 3.0

    def __post_init__(self) -> None:
        for stage, value in self.as_dict().items():
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or value <= 0
            ):
                raise ValueError(f"{stage}_timeout_seconds must be a finite positive number")

    def as_dict(self) -> dict[str, float]:
        return {stage: getattr(self, stage) for stage in STAGE_NAMES}

    @property
    def max_seconds(self) -> float:
        return max(self.subject, self.item, self.performance, self.emotion)


def resolve_recap_stage_timeouts(environ: Mapping[str, str]) -> RecapStageTimeouts:
    """Freeze the supplied environment without reading process-global configuration."""
    return RecapStageTimeouts(
        **{
            stage: float(environ.get(f"DIRECTOR_RECAP_{stage.upper()}_TIMEOUT_S", "3"))
            for stage in STAGE_NAMES
        }
    )


def resolve_recap_caption_window_seconds(environ: Mapping[str, str]) -> float:
    """Read the final caption's default local duration, independently of LLM budgets."""
    try:
        return validate_caption_window_seconds(
            float(environ.get("DIRECTOR_RECAP_CAPTION_WINDOW_SECONDS", "5"))
        )
    except (TypeError, ValueError):
        raise ValueError(
            "DIRECTOR_RECAP_CAPTION_WINDOW_SECONDS must be a finite number between 0.1 and 60"
        ) from None


def resolve_service_system_prompts(
    control: SessionControl,
    *,
    persona_profile: PersonaProfile | None = None,
    environ: Mapping[str, str] | None = None,
) -> ResolvedSystemPrompts:
    """Resolve model-facing Recap system prompts using precedence `DIRECTOR_RECAP_SUBJECT_PROMPT_PATH`,
    wire override, persona profile core, and package default while preserving the caller's
    `camera_vision` policy."""
    env = os.environ if environ is None else environ
    if persona_profile is None:
        profile_id = str(
            control.persona.profile_id
            or env.get("DIRECTOR_DEFAULT_PERSONA_PROFILE", "default")
        )
        persona_profile = load_persona_profile(profile_id)
    overrides = control.system_prompt_overrides()
    subject_prompt_path = env.get("DIRECTOR_RECAP_SUBJECT_PROMPT_PATH", "").strip()
    if subject_prompt_path:
        overrides = dataclass_replace(
            overrides,
            recap_subject_system=Path(subject_prompt_path).read_text(encoding="utf-8").strip(),
        )
    return resolve_system_prompts(
        overrides,
        persona_profile=persona_profile,
        subject_behavior_prompt=render_behavior_prompt_block(
            behavior_prompt_specs(control.behaviors),
            target="recap",
        ),
    )
