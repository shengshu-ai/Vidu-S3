from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from importlib import resources

from director.prompt_markers import apply_camera_vision

from .library import (
    PERSONA_ACTION_HABITS_HEADING,
    PERSONA_SOURCE_BUSINESS_DEFAULT,
    PersonaSubjectResolution,
    compose_persona_subject_prompt,
    resolve_persona_subject_prompt,
)


@dataclass(frozen=True)
class PersonaProfile:
    id: str
    label: str
    default_voice: str
    instructions: str
    subject_prompt: str
    business_action_habits: str
    performance_persona: str | None = None
    item_prompt: str | None = None
    performance_prompt: str | None = None


class UnknownPersonaProfileError(ValueError):
    pass


_PROFILE_METADATA = {
    "default": ("Default", "Tina"),
}
PERSONA_PROFILE_IDS = tuple(_PROFILE_METADATA)
_PROFILE_RESOURCES = resources.files(__package__).joinpath("persona_profiles")


def _read_resource(name: str) -> str:
    value = _PROFILE_RESOURCES.joinpath(name).read_text(encoding="utf-8").strip()
    if not value:
        raise RuntimeError(f"packaged Persona Profile resource is empty: {name}")
    return value


def _action_habits_for_profile(profile_id: str) -> str:
    """Read package-owned persona action habits from the reviewed resource."""

    legacy = _read_resource(f"{profile_id}_subject.md")
    if PERSONA_ACTION_HABITS_HEADING not in legacy:
        raise RuntimeError(f"Persona Profile subject resource has no action habits: {profile_id}")
    return legacy.split(PERSONA_ACTION_HABITS_HEADING, 1)[1].strip().split("\n\n", 1)[0].strip()


def load_persona_profile(
    profile_id: str,
    *,
    camera_vision: bool = True,
) -> PersonaProfile:
    try:
        label, default_voice = _PROFILE_METADATA[profile_id]
    except KeyError as exc:
        raise UnknownPersonaProfileError(f"unknown Persona Profile: {profile_id!r}") from exc
    business_action_habits = _action_habits_for_profile(profile_id)
    performance_resource = f"{profile_id}_performance.md"
    item_resource = f"{profile_id}_item.md"
    performance_core_resource = f"{profile_id}_performance_core.md"
    return PersonaProfile(
        id=profile_id,
        label=label,
        default_voice=default_voice,
        instructions=apply_camera_vision(
            _read_resource(f"{profile_id}.md"), camera_vision=camera_vision
        ),
        subject_prompt=compose_persona_subject_prompt(business_action_habits),
        business_action_habits=business_action_habits,
        performance_persona=(
            _read_resource(performance_resource)
            if _PROFILE_RESOURCES.joinpath(performance_resource).is_file()
            else None
        ),
        item_prompt=(
            _read_resource(item_resource)
            if _PROFILE_RESOURCES.joinpath(item_resource).is_file()
            else None
        ),
        performance_prompt=(
            _read_resource(performance_core_resource)
            if _PROFILE_RESOURCES.joinpath(performance_core_resource).is_file()
            else None
        ),
    )


def persona_profile_catalog() -> tuple[PersonaProfile, ...]:
    return tuple(load_persona_profile(profile_id) for profile_id in PERSONA_PROFILE_IDS)


def resolve_profile_subject_prompt(
    profile: PersonaProfile,
    injected_habits: str | None,
) -> PersonaSubjectResolution:
    """Resolve a package-owned default or validated action-habits injection."""

    if injected_habits is None:
        return PersonaSubjectResolution(
            subject_prompt=profile.subject_prompt,
            habits=profile.business_action_habits,
            source=PERSONA_SOURCE_BUSINESS_DEFAULT,
        )

    resolution = resolve_persona_subject_prompt(
        injected_habits=injected_habits,
        business_default_habits=profile.business_action_habits,
    )
    if resolution.source != PERSONA_SOURCE_BUSINESS_DEFAULT:
        return resolution
    return PersonaSubjectResolution(
        subject_prompt=profile.subject_prompt,
        habits=profile.business_action_habits,
        source=resolution.source,
        rejected_reason=resolution.rejected_reason,
    )


def build_persona_context(baseline: Mapping[str, str], subject: str) -> str:
    blocks = []
    environment = baseline.get("Environment", "").strip()
    if environment:
        blocks.append(
            "## Your physical scene (environment)\n"
            "You are really in this scene right now, and everything described here genuinely "
            "exists around you and is within your reach:\n"
            f"{environment}\n"
            "Treat every object named in this scene as real and available. When the user asks "
            "you to interact with something present here, agree directly and act as if you are "
            "doing it now. Never say you are pretending or imagining it."
        )
    subject = subject.strip()
    if subject:
        blocks.append(
            "## Your appearance (background reference)\n"
            "The following describes how you currently look on screen. Do not bring it up on "
            "your own or read it word-for-word. If the user asks about your appearance, answer "
            "naturally in your own words based on this description:\n"
            f"{subject}"
        )
    return "\n\n".join(blocks)
