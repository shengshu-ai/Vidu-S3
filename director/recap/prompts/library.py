"""Built-in prompt resources and message composition for recap."""

from __future__ import annotations

import re
import tomllib
from dataclasses import dataclass
from importlib import resources
from typing import Literal

from ..reference.fusion_images import encode_data_url, image_format_content_type

_PROMPT_ASSETS = resources.files(__package__).joinpath("prompt_assets")
_CORE_SYSTEM_SUBJECT_ONLY_RESOURCE = "core_system_subject_only.md"
_CORE_SYSTEM_PERFORMANCE_RESOURCE = "core_system_performance.md"
_CORE_SYSTEM_EMOTION_RESOURCE = "core_system_emotion.md"
_CORE_SYSTEM_ITEM_RESOURCE = "core_system_item.md"
_BASELINE_SUBJECT_ENVIRONMENT_RESOURCE = "baseline_subject_environment.md"
_BASELINE_STYLE_LIGHTING_RESOURCE = "baseline_style_lighting.md"
DEFAULT_BASELINE_CAMERA_LANGUAGE = (
    "The locked-off medium shot holds at eye level, with the frontal subject centered "
    "and balanced in frame; the camera remains static with no cuts."
)
_BASELINE_CAMERA_FRAMING = re.compile(
    r"\b(?:close-up|medium(?:\s+(?:close-up|full))?|full|wide)"
    r"(?:\s+(?:shot|framing))?\b",
    re.IGNORECASE,
)
_BASELINE_CAMERA_STATIC = re.compile(
    r"\b(?:locked[- ]off|static)\b",
    re.IGNORECASE,
)
_BASELINE_CAMERA_NO_CUTS = re.compile(r"\bno cuts?\b", re.IGNORECASE)

SUBJECT_IMAGE_CONTEXT = """\
[IMAGE CONTEXT]
Use the attached image only to ground the character's current pose and position. Actions and held
objects come from the Subject rules: retain actions only under those rules, and treat Previous
Holding Subject as the sole authority for held-object continuity, possession included. When a
retained action requires a pose transition, begin from the visible pose and keep that transition
continuous and natural."""

PERFORMANCE_IMAGE_CONTEXT = """\
[IMAGE CONTEXT]
Use the attached image only to ground the starting pose and position for actions selected under the Performance rules; actions come from those rules alone. Expand only body-action (D) sentences retained in Subject. When only an expression or conversation remains, output exactly (none) regardless of the image. For a retained action, describe any transition needed from the visible pose."""

def _load_prompt_resource(name):
    return _PROMPT_ASSETS.joinpath(name).read_text(encoding="utf-8").strip()


def _load_prompt_sections(name):
    """Parse one bundled TOML prompt resource on each call, so edits take effect immediately."""

    return tomllib.loads(_PROMPT_ASSETS.joinpath(name).read_text(encoding="utf-8"))


def _collapse_prompt_paragraphs(text):
    paragraphs = str(text or "").strip().split("\n\n")
    return "\n\n".join(
        " ".join(line.strip() for line in paragraph.splitlines()) for paragraph in paragraphs
    )


def _stage_messages(system_prompt, user_message, *, image=None, image_context=""):
    if not image:
        user_content = user_message
    else:
        # The caller forwards the image exactly as it was uploaded, so the MIME
        # type has to come from the bytes rather than an assumed JPEG frame.
        content_type = image_format_content_type(image)
        user_content = [
            {
                "type": "image_url",
                "image_url": {"url": encode_data_url(image, content_type)},
            },
            {
                "type": "text",
                "text": f"{user_message}\n\n{image_context}",
            },
        ]
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_content},
    ]


def build_subject_messages(system_prompt, user_message, *, image=None):
    """Build Subject messages with an optional current Vidu frame."""
    return _stage_messages(
        system_prompt,
        user_message,
        image=image,
        image_context=SUBJECT_IMAGE_CONTEXT,
    )


def build_performance_messages(system_prompt, user_message, *, image=None):
    """Build Performance messages with an optional current Vidu frame."""
    return _stage_messages(
        system_prompt,
        user_message,
        image=image,
        image_context=PERFORMANCE_IMAGE_CONTEXT,
    )


def load_core_subject_only_prompt():
    """Load the concise Subject-only prompt used before the detail stages."""
    return _load_prompt_resource(_CORE_SYSTEM_SUBJECT_ONLY_RESOURCE)


def load_baseline_subject_environment_prompt():
    """Load the phase-neutral baseline Subject and Environment generator prompt."""
    return _load_prompt_resource(_BASELINE_SUBJECT_ENVIRONMENT_RESOURCE)


def load_baseline_style_lighting_prompt():
    """Load the baseline Style, Camera Language, and Lighting generator prompt."""
    return _load_prompt_resource(_BASELINE_STYLE_LIGHTING_RESOURCE)


def strip_prompt_field_label(value: object, field_name: str) -> str:
    """Remove a model-echoed field label from the start of a prompt value."""
    text = str(value or "").strip()
    label = re.escape(field_name).replace(r"\ ", r"\s+")
    if field_name.casefold() == "style":
        label = rf"{label}(?:\s+and\s+Tone)?"
    prefix = re.compile(
        rf"^(?:#+\s*)?(?:\*\*)?{label}(?:\*\*)?(?:\s*:\s*|\s*\n+\s*)",
        re.IGNORECASE,
    )
    while prefix.match(text):
        text = prefix.sub("", text, count=1).lstrip()
    return text


def normalize_baseline_camera_language(value: object) -> str:
    """Return a complete static-camera baseline sentence or the safe rich fallback."""
    camera = strip_prompt_field_label(value, "Camera Language")
    if (
        _BASELINE_CAMERA_FRAMING.search(camera)
        and _BASELINE_CAMERA_STATIC.search(camera)
        and _BASELINE_CAMERA_NO_CUTS.search(camera)
    ):
        return camera
    return DEFAULT_BASELINE_CAMERA_LANGUAGE


PERSONA_ACTION_HABITS_HEADING = "#### Character action habits"
PERSONA_SOURCE_INJECTED = "injected"
PERSONA_SOURCE_BUSINESS_DEFAULT = "business-default"
PERSONA_SOURCE_PACKAGE_DEFAULT = "package-default"
PersonaSubjectSource = Literal["injected", "business-default", "package-default"]

_PERSONA_HABITS_GUARD = (
    "Use these habits only to style an action or emotion the user explicitly requests; "
    "ordinary conversation retains its no-motion output."
)
_PERSONA_HABITS_MAX_LENGTH = 50_000
_PERSONA_HABITS_FORBIDDEN_MARKERS = (
    PERSONA_ACTION_HABITS_HEADING,
    "=== TOP-PRIORITY CONSTRAINTS",
    "## Held-item output contract",
)

DEFAULT_ACTION_HEADING = "## Standing default action"
_SUBJECT_DEFAULT_ACTION_PERMISSION = (
    "Exception to the no-unsolicited-motion rule: on a conversation-only turn, you may add "
    "at most one short, small, natural body action from the standing rule below. Keep every "
    "other retained sentence in the current input verbatim, and keep the final holding (H) "
    "sentence last."
)
PERSONA_DEFAULT_ACTION_MAX_LENGTH = 20_000
_SUBJECT_DEFAULT_ACTION_PERFORMANCE_PERMISSION = (
    "One exception to the authorization rule: a standing default action authorized by the "
    "Subject prompt in the current turn's input. When Subject retains only one small body "
    "action and User Speech is conversation-only, expand only that action at small "
    "amplitude. The output remains `(none)` when Subject retains only expression and "
    "holding-state sentences, when User Speech names any other action, or when filtering "
    "removes every requested action."
)
_PERSONA_DEFAULT_ACTION_FORBIDDEN_MARKERS = (
    PERSONA_ACTION_HABITS_HEADING,
    DEFAULT_ACTION_HEADING,
    "=== TOP-PRIORITY CONSTRAINTS",
    "## Held-item output contract",
)


@dataclass(frozen=True)
class PersonaSubjectResolution:
    subject_prompt: str
    habits: str
    source: PersonaSubjectSource
    rejected_reason: str | None = None


def _append_section(core: str, section: str) -> str:
    return f"{core.rstrip()}\n\n{section.strip()}"


def load_package_default_action_habits() -> str:
    """The package Subject core ships no action habits; the default is empty."""

    return ""


def _validate_fragment(value, *, label, max_length, markers) -> str | None:
    if not isinstance(value, str):
        return f"{label} must be text"
    text = value.strip()
    if not text:
        return f"{label} cannot be blank"
    if len(text) > max_length:
        return f"{label} exceeds {max_length} characters"
    marker = next((item for item in markers if item in text), None)
    if marker is not None:
        return f"{label} contains package-owned Subject rule marker {marker!r}"
    return None


def validate_persona_default_action(value: object) -> str | None:
    """Return a structural rejection reason for a standing default-action rule."""

    return _validate_fragment(
        value,
        label="persona default action",
        max_length=PERSONA_DEFAULT_ACTION_MAX_LENGTH,
        markers=_PERSONA_DEFAULT_ACTION_FORBIDDEN_MARKERS,
    )


def compose_persona_default_action_prompt(value: str, base: str | None = None) -> str:
    """Append a bounded standing default action to a Subject core prompt, or return the base prompt
    unchanged if no rule is configured."""

    core = load_core_subject_only_prompt() if base is None else str(base)
    text = (value or "").strip()
    if not text:
        return core
    return _append_section(
        core, f"{DEFAULT_ACTION_HEADING}\n\n{_SUBJECT_DEFAULT_ACTION_PERMISSION}\n\n{text}"
    )


def compose_persona_default_action_performance_prompt(value: str, base: str | None = None) -> str:
    """Let Performance expand the one action a standing default action authorised."""

    core = load_core_performance_prompt() if base is None else str(base)
    if not (value or "").strip():
        return core
    return _append_section(
        core, f"{DEFAULT_ACTION_HEADING}\n\n{_SUBJECT_DEFAULT_ACTION_PERFORMANCE_PERMISSION}"
    )


def validate_persona_action_habits(habits: str) -> str | None:
    """Return a structural rejection reason, without judging persona semantics."""

    return _validate_fragment(
        habits,
        label="persona action habits",
        max_length=_PERSONA_HABITS_MAX_LENGTH,
        markers=_PERSONA_HABITS_FORBIDDEN_MARKERS,
    )


def resolve_persona_subject_prompt(
    *,
    injected_habits: str | None = None,
    business_default_habits: str | None = None,
) -> PersonaSubjectResolution:
    """Resolve injected → business fallback → package default (no habits)."""

    if injected_habits is None:
        return PersonaSubjectResolution(
            subject_prompt=load_core_subject_only_prompt(),
            habits="",
            source=PERSONA_SOURCE_PACKAGE_DEFAULT,
        )
    rejected_reason = validate_persona_action_habits(injected_habits)
    if rejected_reason is None:
        habits = injected_habits.strip()
        return PersonaSubjectResolution(
            subject_prompt=compose_persona_subject_prompt(habits),
            habits=habits,
            source=PERSONA_SOURCE_INJECTED,
        )
    if business_default_habits is not None:
        business_reason = validate_persona_action_habits(business_default_habits)
        if business_reason is None:
            habits = business_default_habits.strip()
            return PersonaSubjectResolution(
                subject_prompt=compose_persona_subject_prompt(habits),
                habits=habits,
                source=PERSONA_SOURCE_BUSINESS_DEFAULT,
                rejected_reason=rejected_reason,
            )
        rejected_reason = f"{rejected_reason}; business default rejected: {business_reason}"
    return PersonaSubjectResolution(
        subject_prompt=load_core_subject_only_prompt(),
        habits="",
        source=PERSONA_SOURCE_PACKAGE_DEFAULT,
        rejected_reason=rejected_reason,
    )


def compose_persona_subject_prompt(action_habits):
    """Append persona action habits to the Subject core prompt to style explicitly requested user
    actions, returning the core unchanged if habits are empty."""

    core = load_core_subject_only_prompt()
    habits = (action_habits or "").strip()
    if not habits:
        return core
    return _append_section(
        core, f"{PERSONA_ACTION_HABITS_HEADING}\n\n{habits}\n\n{_PERSONA_HABITS_GUARD}"
    )


PERSONA_PERFORMANCE_HEADING = "## Character motion persona"

_PERSONA_PERFORMANCE_GUARD = (
    "Use this persona only to shape how actions already retained under the rules above are "
    "performed—tempo, rhythm, fluidity, posture, and manner—within the Output & Motion "
    "Style limits. The retained actions, their order and count, and every explicit side, "
    "count, amplitude, and tempo remain exactly as selected, and `(none)` remains `(none)`."
)
_PERSONA_PERFORMANCE_MAX_LENGTH = 50_000
_PERSONA_PERFORMANCE_FORBIDDEN_MARKERS = (
    PERSONA_PERFORMANCE_HEADING,
    "=== TOP-PRIORITY CONSTRAINTS",
    "## Action Selection",
    "## Output & Motion Style",
    "## Boundaries",
)


def validate_persona_performance(persona: object) -> str | None:
    """Return a structural rejection reason for a Performance persona fragment."""

    if not isinstance(persona, str):
        return "persona performance must be text"
    value = persona.strip()
    if not value:
        return "persona performance cannot be blank"
    if len(value) > _PERSONA_PERFORMANCE_MAX_LENGTH:
        return f"persona performance exceeds {_PERSONA_PERFORMANCE_MAX_LENGTH} characters"
    marker = next(
        (item for item in _PERSONA_PERFORMANCE_FORBIDDEN_MARKERS if item in value),
        None,
    )
    if marker is not None:
        return f"persona performance contains package-owned Performance rule marker {marker!r}"
    return None


def compose_persona_performance_prompt(core_prompt, persona=None):
    """Append a persona motion-manner fragment and guard sentence onto a Performance core prompt,
    returning the core unchanged when no persona is provided."""

    core = str(core_prompt or "").strip()
    if persona is None or not str(persona).strip():
        return core
    reason = validate_persona_performance(persona)
    if reason is not None:
        raise ValueError(reason)
    section = f"{PERSONA_PERFORMANCE_HEADING}\n\n{persona.strip()}\n\n{_PERSONA_PERFORMANCE_GUARD}"
    return _append_section(core, section)


def load_core_performance_prompt():
    """Load the focused performance (body kinematics) prompt."""
    return _load_prompt_resource(_CORE_SYSTEM_PERFORMANCE_RESOURCE)


def load_core_emotion_prompt():
    """Load the focused emotion (expression caption) prompt."""
    return _load_prompt_resource(_CORE_SYSTEM_EMOTION_RESOURCE)


def load_core_item_prompt():
    """Load the Subject-scoped physical-object detail prompt."""
    return _load_prompt_resource(_CORE_SYSTEM_ITEM_RESOURCE)


def load_default_performance_prompt():
    """Load the Performance prompt with the configured bundled policy."""
    return compose_system_prompt(load_core_performance_prompt())


def load_default_subject_only_prompt():
    """Load the subject-only stage prompt."""
    return compose_system_prompt(load_core_subject_only_prompt())


def compose_system_prompt(core_prompt):
    """Return the complete Recap stage system prompt, or ``override`` as-is when supplied."""

    return core_prompt.strip()


def resolve_recap_system_prompts(
    *,
    subject_prompt=None,
    performance_prompt=None,
    emotion_prompt=None,
    item_prompt=None,
    performance_persona=None,
):
    """Resolve the exact four system prompts used by :class:`RecapEngine`."""

    subject_core = (
        load_core_subject_only_prompt()
        if subject_prompt is None or not subject_prompt.strip()
        else subject_prompt.strip()
    )
    performance_core = compose_persona_performance_prompt(
        (
            load_core_performance_prompt()
            if performance_prompt is None or not performance_prompt.strip()
            else performance_prompt.strip()
        ),
        performance_persona,
    )
    return {
        "recap_subject_system": compose_system_prompt(subject_core),
        "recap_performance_system": compose_system_prompt(performance_core),
        "recap_emotion_system": (
            load_core_emotion_prompt()
            if emotion_prompt is None or not emotion_prompt.strip()
            else emotion_prompt.strip()
        ),
        "recap_item_system": (
            load_core_item_prompt()
            if item_prompt is None or not item_prompt.strip()
            else item_prompt.strip()
        ),
    }


_R2V_KINDS = {"object", "garment", "background"}
_R2V_STAGES = {"subject", "performance", "item"}


def load_r2v_vlm_system_prompt() -> str:
    """Load the invariant pixel-grounded R2V analysis contract."""

    return _load_prompt_resource("r2v_vlm_system.md")


def load_r2v_analysis_addendum() -> str:
    """Load the source-versus-target caption contract used by Vidu S3 RI2V captions."""

    return _load_prompt_resource("r2v_analysis.md")


def load_r2v_placement_system_prompt() -> str:
    """Load the unnamed held-object placement resolver contract."""

    return _load_prompt_resource("r2v_placement_system.md")


def load_r2v_stage_contract(
    kind: str,
    stage: str,
    *,
    transition: str = "direct",
) -> str:
    """Load one kind/stage Recap system-prompt addendum."""

    if kind not in _R2V_KINDS:
        raise ValueError(f"unsupported R2V reference kind: {kind!r}")
    if stage not in _R2V_STAGES:
        raise ValueError(f"unsupported R2V reference stage: {stage!r}")
    if kind == "background" and transition not in {"direct", "walk-through"}:
        raise ValueError(f"unsupported R2V transition: {transition!r}")
    kind_sections = _load_prompt_sections("r2v_stages.toml")[kind]
    if kind == "background":
        if stage == "item":
            return _collapse_prompt_paragraphs(kind_sections["item"])
        return _collapse_prompt_paragraphs(kind_sections[transition][stage])
    return _collapse_prompt_paragraphs(kind_sections[stage])
