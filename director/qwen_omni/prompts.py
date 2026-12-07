"""Bundled Qwen Omni prompt resources and instruction composition."""

from __future__ import annotations

from importlib import resources

from director.prompt_markers import apply_camera_vision

_PROMPT_ASSETS = resources.files(__package__).joinpath("prompt_assets")
_BASE_PROMPT_RESOURCE = "base_prompt.md"


def _load_prompt_resource(name: str) -> str:
    value = _PROMPT_ASSETS.joinpath(name).read_text(encoding="utf-8").strip()
    if not value:
        raise RuntimeError(f"packaged Qwen Omni prompt resource is empty: {name}")
    return value


def load_base_prompt(*, camera_vision: bool = True) -> str:
    """Load the bundled base instructions used without an external Persona Profile."""

    return apply_camera_vision(
        _load_prompt_resource(_BASE_PROMPT_RESOURCE), camera_vision=camera_vision
    )


def compose_instructions(
    external_instructions: str = "",
    policy_text: str = "",
) -> str:
    """Prepend optional policy text to the bundled base prompt or an overriding external Persona
    Profile."""

    base = external_instructions.strip() or load_base_prompt()
    policy = policy_text.strip()
    return "\n\n".join(part for part in (policy, base) if part)


def compose_omni_prompt_bundle(
    *,
    persona_instructions: str,
    persona_context: str = "",
    behavior_prompt: str = "",
    default_actions: str = "",
    system_override: str = "",
    policy_override: str = "",
) -> dict[str, str]:
    """Joins persona, persona_context, default_actions, and behavior_prompt into a bundle returning
    instructions, policy_text, and system_prompt."""

    persona = (system_override or persona_instructions).strip()
    policy_text = policy_override.strip()

    instructions = "\n\n".join(
        part.strip()
        for part in (persona, persona_context, default_actions, behavior_prompt)
        if part and part.strip()
    )
    system_prompt = compose_instructions(instructions, policy_text)

    return {
        "instructions": instructions,
        "policy_text": policy_text,
        "system_prompt": system_prompt,
    }
