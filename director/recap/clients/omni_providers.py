"""Define Omni provider capabilities regarding frame inspection, prompt retention, and session
mutability to shape persona prompts."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class OmniProviderCapabilities:
    """The provider traits that change what we put in front of the model."""

    camera_frames_reach_model: bool
    """Whether ``send_image`` is looked at rather than accepted and dropped.
    Only when it is may the persona promise the character a camera view.
    Frames still reach Recap and the VLM either way."""


    instructions_append_only: bool
    """Whether a live session can only be appended to, never rewritten. Such a
    provider needs visual state pushed as it changes, because there is no
    later chance to restate it, and cannot be asked for a farewell line on the
    way out because the app cannot trigger the reply that would carry it."""


_DEFAULT = OmniProviderCapabilities(
    camera_frames_reach_model=False,
    instructions_append_only=False,
)

_CAPABILITIES: dict[str, OmniProviderCapabilities] = {
    "qwen": OmniProviderCapabilities(
        camera_frames_reach_model=True,
        instructions_append_only=False,
    ),
}

OMNI_PROVIDER_IDS = tuple(_CAPABILITIES)


def provider_capabilities(provider: str) -> OmniProviderCapabilities:
    """Return capability traits for ``provider``, defaulting unknown providers to non-visual and
    rewritable."""

    return _CAPABILITIES.get(provider, _DEFAULT)


__all__ = [
    "OMNI_PROVIDER_IDS",
    "OmniProviderCapabilities",
    "provider_capabilities",
]
