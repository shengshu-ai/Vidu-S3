"""Package-owned visual-baseline input normalization."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Literal

from ..state.baseline_posture import posture_neutral_clothing
from ..engine import parse_marked, rebuild_marked
from ..state.speech import strip_mouth_state
from ..caption.document import InvalidBaselineError, normalize_baseline

BaselineSource = Literal["visual_baseline"]


@dataclass(frozen=True)
class BaselineInputResolution:
    """One phase-neutral visual baseline resolved from the visual-baseline input."""

    visual_baseline: dict[str, str]
    source: BaselineSource = "visual_baseline"


def normalize_visual_baseline(
    baseline: Mapping[str, Any] | str | bytes,
) -> dict[str, str]:
    """Normalize a visual baseline and strip authored mouth or speech-phase state so
    `encode_vidu_prompt` derives it at runtime."""

    normalized = normalize_baseline(baseline)
    normalized["Subject"] = _phase_neutral_subject(normalized["Subject"])
    normalized["Subject"] = posture_neutral_clothing(normalized["Subject"])
    return normalized


def normalize_baseline_input(
    *,
    visual_baseline: Mapping[str, Any] | str | bytes | None = None,
) -> BaselineInputResolution:
    """Normalize the required ``visual_baseline`` input."""

    if visual_baseline is None:
        raise InvalidBaselineError("visual_baseline is required")
    return BaselineInputResolution(
        visual_baseline=normalize_visual_baseline(visual_baseline),
    )


def _phase_neutral_subject(subject: str) -> str:
    segments, kinds = parse_marked(subject)
    if segments:
        retained = {}
        for number, text in segments.items():
            cleaned = strip_mouth_state(text, remove_phase_only=True)
            if cleaned:
                retained[number] = cleaned
        neutral = rebuild_marked(retained, kinds).strip()
    else:
        neutral = strip_mouth_state(subject, remove_phase_only=True)
    if not neutral:
        raise InvalidBaselineError(
            "visual_baseline Subject cannot consist only of mouth/speech-phase text"
        )
    return neutral


__all__ = [
    "BaselineInputResolution",
    "BaselineSource",
    "normalize_baseline_input",
    "normalize_visual_baseline",
]
