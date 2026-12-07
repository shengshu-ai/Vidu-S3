"""Validate baseline video prompt documents and assemble per-turn prompt outputs without interpreting
model, network, or Subject state semantics."""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any
from typing import Literal


PromptAuthority = Literal[
    "reference",
    "recap",
    "lifecycle",
    "speech-phase",
    "provided",
]
PROMPT_AUTHORITY_PRIORITY: dict[PromptAuthority, int] = {
    "speech-phase": 1,
    "lifecycle": 2,
    "recap": 3,
    "provided": 4,
    "reference": 5,
}


PROMPT_FIELD_ORDER = (
    "Style",
    "Additional Information",
    "Subject",
    "Item",
    "Emotion",
    "Performance",
    "Previous Action",
    "Environment",
    "Camera Language",
    "Lighting",
    "Overlays",
)
PER_TURN_FIELDS = ("Item", "Emotion", "Performance", "Previous Action")
OPTIONAL_BASELINE_FIELDS = ("Overlays",)
BASELINE_FIELDS = tuple(
    name for name in PROMPT_FIELD_ORDER if name not in (*PER_TURN_FIELDS, *OPTIONAL_BASELINE_FIELDS)
)


def ordered_prompt(prompt: Mapping[str, object]) -> dict[str, str]:
    """Return known prompt fields in contract order, stripped, dropping blank values."""
    return {
        field: str(prompt[field]).strip()
        for field in PROMPT_FIELD_ORDER
        if field in prompt and str(prompt[field]).strip()
    }


class InvalidBaselineError(ValueError):
    """The baseline violates the contract: a missing field, a non-object JSON value, or an invalid Subject."""


def _decode_baseline_json(text):
    """Decode plain JSON, or JSON text that has been escaped one extra layer."""
    try:
        decoded = json.loads(text)
        if isinstance(decoded, str) and decoded.lstrip().startswith("{"):
            return json.loads(decoded)
        return decoded
    except json.JSONDecodeError as first_error:
        try:
            unescaped = json.loads(f'"{text}"')
            return json.loads(unescaped)
        except (json.JSONDecodeError, TypeError):
            raise first_error from None


def coerce_baseline_mapping(raw_baseline):
    """Parse a baseline-like input into a mapping without enforcing field completeness."""
    value = raw_baseline
    if isinstance(value, (bytes, bytearray)):
        value = bytes(value).decode("utf-8")
    if isinstance(value, str):
        text = value.strip()
        if not text:
            raise InvalidBaselineError("Baseline cannot be empty.")
        try:
            value = _decode_baseline_json(text)
        except json.JSONDecodeError as exc:
            raise InvalidBaselineError("Baseline must be valid JSON.") from exc
    if not isinstance(value, Mapping):
        raise InvalidBaselineError("Baseline must be a mapping or JSON object.")
    return value


def extract_baseline_subject(raw_baseline):
    """Extract the raw ``Subject`` field unmodified from a baseline mapping, JSON string, or singly
    escaped JSON string."""
    value = coerce_baseline_mapping(raw_baseline)
    if "Subject" not in value:
        raise InvalidBaselineError("Baseline JSON is missing the 'Subject' field.")

    subject = value["Subject"]
    if not isinstance(subject, str) or not subject.strip():
        raise InvalidBaselineError("Baseline Subject must be a non-empty string.")
    return subject


def extract_baseline_environment(raw_baseline):
    """Extract the Environment field from a caller baseline, or None when it is absent."""
    try:
        value = coerce_baseline_mapping(raw_baseline)
    except InvalidBaselineError:
        return None
    env = value.get("Environment")
    if not isinstance(env, str) or not env.strip():
        return None
    return env


def normalize_baseline(raw_baseline: Mapping[str, Any] | str | bytes) -> dict[str, str]:
    """Normalize the six legacy fields and any supplied non-empty optional visual facts from a
    baseline. Requires a non-empty ``Subject`` field, defaulting missing legacy fields to empty
    strings with a warning and discarding per-turn or unknown fields."""
    import logging

    logger = logging.getLogger(__name__)

    value = coerce_baseline_mapping(raw_baseline)

    if "Subject" not in value or not str(value.get("Subject", "")).strip():
        raise InvalidBaselineError("Baseline is missing required field: Subject")

    missing = [name for name in BASELINE_FIELDS if name not in value and name != "Subject"]
    if missing:
        logger.warning(
            "Baseline is missing optional fields (defaulting to empty): %s",
            ", ".join(missing),
        )

    normalized = {name: str(value[name]) if name in value else "" for name in BASELINE_FIELDS}
    for name in OPTIONAL_BASELINE_FIELDS:
        if name in value:
            text = value[name]
            if not isinstance(text, str) or not text.strip():
                raise InvalidBaselineError(f"Baseline {name} must be non-empty text when supplied")
            normalized[name] = text
    return normalized


def compose_video_prompt(
    baseline: Mapping[str, str],
    subject: str,
    *,
    item: str = "",
    emotion: str = "",
    performance: str = "",
) -> dict[str, str]:
    """Merge the current turn's ``Subject`` and three per-turn fields onto the baseline to produce a
    complete video prompt document."""
    from ..engine import clean_marked_subject

    subject = clean_marked_subject(subject).strip()
    if not subject:
        raise ValueError("Subject cannot be empty")
    values = {
        **baseline,
        "Subject": subject,
        "Item": item.strip(),
        "Emotion": emotion.strip(),
        "Performance": performance.strip(),
    }
    return {
        name: values[name]
        for name in PROMPT_FIELD_ORDER
        if name in values and (name not in PER_TURN_FIELDS or values[name])
    }
