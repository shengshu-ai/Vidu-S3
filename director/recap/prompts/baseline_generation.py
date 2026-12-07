"""Package-owned planning and post-processing for visual baseline generation."""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any

from .library import normalize_baseline_camera_language, strip_prompt_field_label

BASELINE_SUBJECT_ENVIRONMENT_FIELDS = ("Subject", "Environment")
BASELINE_STYLE_LIGHTING_FIELDS = ("Style", "Camera Language", "Lighting")
BASELINE_GENERATION_MAX_TOKENS = 4096


@dataclass(frozen=True)
class BaselineGenerationSection:
    """One provider-independent image-to-baseline generation request."""

    provider: str
    model: str
    image: bytes
    content_type: str
    system_prompt: str
    fields: tuple[str, ...]
    enable_thinking: bool = False


@dataclass(frozen=True)
class VisualBaselineGeneration:
    """Validated result from both package-defined baseline sections."""

    provider: str
    model: str
    visual_baseline: Mapping[str, str]

    def as_dict(self) -> dict[str, Any]:
        return {
            "provider": self.provider,
            "model": self.model,
            "visual_baseline": dict(self.visual_baseline),
        }


BaselineSectionGenerator = Callable[
    [BaselineGenerationSection],
    Mapping[str, object],
]


def gemini_baseline_request_payload(
    section: BaselineGenerationSection,
    *,
    encoded_image: str,
) -> dict[str, Any]:
    """Build the model-facing Gemini request body for one baseline section."""

    schema = {
        "type": "object",
        "properties": {field: {"type": "string"} for field in section.fields},
        "required": list(section.fields),
        "propertyOrdering": list(section.fields),
    }
    generation_config: dict[str, Any] = {
        "responseMimeType": "application/json",
        "responseSchema": schema,
        "temperature": 0.7,
    }
    if not section.enable_thinking:
        generation_config["thinkingConfig"] = {"thinkingBudget": 0}
    return {
        "contents": [
            {
                "role": "user",
                "parts": [
                    {"text": section.system_prompt},
                    {
                        "inlineData": {
                            "mimeType": section.content_type,
                            "data": encoded_image,
                        }
                    },
                ],
            }
        ],
        "generationConfig": generation_config,
    }


def recap_baseline_messages(
    section: BaselineGenerationSection,
    *,
    image_data_url: str,
) -> list[dict[str, object]]:
    """Build the model-facing OpenAI-compatible messages for one section."""

    return [
        {"role": "system", "content": section.system_prompt},
        {
            "role": "user",
            "content": [
                {
                    "type": "image_url",
                    "image_url": {"url": image_data_url},
                }
            ],
        },
    ]


def parse_baseline_response(text: str) -> dict[str, Any]:
    """Extract the first JSON object from a model response."""

    stripped = str(text).strip()
    if stripped.startswith("```"):
        stripped = stripped.split("\n", 1)[-1]
        stripped = stripped.rsplit("```", 1)[0].strip()
    decoder = json.JSONDecoder()
    start = stripped.find("{")
    if start < 0:
        raise ValueError("baseline model did not return a JSON object")
    value, _end = decoder.raw_decode(stripped[start:])
    if not isinstance(value, dict):
        raise ValueError("baseline model response must be a JSON object")
    return value


def validate_baseline_section(
    value: Mapping[str, object],
    fields: Sequence[str],
) -> dict[str, str]:
    """Validate one section's non-empty fields and strip echoed labels."""

    normalized_fields = tuple(str(field) for field in fields)
    missing = [
        field
        for field in normalized_fields
        if not isinstance(value.get(field), str) or not str(value[field]).strip()
    ]
    if missing:
        raise ValueError(f"baseline response has missing or blank fields: {', '.join(missing)}")
    cleaned = {
        field: strip_prompt_field_label(str(value[field]), field) for field in normalized_fields
    }
    empty_after_cleanup = [field for field, text in cleaned.items() if not text]
    if empty_after_cleanup:
        raise ValueError(
            "baseline response has fields containing only their labels: "
            f"{', '.join(empty_after_cleanup)}"
        )
    if "Camera Language" in cleaned:
        cleaned["Camera Language"] = normalize_baseline_camera_language(cleaned["Camera Language"])
    return cleaned


def merge_visual_baseline_sections(
    subject_environment: Mapping[str, str],
    style_lighting: Mapping[str, str],
) -> dict[str, str]:
    """Merge the two validated sections into the canonical visual baseline."""

    visual = {
        "Style": style_lighting["Style"],
        "Additional Information": "None",
        "Subject": subject_environment["Subject"],
        "Environment": subject_environment["Environment"],
        "Camera Language": style_lighting["Camera Language"],
        "Lighting": style_lighting["Lighting"],
    }
    return visual


def generate_visual_baseline(
    *,
    provider: str,
    model: str,
    image: bytes,
    content_type: str,
    subject_environment_prompt: str,
    style_lighting_prompt: str,
    enable_thinking: bool,
    generate_section: BaselineSectionGenerator,
) -> VisualBaselineGeneration:
    """Generate the two baseline sections concurrently and merge them."""

    sections = (
        BaselineGenerationSection(
            provider=provider,
            model=model,
            image=image,
            content_type=content_type,
            system_prompt=subject_environment_prompt,
            fields=BASELINE_SUBJECT_ENVIRONMENT_FIELDS,
            enable_thinking=enable_thinking,
        ),
        BaselineGenerationSection(
            provider=provider,
            model=model,
            image=image,
            content_type=content_type,
            system_prompt=style_lighting_prompt,
            fields=BASELINE_STYLE_LIGHTING_FIELDS,
            enable_thinking=enable_thinking,
        ),
    )
    with ThreadPoolExecutor(max_workers=len(sections)) as executor:
        futures = [executor.submit(generate_section, section) for section in sections]
        generated = [future.result() for future in futures]
    subject = validate_baseline_section(generated[0], sections[0].fields)
    style = validate_baseline_section(generated[1], sections[1].fields)
    return VisualBaselineGeneration(
        provider=provider,
        model=model,
        visual_baseline=merge_visual_baseline_sections(subject, style),
    )


__all__ = [
    "BASELINE_GENERATION_MAX_TOKENS",
    "BASELINE_STYLE_LIGHTING_FIELDS",
    "BASELINE_SUBJECT_ENVIRONMENT_FIELDS",
    "BaselineGenerationSection",
    "BaselineSectionGenerator",
    "VisualBaselineGeneration",
    "gemini_baseline_request_payload",
    "generate_visual_baseline",
    "merge_visual_baseline_sections",
    "parse_baseline_response",
    "recap_baseline_messages",
    "validate_baseline_section",
]
