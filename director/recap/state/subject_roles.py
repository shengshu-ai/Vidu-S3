"""Carry explicit Subject roles through existing plain-text scene transformations."""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping
from typing import TypeVar

_MARKER = re.compile(r"\(\d+\)\s*(?:\(([A-Z])\)\s*)?")
_SENTENCE = re.compile(r"(?<=[.!?。！？])\s+")
_Value = TypeVar("_Value")


def _markers(subject: str) -> list[re.Match[str]]:
    markers = [
        marker
        for marker in _MARKER.finditer(subject)
        if marker.group(1) is not None
        or not (
            subject[max(0, marker.start() - 1) : marker.start()] in {'"', "'", "“", "‘"}
            or subject[marker.end() : marker.end() + 1] in {'"', "'", "”", "’"}
        )
    ]
    if markers and (markers[0].start() == 0 or any(m.group(1) for m in markers)):
        return markers
    return []


def _segments_from_markers(
    subject: str, markers: list[re.Match[str]]
) -> list[tuple[str | None, str]]:
    """Segments of one Subject text for an already-parsed marker list."""

    if not markers:
        return [(None, subject)] if subject else []
    spans = []
    prefix = subject[: markers[0].start()].strip()
    if prefix:
        spans.append((None, prefix))
    for index, marker in enumerate(markers):
        end = markers[index + 1].start() if index + 1 < len(markers) else len(subject)
        text = subject[marker.end() : end].strip()
        if text:
            kind = marker.group(1)
            spans.append((kind if kind in {"S", "D", "M", "H"} else None, text))
    return spans


def subject_role_segments(subject: str) -> list[tuple[str | None, str]]:
    """Parse Subject text into `(role, text)` segments using the S/D/M/H marker grammar, leaving
    unmarked spans with an empty role."""
    return _segments_from_markers(subject, _markers(subject))


def _clean_from_markers(subject: str, markers: list[re.Match[str]]) -> str:
    """Strip markers using an already-parsed marker list."""

    if not markers:
        return subject
    return " ".join(text for _, text in _segments_from_markers(subject, markers))


def clean_subject_roles(subject: str) -> str:
    return _clean_from_markers(subject, _markers(subject))


def _comparison_text(text: str) -> str:
    return " ".join(text.split()).strip(" .!?。！？")


def retain_subject_roles(source: str, current: str) -> str:
    """Transfer source S/D/M/H role markers only to exact surviving sentences or retained clause
    prefixes in transformed Subject text."""
    return _retain_from_markers(source, current, _markers(source))


def _retain_from_markers(source: str, current: str, markers: list[re.Match[str]]) -> str:
    """Retain role markers using an already-parsed source marker list."""

    if not markers:
        return current
    numbers = [re.match(r"\((\d+)\)", marker.group()).group(1) for marker in markers]
    if (
        " ".join(current.split()) == " ".join(_clean_from_markers(source, markers).split())
        and markers[0].start() == 0
        and len(numbers) == len(set(numbers))
        and all(marker.group(1) in {None, "S", "D", "M", "H"} for marker in markers)
    ):
        return source
    evidence = [
        (kind, _comparison_text(text))
        for kind, text in _segments_from_markers(source, markers)
    ]
    result = []
    for sentence in _SENTENCE.split(_clean_from_markers(current, _markers(current))):
        sentence = sentence.strip()
        if not sentence:
            continue
        comparison = _comparison_text(sentence)
        kinds = {
            kind
            for kind, text in evidence
            if comparison and re.search(r"(?<!\w)" + re.escape(comparison) + r"(?!\w)", text)
        }
        kind = next(iter(kinds)) if len(kinds) == 1 else None
        tag = f"({kind})" if kind else ""
        result.append(f"({len(result) + 1}){tag} {sentence}")
    return " ".join(result)


def transform_subject_roles(subject: str, transform: Callable[[str], str]) -> str:
    return retain_subject_roles(subject, transform(clean_subject_roles(subject)))


def transform_prompt_subject_roles(
    prompt: Mapping[str, _Value],
    transform: Callable[[dict[str, _Value]], Mapping[str, _Value]],
) -> dict[str, _Value]:
    """Keep a prompt transformation's field edits and surviving Subject roles."""
    plain = dict(prompt)
    subject = plain.get("Subject")
    markers = _markers(subject) if isinstance(subject, str) else []
    if not markers:
        return dict(transform(plain))
    plain["Subject"] = _clean_from_markers(subject, markers)  # type: ignore[assignment]
    result = dict(transform(plain))
    current = result.get("Subject")
    if isinstance(current, str):
        result["Subject"] = _retain_from_markers(subject, current, markers)  # type: ignore
    return result
