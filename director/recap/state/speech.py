"""Edit confirmed local mouth-state grammar spans independently of providers, markers, and audio clocks
while preserving all other prose."""

from __future__ import annotations

import re
from enum import Enum


class SpeechPromptPhase(str, Enum):
    """The explicit mouth state serialized into a video prompt."""

    SPEAKING = "speaking"
    IDLE = "idle"


_ANATOMY = r"(?:lips?|mouth|jaw)(?:\s+and\s+(?:lips?|mouth|jaw))*"
_OWNER = r"(?:(?:her|his|their|its|the)\s+)?"
_DEGREE = r"(?:(?:slightly|softly|gently|firmly|tightly|briefly|naturally|widely|fully)\s+)*"
_OPEN = (
    r"(?:open(?:s|ed|ing)?|part(?:s|ed|ing)?|drop(?:s|ped|ping)?|"
    r"articulat(?:e|es|ed|ing)|mov(?:e|es|ed|ing))"
)
_CLOSED = (
    r"(?:close(?:s|d|ing)?|shut|press(?:es|ed|ing)?\s+(?:together|shut)|"
    r"rest(?:s|ing)?\s+(?:gently\s+)?together)"
)
_STATE = rf"(?:{_OPEN}|{_CLOSED})"
_POST_STATE = re.compile(
    rf"\b(?P<noun>{_OWNER}{_ANATOMY})\s+"
    rf"(?P<predicate>(?:(?:is|are|remain(?:s)?|stay(?:s)?)\s+)?{_DEGREE}"
    rf"(?P<state>{_STATE})(?:\s+and\s+{_DEGREE}{_STATE})*)\b",
    re.I,
)
_PRE_STATE = re.compile(
    rf"\b(?P<modifier>{_DEGREE}(?P<state>open|opened|parted|closed|shut))"
    r"(?P<join>[-\s]+)(?P<noun>lips?|mouth|jaw)\b",
    re.I,
)
_OPEN_STATE = re.compile(rf"\b{_OPEN}\b", re.I)
_DESTINATION = re.compile(r"\b(?:to|toward|towards|against|near|at)\s*$", re.I)
_FUNCTION_WORDS = frozenset(
    "a an the her his their its with and while as has have shows features of to at near".split()
)
_PHASE_WORDS = frozenset(
    "her his their its the she he they it subject character presenter mouth mouths lip lips jaw "
    "and make makes compact natural naturally speaking speech movements movement moves move "
    "addresses address camera as while during settle settles briefly between phrases "
    "preserve preserves contour shown in reference frame including any visible smile "
    "remaining remain remains still without articulation gently closed open opens closes "
    "continuously speaks speak "
    "talks talk is are into resting together softly".split()
)
_PHASE_LEAD = re.compile(
    rf"^(?:(?:(?:while|during)\s+speaking,\s*)?{_OWNER}{_ANATOMY}\b|"
    r"(?:the\s+(?:subject|character|presenter)|she|he|they|it)\s+"
    r"(?:speaks?|talks?)\b)",
    re.I,
)
_PHASE_EVIDENCE = re.compile(r"\b(?:speaking|speech|articulation|speaks?|talks?)\b", re.I)
_STATE_SUFFIX = re.compile(
    r"(?:\s+(?:naturally|widely|softly|gently|slightly|continuously)|"
    r"\s+(?:throughout|during|for)\s+(?:(?:the|this|whole|entire)\s+)*"
    r"(?:segment|clip|video)|"
    r"\s+(?:while|as)\s+(?:(?:she|he|they|it)\s+)?"
    r"(?:speaks?|talks?|speaking|talking)(?:\s+(?:naturally|continuously))?|"
    r"\s+in\s+(?:surprise|shock|astonishment|excitement))\b",
    re.I,
)
_SENTENCE = re.compile(r"(?<=[.!?。！？])(?!\d)\s*")
_CORNERS = re.compile(
    r"\bmouth corners?\b|\b(?:corners?|edges?)\s+of\s+(?:her\s+|his\s+|the\s+)?mouth\b", re.I
)


def _plain_phase_sentence(text: str) -> bool:
    return bool(
        _PHASE_LEAD.search(text)
        and _PHASE_EVIDENCE.search(text)
        and set(re.findall(r"[a-z]+", text.casefold())) <= _PHASE_WORDS
    )


def _has_description_before(text: str, start: int) -> bool:
    prefix = re.split(r"[,;.!?，；。！？]", text[:start])[-1]
    words = re.findall(r"[\w-]+", prefix.casefold())
    return bool(words and words[-1] not in _FUNCTION_WORDS)


def _standalone_start(text: str, start: int) -> int:
    """Include only a now-orphaned connector/determiner, not its preceding fact."""

    match = re.search(r"(?:\s+|^)(?:(?:and|with|while|as)\s+)?(?:a\s+|an\s+)?$", text[:start], re.I)
    return match.start() if match else start


def _apply_edits(text: str, edits: list[tuple[int, int]]) -> str:
    result = text
    for start, end in sorted(edits, reverse=True):
        result = result[:start] + result[end:]
    result = re.sub(r"[,;，；]\s*(?=[,;.!?，；。！？]|$)", "", result)
    result = re.sub(r"(^|[.!?。！？]\s*)[,;，；]\s*", r"\1", result)
    result = re.sub(r"\s+([,;.!?，；。！？])", r"\1", result)
    result = re.sub(r"\s+", " ", result).strip(" ,;，；")
    if any(start == 0 for start, _end in edits):
        result = re.sub(r"^(?:and|while|as|then)\s+", "", result, flags=re.I)
    return result if result.strip(" .!?。！？") else ""


def strip_mouth_state(
    value: str,
    *,
    preserve_expression: bool = False,
    preserve_corners: bool = True,
    remove_phase_only: bool = False,
) -> str:
    """Remove confirmed local mouth-state spans while retaining unknown syntax, lip appearance noun
    phrases, and non-clock modifiers on closed-mouth smiles in neutral mode."""

    retained = []
    changed = False
    for sentence in _SENTENCE.split(value.strip()):
        if not sentence:
            continue
        if remove_phase_only and _plain_phase_sentence(sentence):
            changed = True
            continue
        edits = []
        for match in _POST_STATE.finditer(sentence):
            if preserve_expression and not _OPEN_STATE.search(match.group("predicate")):
                continue
            noun_start, noun_end = match.span("noun")
            prefix = sentence[:noun_start]
            end = match.end()
            while suffix := _STATE_SUFFIX.match(sentence, end):
                end = suffix.end()
            if _has_description_before(sentence, noun_start) or _DESTINATION.search(prefix):
                edits.append((noun_end, end))
            else:
                start = _standalone_start(sentence, noun_start)
                edits.append((start, end))
        for match in _PRE_STATE.finditer(sentence):
            if preserve_expression and not _OPEN_STATE.search(match.group("state")):
                continue
            if any(start < match.end() and end > match.start() for start, end in edits):
                continue
            if re.match(r"\s+(?:smile|smirk|grin)\b", sentence[match.end() :], re.I):
                start = match.start()
                comma = re.search(r",\s*$", sentence[:start])
                edits.append((comma.start() if comma else start, match.end()))
            elif _has_description_before(sentence, match.start()):
                edits.append((match.start(), match.start("noun")))
            else:
                edits.append((_standalone_start(sentence, match.start()), match.end()))
        cleaned = _apply_edits(sentence, edits) if edits else sentence
        changed = changed or bool(edits)
        if not preserve_corners and _CORNERS.search(cleaned):
            parts = re.split(r"(,\s*|\s+and\s+)", cleaned, flags=re.I)
            kept = []
            separator = ""
            for part in parts:
                if re.fullmatch(r",\s*|\s+and\s+", part, re.I):
                    separator = part
                elif _CORNERS.search(part):
                    separator = ""
                elif part.strip():
                    kept.extend(([separator] if kept else []) + [part])
                    separator = ""
            cleaned = "".join(kept).strip(" ,;，；")
            changed = True
        if cleaned:
            retained.append(cleaned)
    return " ".join(retained) if changed else value
