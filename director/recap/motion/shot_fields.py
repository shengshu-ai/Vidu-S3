"""Deterministic reconciliation of validated `ShotPlan`, scene fields, and committed held-item
snapshots without inferring new user intent."""

from __future__ import annotations

import re
from dataclasses import dataclass

from .camera import (
    ShotPlan,
    camera_environment,
)

_SENTENCE = re.compile(r"(?:\d+\.\d+|[^.!?。！？;；])+(?:[.!?。！？;；]+|$)")
_TIMING_PREFIX = re.compile(
    r"^\s*\d+(?:\.\d+)?\s*[-–—~～]\s*\d+(?:\.\d+)?\s*(?:s|sec(?:onds?)?)\s*[:：]?\s*",
    re.IGNORECASE,
)
_CAMERA_ITEM_SUFFIXES = r"bag|case|cover|glass|glasses|phone|rig|strap"
_CAMERA_ENTITY = (
    r"(?:(?:(?:the|a|an|one)\s+)?"
    r"(?:(?:camera|shot)(?!\s+(?:" + _CAMERA_ITEM_SUFFIXES + r")\b)|"
    r"framing|viewpoint|composition)\b)"
)
_CAMERA_MOTION = (
    r"(?:(?:(?:a|an|one|the)\s+)?"
    r"(?:(?:very\s+)?(?:slow|gentle|subtle|slight|smooth|gradual|steady|small|brief)\s+)*"
    r"(?:(?:camera|shot)\s+)?"
    r"(?:push(?:es|ed|ing)?[- ]?in|pull(?:s|ed|ing)?[- ]?back|"
    r"zoom(?:s|ed|ing)?(?:[- ]?(?:in|out))?|doll(?:y|ies|ied|ying)|"
    r"truck(?:s|ed|ing)?|orbit(?:s|ed|ing)?|pan(?:s|ned|ning)?|"
    r"tilt(?:s|ed|ing)?|crane(?:s|d|ing)?|refram(?:e|es|ed|ing))\b)"
)
_CAMERA_CLAIM = rf"(?:{_CAMERA_ENTITY}|{_CAMERA_MOTION})"
_CAMERA_CLAUSE_START = re.compile(
    rf"^(?:(?:then|and|while|as)\s+)?{_CAMERA_CLAIM}",
    re.IGNORECASE,
)
_CAMERA_TAIL_INTRO = re.compile(
    rf"(?:\s*,\s*(?={_CAMERA_CLAIM})|"
    rf"\s*(?:,\s*)?(?:while|as|and|but|then)\s+(?={_CAMERA_CLAIM})|"
    rf"\s*(?:,\s*)?(?:with|during|throughout|against|accompanied\s+by)\s+"
    rf"(?={_CAMERA_CLAIM}))",
    re.IGNORECASE,
)
_BODY_CONTINUATION = re.compile(
    r"(?:,\s*)?(?:while|as|and(?:\s+then)?|then|but)\s+(?=(?:she|he|they|her|his|their|the\s+(?:woman|man|character|person|subject|presenter|girl|boy|adult))\b)",
    re.IGNORECASE,
)
_HANDHELD_CAMERA_STATE = re.compile(
    r"\b(?:selfie\s+|phone\s+)?camera\b[^.!?;；]{0,100}(?:\b(?:held|holding|gripped|grasped|clutched|carried|secured|supported)\b[^.!?;；]{0,60}\b(?:hand|arm|wrist|grip)\b|\b(?:in|by|from)\s+(?:her|his|their|the\s+character(?:'s)?)\s+(?:(?:left|right)\s+)?(?:hand|grip)\b)",
    re.IGNORECASE,
)
_EXPLICIT_CAMERA_MOTION = re.compile(
    r"\b(?:push(?:es|ed|ing)?\s*[- ]?\s*in|pull(?:s|ed|ing)?\s*[- ]?\s*back|zoom(?:s|ed|ing)?|doll(?:y|ies|ied|ying)|truck(?:s|ed|ing)?|orbit(?:s|ed|ing)?|pan(?:s|ned|ning)?|tilt(?:s|ed|ing)?|crane(?:s|d|ing)?|refram(?:e|es|ed|ing)|(?:moves?|moving|shifts?|shifting|slides?|sliding|glides?|gliding)\s+(?:closer|farther|forward|back(?:ward)?|left|right|up|down|in|out))\b",
    re.IGNORECASE,
)
_HOLDING_MARKER = re.compile(r"^\s*\(\d+\)\s*\(H\)\s*", re.IGNORECASE)


@dataclass(frozen=True)
class NormalizedShotFields:
    """The six mutable fields after shot-scoped authority reconciliation."""

    subject: str
    item: str
    emotion: str
    performance: str
    environment: str
    camera_language: str


def _normalized_words(value: str) -> str:
    return " ".join(value.split()).casefold()


def _holding_text(value: str) -> str:
    return _HOLDING_MARKER.sub("", value, count=1).strip()


def _camera_owned_claim(value: str) -> bool:
    """Return whether a clause is governed by delivery-camera framing or movement rather than subject
    limb continuity or a physical camera prop."""

    stripped = value.lstrip()
    if re.match(
        r"^(?:(?:the|a|an)\s+)?camera[- ]facing\b|^framing\s+(?:the|a|an|her|his|their)\b",
        stripped,
        re.I,
    ):
        return False
    if _CAMERA_CLAUSE_START.match(stripped) is None:
        return False
    if _HANDHELD_CAMERA_STATE.search(value) and not _EXPLICIT_CAMERA_MOTION.search(value):
        return False
    return True


def _body_after_camera_claim(value: str) -> str:
    """Recover an explicit body clause that follows a leading camera claim."""

    for match in _BODY_CONTINUATION.finditer(value):
        prefix = value[: match.start()].strip()
        if _camera_owned_claim(prefix):
            body = value[match.end() :].strip()
            if body and body[0].isascii() and body[0].islower():
                body = body[0].upper() + body[1:]
            return body
    return ""


def _strip_trailing_camera_claims(value: str) -> str:
    """Remove camera tails while retaining any later explicit body clause."""

    result = value
    search_from = 0
    while match := _CAMERA_TAIL_INTRO.search(result, search_from):
        camera_tail = result[match.end() :]
        if not _camera_owned_claim(camera_tail):
            search_from = match.end()
            continue
        prefix = result[: match.start()].rstrip(" ,;，；")
        body_tail = _body_after_camera_claim(camera_tail)
        if prefix and body_tail:
            result = f"{prefix}. {body_tail}"
        else:
            result = prefix or body_tail
        search_from = 0
    return result


def strip_generated_camera_claims(generated_text: str) -> str:
    """Strip delivery-camera sentences and subordinate camera clauses from generated Subject or
    Performance text while preserving body clauses and physical camera interactions."""

    raw = str(generated_text or "").strip()
    if not raw or raw.casefold() == "(none)":
        return ""

    kept: list[str] = []
    for match in _SENTENCE.finditer(raw):
        sentence = match.group().strip()
        if not sentence:
            continue
        timing = _TIMING_PREFIX.match(sentence)
        timing_prefix = sentence[: timing.end()] if timing else ""
        without_timing = sentence[timing.end() :] if timing else sentence
        without_timing = without_timing.lstrip()
        if _camera_owned_claim(without_timing):
            without_timing = _body_after_camera_claim(without_timing)
        else:
            without_timing = _strip_trailing_camera_claims(without_timing)
        without_timing = without_timing.strip(" ,;，；")
        if not without_timing:
            continue
        sentence = f"{timing_prefix}{without_timing}".strip()
        if sentence[-1] not in ".!?。！？":
            sentence += "."
        kept.append(sentence)
    return " ".join(kept)


def normalize_shot_subject(subject: str, *, holding_subject: str) -> str:
    """Strip generated camera authority and merge the committed holding snapshot."""

    normalized_subject = strip_generated_camera_claims(subject)
    normalized_holding = _holding_text(str(holding_subject or ""))
    if normalized_holding and _normalized_words(normalized_holding) not in _normalized_words(
        normalized_subject
    ):
        normalized_subject = " ".join((normalized_subject, normalized_holding)).strip()
    return normalized_subject


def normalize_shot_performance(
    plan: ShotPlan,
    body_performance: str,
    *,
    camera_allowed: bool,
) -> str:
    """Compose body and camera tracks with Shot Plan authority applied last."""

    body = (
        plan.character_track(displacement_allowed=camera_allowed)
        if plan.has_canonical_character
        else ""
        if plan.shot_only
        else strip_generated_camera_claims(body_performance)
    )
    guidance = plan.performance() if camera_allowed else ""
    return plan.compose_performance(body, guidance).strip()


def normalize_shot_fields(
    plan: ShotPlan,
    *,
    subject: str,
    body_performance: str,
    emotion: str,
    holding_subject: str,
    held_item: str,
    source_environment: str,
    source_camera_language: str,
    camera_allowed: bool,
) -> NormalizedShotFields:
    """Reconcile parallel stage outputs against the frozen visual document's environment and camera
    language and the committed `(H)` held-item snapshot."""

    normalized_subject = normalize_shot_subject(subject, holding_subject=holding_subject)
    normalized_holding = _holding_text(str(holding_subject or ""))
    normalized_item = str(held_item or "").strip() if normalized_holding else ""
    normalized_emotion = (
        plan.character_emotion
        if plan.has_canonical_character
        else ""
        if plan.shot_only
        else str(emotion or "").strip()
    )
    normalized_performance = normalize_shot_performance(
        plan,
        body_performance,
        camera_allowed=camera_allowed,
    )

    environment = str(source_environment or "").strip()
    camera_language = str(source_camera_language or "").strip()
    if camera_allowed:
        compiled_camera = plan.camera_language()
        if compiled_camera:
            camera_language = compiled_camera
            environment = camera_environment(environment, distance=plan.distance)

    return NormalizedShotFields(
        subject=normalized_subject,
        item=normalized_item,
        emotion=normalized_emotion,
        performance=normalized_performance,
        environment=environment,
        camera_language=camera_language,
    )
