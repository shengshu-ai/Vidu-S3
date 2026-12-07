"""Separate facial expression from body actions while preserving raw stage output."""

from __future__ import annotations

import re
from collections.abc import Sequence

from ..state.expression import _is_facial_state_sentence
from ..state.subject_roles import clean_subject_roles

_SENTENCE = re.compile(r"(?<=[.!?。！？])\s+")
# A condition governs its whole sentence; negation, modality and pretence govern only
# the steps written after them.
_CONDITIONAL = re.compile(r"\b(?:if|unless)\b", re.I)
_NONEXECUTING = re.compile(
    r"\b(?:not|never|without|might|could|would|should|imagines?|pretends?|avoids?|stops?)\b",
    re.I,
)
_BODY_STEP = re.compile(
    r"(?:^|[,;]\s*|\b(?:then|and)\s+)"
    r"(?:(?P<actor>she|he|they|it|the woman|the man|the character|the subject)\s+)?"
    r"(?:then\s+)?(?:(?:gently|slowly|smoothly|slightly|briefly)\s+)*"
    r"(?P<verb>lowers?|raises?|lifts?|turns?|rotates?|tilts?|bows?|shakes?|"
    r"moves?|extends?|bends?|waves?)\s+"
    r"(?P<owner>her|his|their|its)\s+(?:anatomical\s+)?"
    r"(?P<part>(?:(?:left|right|both)\s+)?(?:head|neck|shoulders?|torso|body|"
    r"arms?|hands?|wrists?|legs?|feet|knees?))\b",
    re.I,
)
_ACTOR_OWNER = {
    "she": "her",
    "he": "his",
    "they": "their",
    "it": "its",
    "the woman": "her",
    "the man": "his",
}

_OBSERVED_HEAD_TILT = re.compile(
    r"(?P<owner>her|his|their)\s+head\s+is\s+"
    r"(?:(?:visibly|slightly|gently|noticeably)\s+)?tilted"
    r"(?:\s+(?:slightly\s+)?to\s+(?:(?P=owner)|the)\s+(?:left|right))?"
    r"(?:,?\s+and\s+(?P<actor>she|he|they)\s+"
    r"(?P<gaze>looks?\s+directly\s+toward\s+the\s+lens))?[.!]?",
    re.I,
)


def without_observed_head_tilt(text: str) -> str:
    """Remove standalone passive first-frame head-tilt observations while preserving explicit holds,
    ordered actions, mixed support clauses, and lens gaze."""
    retained = []
    for sentence in _SENTENCE.split(text):
        match = _OBSERVED_HEAD_TILT.fullmatch(sentence.strip())
        if match and (
            not match["actor"]
            or _ACTOR_OWNER.get(match["actor"].casefold()) == match["owner"].casefold()
        ):
            if match["actor"]:
                retained.append(f"{match['actor'].capitalize()} {match['gaze']}.")
        else:
            retained.append(sentence)
    return " ".join(retained).strip()


def owned_body_motion_steps(text: str) -> tuple[tuple[str, str, str], ...]:
    """Extract ordered ``(owner, body_part, verb)`` motion steps from positive owned body
    actions, ignoring static poses, mere body-part mentions, conditional sentences, and steps
    written after a negation or modal."""

    steps = []
    for sentence in _SENTENCE.split(text):
        if _CONDITIONAL.search(sentence):
            continue
        previous_owner = None
        for match in _BODY_STEP.finditer(sentence):
            if _NONEXECUTING.search(sentence, 0, match.start()):
                break
            owner = match["owner"].casefold()
            actor = (match["actor"] or "").casefold()
            actor_owner = _ACTOR_OWNER.get(actor, owner if actor else previous_owner)
            if actor_owner != owner:
                previous_owner = None
                continue
            previous_owner = owner
            verb = match["verb"].casefold().removesuffix("s")
            steps.append((owner, match["part"].casefold(), verb))
    return tuple(steps)


def without_copied_body_emotion(emotion: str, *, body_sources: Sequence[str]) -> str:
    """Remove complete body sentences from Emotion when an identical authoritative sentence exists,
    preserving facial details, gaze, paraphrases, and mixed clauses."""

    def comparison(text: str) -> str:
        return " ".join(text.split()).strip(" .!?。！？").casefold()

    known = {
        comparison(sentence)
        for source in body_sources
        for sentence in _SENTENCE.split(clean_subject_roles(source))
        if sentence.strip()
    }
    kept = []
    for sentence in _SENTENCE.split(emotion):
        if (
            comparison(sentence) in known
            and owned_body_motion_steps(sentence)
            and not _is_facial_state_sentence(sentence)
        ):
            continue
        kept.append(sentence)
    return " ".join(kept).strip()
