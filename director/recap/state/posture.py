"""Committed whole-body posture state shared across Recap runtimes so posture transitions persist
across turns instead of resetting to the immutable baseline."""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import NamedTuple

from .subject_roles import clean_subject_roles
from ..language import command_text

_POSTURE_PATTERNS: tuple[tuple[str, str], ...] = (
    (
        "lie_on_side",
        r"(?:(?:lying|lies|lie)\s+on\s+(?:her|his|its|their)?\s*side)",
    ),
    (
        "lie_prone",
        r"(?:(?:lying|lies|lie)\s+(?:face[- ]?down|flat\s+on\s+(?:her|his|its|their)?\s*stomach|prone|on\s+(?:her|his|its|their)?\s*stomach))",
    ),
    (
        "lie_supine",
        r"(?:(?:lying|lies|lie)\s+(?:flat\s+)?on\s+(?:her|his|its|their)?\s*back)",
    ),
    ("crouch", r"(?:(?:crouch|squat)(?:es|ed|ing)?)"),
    ("kneel", r"(?:kneel(?:s|ed|ing)?)"),
    (
        "sit",
        r"(?:sit(?:s|ting)?\s+(?:down|back|up|on\s+the\s+(?:floor|ground)))",
    ),
    (
        "stand",
        r"(?:stand(?:s|ing)?\s+up|get\s+up|rise\s+(?:to|up))",
    ),
)

_POSTURE_RULES = tuple(
    (name, re.compile(pattern, re.IGNORECASE)) for name, pattern in _POSTURE_PATTERNS
)
_COMMITTED_POSTURES = frozenset({name for name, _ in _POSTURE_RULES} | {"baseline_stand"})

_POSTURE_LABELS = {
    "lie_on_side": "lying on one side",
    "lie_prone": "lying face down (prone)",
    "lie_supine": "lying flat on the back (supine)",
    "crouch": "crouching low with the knees bent",
    "kneel": "kneeling",
    "sit": "seated on the floor",
    "stand": "standing upright",
    "baseline_stand": "standing upright",
}

_HORIZONTAL_POSTURES = frozenset({"lie_on_side", "lie_prone", "lie_supine"})
_SUPPORTED_POSTURES = frozenset({"sit", "kneel"}) | _HORIZONTAL_POSTURES
POSTURE_STATE_MARKER = "Current body posture overrides earlier baseline pose wording:"
_NO_POSTURE_SENTENCE = re.compile(
    r"\bNo body posture is currently held\b|\bThe character is not currently lying\b",
    re.IGNORECASE,
)
_HELD_TO_THE_END = "Once reached, this posture is held steadily through the last frame."
_POSTURE_CONSTRAINT_TAIL = re.compile(
    r"Do not return the character to a (?:standing|seated|standing or seated) pose, and do not "
    r"restart the transition\b|Once reached, this posture is held steadily through the last "
    r"frame\b|Adjust the framing only as far as needed to keep the whole "
    r"body inside the frame in this posture\b|"
    r"The hands leave the face and the body leaves the seat\b|"
    r"If the first frame crops the body below the chest\b"
)
_STANDING_SCAFFOLD = re.compile(
    r"(?:The hands leave the face and the body leaves the seat|"
    r"Her hands leave her face, and her body leaves the seat|"
    r"If the first frame crops the body below the chest, keep the standing torso inside "
    r"the frame(?:; keep the camera otherwise locked, with no cuts)?)\.?",
    re.IGNORECASE,
)


def _without_standing_scaffold(value: str) -> str:
    """Retire exact former generated sentences without removing authored rise actions."""

    return " ".join(
        sentence.strip()
        for sentence in re.split(r"(?<=[.!?])\s+", value)
        if not _STANDING_SCAFFOLD.fullmatch(sentence.strip())
    )


_FACING_CLAIM_RE = re.compile(
    r"\b(?:head|gaze|face)\b[^.]{0,64}?\b(?:upright|centered|facing forward|toward the (?:camera|lens))\b|\bposture\b[^.]{0,32}?\b(?:upright|straight|level)\b|\b(?:remains?|stays?|staying|holds?)\b[^.]{0,24}?\bupright\b",
    re.IGNORECASE,
)
_STANCE_CLAIM_RE = re.compile(
    r"\b(?:seated|sitting)\s+(?:position|posture|stance)\b|\b(?:standing)\s+(?:position|posture|stance)\b|\b(?:legs?|feet)\b[^.]{0,48}?\b(?:settled\s+seated|seated|standing)\b",
    re.IGNORECASE,
)
_KEEPS_FACING = frozenset({"sit", "baseline_stand"})

_POSE_CLAUSE_RES = (
    re.compile(
        r"[,，]\s*\b(?:standing|seated|sitting|crouching|kneeling|lying)\b"
        r"[^.]*?(?=\.|。|$)",
        re.IGNORECASE,
    ),
)

_POSTURE_AGREEMENT = {
    "lie_on_side": re.compile(r"\b(?:lying|lies|lie)\b[^.]{0,32}\bside\b", re.IGNORECASE),
    "lie_prone": re.compile(
        r"\b(?:lying|lies|lie)\b[^.]{0,32}\b(?:prone|stomach|face[- ]?down)\b", re.IGNORECASE
    ),
    "lie_supine": re.compile(r"\b(?:lying|lies|lie)\b[^.]{0,32}\bback\b", re.IGNORECASE),
    "crouch": re.compile(r"\b(?:crouch|squat)", re.IGNORECASE),
    "kneel": re.compile(r"\bkneel", re.IGNORECASE),
    "sit": re.compile(r"\b(?:seated|sitting|sits?)\b", re.IGNORECASE),
    "baseline_stand": re.compile(
        r"\b(?:stand(?:s|ing)?\s+up|standing pose|fully upright|fully standing)\b",
        re.IGNORECASE,
    ),
}


def _matches(posture: str) -> str | None:
    for name, pattern in _POSTURE_RULES:
        if pattern.search(posture):
            return name
    return None


_POSTURE_CLAUSE_SPLIT = re.compile(r"(?<=[。！？!?；;，,])")
_POLITE_POSTURE_REQUEST = re.compile(
    r"^\s*(?:can|could|would|will)\s+you\b",
    re.IGNORECASE,
)
_NEGATED_POSTURE_REQUEST = re.compile(
    r"^\s*(?:please\s+)?(?:do\s+not|don't|never)\b", re.IGNORECASE
)
_NOT_A_POSTURE_REQUEST = re.compile(
    r"^\s*(?:are|is|were|was)\s+(?:you|she|he|they|it)\s+(?:still\s+)?(?:wearing|sitting|seated|standing|lying|kneeling|crouching)\b|^\s*(?:did|have|has)\s+you\b|\b(?:do|does)\s+(?:glasses|hats?|it|that|this)\s+(?:suit|look)\b",
    re.IGNORECASE,
)


def _posture_clause_is_not_a_request(clause: str) -> bool:
    text = clause.strip()
    if not text or _POLITE_POSTURE_REQUEST.search(text):
        return not text
    return (
        _NOT_A_POSTURE_REQUEST.search(text) is not None
        or _NEGATED_POSTURE_REQUEST.search(text) is not None
    )


def posture_request_text(text: str) -> str:
    """Drop opinion and status questions. "could you stand up?" still asks to stand."""

    return " ".join(
        clause
        for clause in _POSTURE_CLAUSE_SPLIT.split(command_text(text))
        if not _posture_clause_is_not_a_request(clause)
    )


_RENDERED_POSTURE = {
    "lie_supine": re.compile(
        r"\bsupine\b|\bonto?\s+(?:her|his|its|their)\s+back\b|\breclin", re.IGNORECASE
    ),
    "lie_prone": re.compile(
        r"\bprone\b|\bface[- ]?down\b|\bonto?\s+(?:her|his|its|their)\s+stomach\b",
        re.IGNORECASE,
    ),
    "lie_on_side": re.compile(
        r"\bonto?\s+(?:her|his|its|their)\s+(?:left\s+|right\s+)?side\b|\b(?:lying|lies|lie)\s+on\s+(?:her|his|its|their|one)\s+side\b|\bside[- ]lying\b|\blateral\s+position\b",
        re.IGNORECASE,
    ),
    "crouch": re.compile(r"\bcrouch|\bsquat", re.IGNORECASE),
    "kneel": re.compile(r"\bkneel", re.IGNORECASE),
    "sit": re.compile(
        r"\bsit|\bseated\b|\blowers?\s+(?:her|his|their)\s+hips\b|\bsettl\w*\b[^.]{0,40}\bonto\s+the\s+(?:sand|ground|floor|chair|bench|sofa|couch|grass)\b",
        re.IGNORECASE,
    ),
    "baseline_stand": re.compile(
        r"\b(?:stands?|standing|rises?|rising|gets?|getting)\s+(?:back\s+)?up\b|\bfully upright\b|\bstanding pose\b|\bfully standing\b|\b(?:rises?|rising)\s+(?:in)?to\b|\bpush(?:es)?\s+(?:herself\s+|himself\s+)?up\b|\b(?:to|into)\s+(?:a\s+|an\s+)?(?:full\s+)?stand(?:ing)?\b|\bstanding\s+(?:position|posture)\b",
        re.IGNORECASE,
    ),
}

_RENDERED_LYING = re.compile(
    r"\b(?:lies|lying|lay|laid|reclin\w*)\b|\b(?:onto|on|to|against)\s+the\s+(?:ground|floor|bed|mattress|sand|grass|sofa|couch)\b",
    re.IGNORECASE,
)
_RENDERED_STAND = re.compile(
    r"\b(?:stands?|standing|rises?|rising|gets?|getting)\s+(?:back\s+)?up\b",
    re.IGNORECASE,
)


def confirm_body_posture(
    previous: BodyPostureState | None,
    proposed: BodyPostureState,
    rendered: str,
) -> BodyPostureState:
    """Commit a newly requested body posture or stand-up transition only if the current turn's rendered
    motion executes it."""

    previous = previous if previous is not None else BodyPostureState()
    if proposed == previous:
        return proposed
    if not proposed.active:
        if _RENDERED_STAND.search(str(rendered or "")):
            return proposed
        return previous
    pattern = _RENDERED_POSTURE.get(proposed.posture or "")
    text = str(rendered or "")
    if pattern is not None and pattern.search(text):
        return proposed
    if proposed.horizontal and _RENDERED_LYING.search(text):
        return proposed
    return previous


_RENDERED_TRANSITIONS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("stand", _RENDERED_STAND),
    (
        "lie_on_side",
        re.compile(
            r"\b(?:lies|lying|lie)\s+(?:down\s+)?on\s+(?:her|his|their|its|one)\s+side\b", re.I
        ),
    ),
    (
        "lie_prone",
        re.compile(
            r"\b(?:lies|lying|lie)\s+(?:down\s+)?"
            r"(?:face[- ]?down|on\s+(?:her|his|their|its)\s+stomach|prone)\b",
            re.I,
        ),
    ),
    (
        "lie_supine",
        re.compile(
            r"\b(?:lies|lying|lie)\s+(?:down|back|flat)\b|\bonto\s+(?:her|his|their|its)\s+back\b",
            re.I,
        ),
    ),
    ("crouch", re.compile(r"\b(?:crouch(?:es|ed|ing)?|squats?|squatting)\b(?:\s+down)?", re.I)),
    ("kneel", re.compile(r"\b(?:kneels?|kneeling|knelt)\b", re.I)),
    ("sit", re.compile(r"\b(?:sits?|sitting|sat)\s+(?:down|back\s+down)\b", re.I)),
)


_SETTLING_POSTURES = frozenset({"crouch", "kneel", "sit"})
_GETS_BACK_UP = re.compile(
    r"\b(?:stands?|standing|rises?|rising|straighten\w*|lands?|landing|leaps?|jumps?|launch\w*|"
    r"springs?|pushes?\s+(?:herself|himself|up)|upright)\b",
    re.I,
)


def infer_body_posture_from_render(
    previous: BodyPostureState | None,
    rendered_dynamic: str,
    *,
    baseline_text: str = "",
) -> BodyPostureState:
    """The posture this turn's own action text ends in, or ``previous``."""

    previous = previous if previous is not None else BodyPostureState()
    text = str(rendered_dynamic or "")
    baseline = _normalized_sentence_text(baseline_text)
    candidates: list[tuple[int, int, str]] = []
    for order, (name, pattern) in enumerate(_RENDERED_TRANSITIONS):
        for found in pattern.finditer(text):
            if name in _SETTLING_POSTURES and _GETS_BACK_UP.search(text[found.end() :]):
                continue
            sentence = _sentence_at(text, found.start())
            if baseline and _normalized_sentence_text(sentence) in baseline:
                continue
            candidates.append((found.start(), -order, name))
    if not candidates:
        return previous
    _position, _order, name = max(candidates)
    if name == "stand":
        return _standing_after_request(previous, baseline_text)
    return BodyPostureState(posture=name)


def _sentence_at(text: str, position: int) -> str:
    for sentence in _SENTENCE_RE.finditer(text):
        if sentence.start() <= position < sentence.end():
            return sentence.group(0)
    return text


def _normalized_sentence_text(text: str) -> str:
    plain = re.sub(r"\(\d+\)\s*\([SDMH]\)\s*", "", str(text or ""))
    return " ".join(plain.casefold().split()).strip(" .")


def commit_posture_support(
    previous: BodyPostureState | None,
    proposed: BodyPostureState,
    action_text: str,
) -> BodyPostureState:
    """Resolve the committed posture and its resting support after a turn, preferring newly named
    support and keeping prior support when posture is unchanged."""

    previous = previous if previous is not None else BodyPostureState()
    if proposed.posture not in _SUPPORTED_POSTURES:
        return proposed
    named = _action_support(_without_generated_posture_motion(str(action_text or "")))
    if named:
        return proposed.with_support(named)
    if proposed.support is not None:
        return proposed
    if _POSTURE_FAMILY.get(proposed.posture or "") == _POSTURE_FAMILY.get(previous.posture or ""):
        return proposed.with_support(previous.support)
    return proposed


def update_body_posture(
    previous: BodyPostureState | None,
    text: str,
    *,
    baseline_text: str = "",
) -> BodyPostureState:
    """Update and return the committed whole-body posture after one utterance based on explicit posture
    requests and `baseline_text`."""

    source = posture_request_text(text)
    found = _matches(source)
    if found is None:
        return previous if previous is not None else BodyPostureState()
    if found == "stand":
        return _standing_after_request(
            previous if previous is not None else BodyPostureState(),
            baseline_text,
        )
    return BodyPostureState(posture=found)


def _standing_after_request(
    previous: BodyPostureState,
    baseline_text: str,
) -> BodyPostureState:
    """Resolve the posture state after a stand request, returning to baseline from a committed sit/lie
    or keeping standing when the baseline is seated."""

    if previous.posture == "baseline_stand":
        return previous
    if not previous.active and _baseline_rests(baseline_text):
        return BodyPostureState("baseline_stand")
    return BodyPostureState()


_BASELINE_REST = re.compile(
    r"\b(?:sits?|sitting|seated)\b|\b(?:supports?|supporting|cradles?|cradling|cups?)\b[^.]{0,40}\b(?:cheek|chin)\b|\b(?:hand|palm|hands|palms)\b[^.]{0,40}\b(?:cheek|chin|face)\b",
    re.IGNORECASE,
)
_STAND_KEEP = re.compile(
    r"\b(?:stands?|standing|rises?|rising|gets?|getting)\s+(?:back\s+)?up\b|\bfully upright\b|\bstanding pose\b|\bfully standing\b",
    re.IGNORECASE,
)
_CHEEK_LOCK = re.compile(
    r"(?:,?\s*(?:and|while)\s+)?\b(?:her|his|their|the)\s+(?:left|right|both)?\s*(?:hand|palm|hands|palms)\s+(?:supports?|supporting|cradles?|cradling|cups?|rests?|resting)\s+(?:on\s+|against\s+)?(?:her|his|their)\s+(?:cheek|chin|face)(?:\s+while\s+remaining\s+still)?|\b(?:hands?|palms?)\b[^.]{0,48}\bin\s+(?:her|his|their)\s+lap\b|(?:,?\s*)?\bwhile remaining still\b",
    re.IGNORECASE,
)
_SIT_CLAUSE = re.compile(
    r"(?:,?\s*and)?\s*\b(?:(?:the subject|she|he|they|the character|the woman|the man)\s+)?(?:sits?|is sitting|is seated|remains seated|stays seated)\s+(?:on|onto)\s+(?:a|an|the)\s+(?:[\w-]+\s+){0,3}?(?:couch|sofa|chair|bench|bed|seat|stool|floor|ground|cushion|sand|grass|rug|carpet|mat|blanket|mattress|pillow|tatami|futon|ottoman)\b",
    re.IGNORECASE,
)
_OTHER_ACTOR_SITS = re.compile(
    r"^(?:an?|the|two|three|some)\s+(?:[\w-]+\s+){0,2}?(?:dog|cat|puppy|kitten|bear|teddy|doll|plush|toy|"
    r"bird|rabbit|fox|animal|pet|statue|figure|vase|lamp|book|pillow|cushion|blanket)s?\b[^.!?]*"
    r"\b(?:sits?|sitting|rests?|lies)\b",
    re.IGNORECASE,
)
_SITS_ON_FURNITURE = re.compile(
    r"^(?:the subject|she|he|they|the character|the woman|the man)\s+"
    r"(?:sits?|is sitting|is seated|remains seated|stays seated)\s+(?:on|onto)\s+"
    r"(?P<article>a|an|the)\s+(?P<rest>(?:[\w-]+\s+){0,3}?(?:couch|sofa|chair|bench|bed|stool|"
    r"cushion|rug|carpet|mat|blanket|mattress|lawn|tatami|futon|ottoman)\b\s*"
    r"(?:covered|draped|topped|dressed|beside|next|facing|with|by|against|in|under|patterned|"
    r"featuring|printed|woven|that|which)\b"
    r"[^.!?]*)[.!?]?$",
    re.IGNORECASE,
)
_REST_CONTENT = re.compile(r"[A-Za-z0-9]+")
_REST_STOP = frozenset(
    {
        "a",
        "an",
        "and",
        "her",
        "his",
        "in",
        "on",
        "she",
        "the",
        "their",
        "they",
        "he",
        "with",
        "while",
    }
)


def baseline_pose_text(prompt: object) -> str:
    """First-frame subject and scene, which is where a seated pose is written."""

    if not isinstance(prompt, Mapping):
        return ""
    return "\n".join(str(prompt.get(field) or "") for field in ("Subject", "Environment"))


def _baseline_rests(text: str) -> bool:
    return bool(_BASELINE_REST.search(str(text or "")))


def _release_baseline_rest(text: str) -> str:
    """Remove cheek-rest and sitting claims that conflict with a committed stand while preserving
    clothing, scene, and the stand action itself."""

    kept: list[str] = []
    for sentence in re.split(r"(?<=[.!?。！？])\s+", str(text or "")):
        sentence = sentence.strip()
        if not sentence:
            continue
        if _STAND_KEEP.search(sentence):
            cleaned = _tidy_rest_clause(_CHEEK_LOCK.sub("", sentence)) or sentence.strip(" ,;.")
            kept.append(cleaned if cleaned.endswith((".", "!", "?", "。")) else f"{cleaned}.")
            continue
        furniture = _SITS_ON_FURNITURE.match(sentence)
        if furniture is not None and not _CHEEK_LOCK.search(sentence):
            kept.append(f"{furniture['article'].capitalize()} {furniture['rest'].strip(' ,;.')}.")
            continue
        if _OTHER_ACTOR_SITS.match(sentence):
            kept.append(sentence if sentence.endswith((".", "!", "?", "。")) else f"{sentence}.")
            continue
        cleaned = _tidy_rest_clause(_SIT_CLAUSE.sub("", _CHEEK_LOCK.sub("", sentence)))
        if not cleaned or cleaned == _tidy_rest_clause(sentence):
            if cleaned and not _CHEEK_LOCK.search(sentence) and not _SIT_CLAUSE.search(sentence):
                kept.append(
                    sentence if sentence.endswith((".", "!", "?", "。")) else f"{sentence}."
                )  # noqa: E501
            continue
        if _rest_clause_keeps_content(cleaned):
            kept.append(cleaned if cleaned.endswith((".", "!", "?", "。")) else f"{cleaned}.")
    return re.sub(r"\s{2,}", " ", " ".join(kept)).strip()


def _tidy_rest_clause(text: str) -> str:
    text = re.sub(r"\s{2,}", " ", text)
    text = re.sub(r"\s+([,.;。，])", r"\1", text)
    text = re.sub(r"(?:^|[,，])\s*(?:and|while|with)\b", "", text, flags=re.IGNORECASE)
    text = re.sub(r"[\s,]+(?:and|while|as|with)$", "", text.strip(" ,;."), flags=re.IGNORECASE)
    return text.strip(" ,;.")


_REST_FRAGMENT = re.compile(
    r"^(?:her|his|their)\s+(?:between|beside|near|by|with|on|in|at|under|over|against)\b",
    re.IGNORECASE,
)


def _rest_clause_keeps_content(text: str) -> bool:
    if _REST_FRAGMENT.match(text.strip()):
        return False
    words = [word for word in _REST_CONTENT.findall(text) if word.casefold() not in _REST_STOP]
    return len(words) >= 1


class BodyPostureState:
    """Committed whole-body posture state for a session, where `posture` is `None` during the baseline
    pose and `support` tracks resting surfaces for sit, kneel, or lie."""

    __slots__ = ("posture", "support")

    def __init__(self, posture: str | None = None, support: str | None = None) -> None:
        if posture is not None:
            if posture not in _COMMITTED_POSTURES:
                raise ValueError(f"unsupported body posture: {posture!r}")
            if posture == "stand":
                posture = None
        if support is not None:
            if not isinstance(support, str) or not support.strip():
                raise ValueError("body posture support must be a non-empty string")
            support = _support_name(support.strip())
        if posture not in _SUPPORTED_POSTURES:
            support = None
        object.__setattr__(self, "posture", posture)
        object.__setattr__(self, "support", support)

    def __setattr__(self, name: str, value: object) -> None:
        raise AttributeError("BodyPostureState is immutable")

    def __eq__(self, other: object) -> bool:
        return (
            isinstance(other, BodyPostureState)
            and other.posture == self.posture
            and other.support == self.support
        )

    def __hash__(self) -> int:
        return hash((self.posture, self.support))

    def __repr__(self) -> str:
        if self.support is None:
            return f"BodyPostureState(posture={self.posture!r})"
        return f"BodyPostureState(posture={self.posture!r}, support={self.support!r})"

    @property
    def horizontal(self) -> bool:
        return self.posture in _HORIZONTAL_POSTURES

    @property
    def active(self) -> bool:
        return self.posture is not None

    def as_dict(self) -> dict[str, str | None]:
        return {
            "posture": self.posture,
            **({"support": self.support} if self.support is not None else {}),
        }

    def with_support(self, support: str | None) -> BodyPostureState:
        return BodyPostureState(self.posture, support)


def posture_from_constraint(additional_information: object) -> BodyPostureState | None:
    """Extract the committed body posture from the Additional Information constraint sentence, or
    return `None` if absent."""

    text = str(additional_information or "")
    at = text.find(POSTURE_STATE_MARKER)
    if at < 0:
        return None
    tail = text[at + len(POSTURE_STATE_MARKER) :].lstrip()
    if not tail.lower().startswith("the character is "):
        return None
    claim = tail[len("the character is ") :]
    if claim.startswith("seated"):
        return BodyPostureState("sit")
    for name in ("lie_on_side", "lie_prone", "lie_supine", "crouch", "kneel", "baseline_stand"):
        if claim.startswith(_POSTURE_LABELS[name]):
            return BodyPostureState(name)
    return None


def posture_label(posture: str | None) -> str:
    return "" if posture is None else _POSTURE_LABELS.get(posture, posture)


_SEAT_SUPPORT_RE = re.compile(
    r"\b(chair|armchair|sofa|couch|bench|stool|step|steps|seat)s?\b",
    re.IGNORECASE,
)
_SEATED_AT_RE = re.compile(r"\bseated\b|\bsits\b|\bsitting\b", re.IGNORECASE)
_ON_FLOOR_RE = re.compile(r"\b(?:floor|ground|sand|grass|cross-legged)\b", re.IGNORECASE)


def seat_support(*texts: object) -> str | None:
    """Extract a visible seat support (such as a chair, sofa, bench, stool, or step) from the scene
    description, if present."""

    for text in texts:
        match = _SEAT_SUPPORT_RE.search(str(text or ""))
        if match:
            word = match.group(0).lower().rstrip("s")
            return {"armchair": "chair", "couch": "sofa", "steps": "step"}.get(word, word)
    own = str(texts[-1] or "") if texts else ""
    if _SEATED_AT_RE.search(own) and not _ON_FLOOR_RE.search(own):
        return "seat"
    return None


_SUPPORT_NAMES = {
    "chair": "chair",
    "armchair": "chair",
    "sofa": "sofa",
    "couch": "sofa",
    "loveseat": "sofa",
    "bench": "bench",
    "stool": "stool",
    "step": "step",
    "steps": "step",
    "stair": "step",
    "stairs": "step",
    "bed": "bed",
    "seat": "seat",
    "ottoman": "ottoman",
    "floor": "floor",
    "ground": "ground",
    "rug": "rug",
    "carpet": "carpet",
    "mat": "mat",
    "tatami": "mat",
    "sand": "sand",
    "beach": "sand",
    "grass": "grass",
    "lawn": "grass",
    "cushion": "cushion",
    "blanket": "blanket",
}
_RAISED_SEATS = frozenset({"chair", "sofa", "bench", "stool", "step", "bed", "seat", "ottoman"})
_SUPPORT_NOUN = "|".join(sorted(_SUPPORT_NAMES, key=len, reverse=True))
_SUPPORT_NP = (
    r"(?:a|an|the|her|his|their|this|that)\s+(?:[\w'-]+\s+){0,5}?"
    rf"(?P<noun>{_SUPPORT_NOUN})s?\b"
)
_ON_SUPPORT_RES = (
    re.compile(
        r"\b(?:sits?|sitting|seated|sat|lies|lying|lay|reclin\w*)\b"
        r"(?:\s+(?:down|back|up|upright|cross-legged|comfortably|still|quietly|calmly|alone|"
        r"low|sideways|straight|together|flat))*"
        rf"\s+(?:on|onto|upon|atop|in)\s+{_SUPPORT_NP}",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:lower(?:s|ed|ing)?|settl\w*|sinks?|sank|sinking)\b"
        r"(?:(?!\b(?:hands?|arms?|palms?|fingers|feet|foot|legs?|elbows?|it|them|the|a|an)\b)"
        r"[^.;!?]){0,40}?"
        rf"\b(?:onto|on|into)\s+{_SUPPORT_NP}",
        re.IGNORECASE,
    ),
)
_RELATIVE_OBJECT_RE = re.compile(r"\b(?:that|which|where)\s+(?:\w+\s+){0,2}$", re.IGNORECASE)
_BODY_ON_SUPPORT_RE = re.compile(
    r"\b(?:body|hips|bottom|weight)\b[^.;!?]{0,40}?\b(?:supported\s+by|rest(?:s|ing)?\s+on)\s+"
    + _SUPPORT_NP,
    re.IGNORECASE,
)
_SITTING_WORD_RE = re.compile(
    r"\b(?:sits?|sitting|seated|sat|cross-legged|lies|lying|reclin\w*)\b",
    re.IGNORECASE,
)
_SENTENCE_RE = re.compile(r"[^.!?。！？]+[.!?。！？]?")
_SENTENCE_BOUNDARY = re.compile(r"(?<=[.!?。！？])\s+")
_LEADING_ROLE_MARKER = re.compile(r"^\(\d+\)(?:\([A-Z]\))?\s*")


def _sentences(text: object) -> list[str]:
    return [part.strip() for part in _SENTENCE_BOUNDARY.split(str(text or "")) if part.strip()]


def _bare(sentence: str) -> str:
    """A Subject sentence without its leading role marker."""

    return _LEADING_ROLE_MARKER.sub("", sentence.strip())


def _support_name(noun: str) -> str:
    noun = noun.casefold()
    return _SUPPORT_NAMES.get(noun, noun)


def _support_mentions(text: object) -> list[tuple[int, str]]:
    """Every support a sitting or lying body is stated to rest on, in text order."""

    found: list[tuple[int, str]] = []
    for sentence in _SENTENCE_RE.finditer(str(text or "")):
        body = sentence.group(0)
        patterns = list(_ON_SUPPORT_RES)
        if _SITTING_WORD_RE.search(body):
            patterns.append(_BODY_ON_SUPPORT_RE)
        for pattern in patterns:
            for match in pattern.finditer(body):
                if _RELATIVE_OBJECT_RE.search(body[: match.start()]):
                    continue
                found.append((sentence.start() + match.start("noun"), _support_name(match["noun"])))
    return sorted(found)


def _last_support(text: object) -> str | None:
    mentions = _support_mentions(text)
    return mentions[-1][1] if mentions else None


_SUPPORT_REFERENCE_RE = re.compile(
    r"\b(?:sits?|sitting|sat|lies|lying|lay|settl\w*)\b(?:\s+(?:down|back))?\s+"
    r"(?:on|onto|in|into)\s+(?:it|there)\b|\btakes?\s+a\s+seat\b",
    re.IGNORECASE,
)
_SUPPORT_WORD_RE = re.compile(rf"\b(?P<noun>{_SUPPORT_NOUN})s?\b", re.IGNORECASE)


def _action_support(text: object) -> str | None:
    """The support this turn's action ends on, including one it names by "it"."""

    for sentence in reversed(_SENTENCE_RE.findall(str(text or ""))):
        stated = _last_support(sentence)
        if stated:
            return stated
        reference = _SUPPORT_REFERENCE_RE.search(sentence)
        if reference:
            nouns = list(_SUPPORT_WORD_RE.finditer(sentence[: reference.start()]))
            if nouns:
                return _support_name(nouns[-1]["noun"])
    return None


_CHARACTER_STANCE_RE = re.compile(
    r"\b(?P<who>the subject|the character|the woman|the man|the girl|the boy|the person|"
    r"the lady|she|he|they)\s+(?P<aux>(?:is|are)\s+)?"
    r"(?P<verb>stands?|standing|sits?|sitting|seated|lies|lying|reclines?|reclining|kneels?|"
    r"kneeling|crouch(?:es)?|crouching|squats?|squatting)\b",
    re.IGNORECASE,
)
_CAMERA_PERSON_RE = re.compile(
    r"\b(?:subject|character|she|he|her|his|they|their|woman|man|person|girl|boy)\b", re.IGNORECASE
)
_CAMERA_STANCE_CLAUSE_RE = re.compile(
    r"[,，]\s*(?P<clause>(?P<verb>seated|sitting|standing|kneeling|crouching|lying|reclining)\b"
    r"[^.;,，。]*)",
    re.IGNORECASE,
)


def _verb_family(verb: str) -> str:
    verb = verb.casefold()
    if verb.startswith("stand"):
        return "stand"
    if verb.startswith(("sit", "seat")):
        return "sit"
    if verb.startswith(("lie", "lying", "reclin")):
        return "lie"
    if verb.startswith("kneel"):
        return "kneel"
    return "crouch"


_POSTURE_FAMILY = {
    "sit": "sit",
    "lie_supine": "lie",
    "lie_prone": "lie",
    "lie_on_side": "lie",
    "kneel": "kneel",
    "crouch": "crouch",
    "baseline_stand": "stand",
    "stand": "stand",
}
_SUPPORTED_FAMILIES = frozenset({"sit", "lie"})


_OTHER_PERSON_RE = re.compile(
    r"\b(?:a|an|another|the|two|three|several|some|other)\s+(?:[\w-]+\s+){0,2}?"
    r"(?:man|men|woman|women|person|people|child|children|kids?|girls?|boys?|friends?|"
    r"couples?|customers?|pedestrians?|crowd|group|staff|waiters?|waitress)\b",
    re.IGNORECASE,
)


def _about_another_person(sentence: str, start: int) -> bool:
    return _OTHER_PERSON_RE.search(sentence[:start]) is not None


def _environment_stance_text(environment: object) -> str:
    """The Environment's clauses about the character's own stance ("sits on a rug")."""

    parts = []
    for sentence in _sentences(environment):
        match = _CHARACTER_STANCE_RE.search(sentence)
        if match is not None and not _about_another_person(sentence, match.start()):
            parts.append(sentence[match.start("verb") :])
    return " ".join(parts)


def _camera_stance_text(camera: object) -> str:
    """Camera Language clauses about the character ("..., seated cross-legged on a rug")."""

    parts = []
    for sentence in _sentences(camera):
        if _CAMERA_PERSON_RE.search(sentence):
            parts.extend(
                match["clause"]
                for match in _CAMERA_STANCE_CLAUSE_RE.finditer(sentence)
                if not _about_another_person(sentence, match.start())
            )
    return " ".join(parts)


_GENERATED_POSTURE_SENTENCE = re.compile(
    r"(?:\(\d+\)(?:\([A-Z]\))?\s*)?The character is (?P<label>[^.]{1,80}?) and holds that "
    r"posture\.\s*"
)
_GENERATED_LABEL_RE = re.compile(
    re.escape(POSTURE_STATE_MARKER) + r"\s+the character is (?P<label>[^.]{1,80}?) and that "
    r"posture is held\b"
)
_SEATED_LABEL_RE = re.compile(r"seated on the (?P<noun>[\w-]+)")


def _without_generated_posture_sentences(text: str) -> str:
    """``text`` without the posture sentence a pass wrote; unchanged when it has none."""

    original = str(text or "")
    cleaned = _GENERATED_POSTURE_SENTENCE.sub("", original)
    return original if cleaned == original else re.sub(r"\s{2,}", " ", cleaned).strip()


def _generated_labels(prompt: Mapping[str, object]) -> list[str]:
    """Posture labels an earlier pass already wrote into this prompt."""

    labels = [
        m["label"]
        for m in _GENERATED_LABEL_RE.finditer(str(prompt.get("Additional Information") or ""))
    ]
    labels += [
        m["label"] for m in _GENERATED_POSTURE_SENTENCE.finditer(str(prompt.get("Subject") or ""))
    ]
    return labels


class _SitSupport(NamedTuple):
    name: str | None = None
    cross_legged: bool | None = None


_CROSS_LEGGED_RE = re.compile(
    r"\bcross-legged\b|\blegs?\s+(?:are\s+|is\s+|remain\s+|stay\s+)?crossed\b|\bcrossed\s+legs\b",
    re.IGNORECASE,
)
_OTHER_SEATED_LEGS_RE = re.compile(
    r"\blegs?\s+(?:are\s+|is\s+)?(?:extended|stretched|straight|folded|tucked|bent|apart|"
    r"dangling)\b|\bknees?\s+(?:are\s+)?(?:bent|drawn|pulled|hugged|raised|up)\b|"
    r"\bon\s+(?:her|his|their)\s+heels\b",
    re.IGNORECASE,
)


def _sit_support(prompt: Mapping[str, object], committed: str | None = None) -> _SitSupport:
    """Resolve the resting support for a committed sit, prioritizing the current action, prior
    committed support, earlier pass labels, and finally the first frame."""

    performance = _without_generated_posture_motion(str(prompt.get("Performance") or ""))
    subject_raw = str(prompt.get("Subject") or "")
    subject = _without_generated_posture_sentences(clean_subject_roles(subject_raw))
    sources = (
        performance,
        subject,
        _environment_stance_text(prompt.get("Environment")),
        _camera_stance_text(prompt.get("Camera Language")),
    )
    name = _action_support(performance) or committed
    if name is None:
        for label in _generated_labels(prompt):
            seated = _SEATED_LABEL_RE.fullmatch(label)
            if seated and seated["noun"] != "floor":
                name = _support_name(seated["noun"])
                break
    if name is None:
        name = next((found for found in map(_last_support, sources[1:]) if found), None)
    if name is None:
        name = seat_support(prompt.get("Environment"), subject)
    text = " ".join(sources)
    cross = True if _CROSS_LEGGED_RE.search(text) else None
    if cross is None and _OTHER_SEATED_LEGS_RE.search(text):
        cross = False
    return _SitSupport(name, cross)


_LYING_VERB_RE = re.compile(r"\b(?:lies|lying|lay|laid|reclin\w*)\b", re.IGNORECASE)


def _lie_support(prompt: Mapping[str, object], committed: str | None = None) -> str | None:
    """Resolve the resting support for a committed lie from the most current source containing an
    explicit lying sentence."""

    performance = _without_generated_posture_motion(str(prompt.get("Performance") or ""))
    subject = _without_generated_posture_sentences(
        clean_subject_roles(str(prompt.get("Subject") or ""))
    )
    sources = (
        performance,
        subject,
        _environment_stance_text(prompt.get("Environment")),
        _camera_stance_text(prompt.get("Camera Language")),
    )
    for index, source in enumerate(sources):
        if index == 1 and committed:
            return committed
        lying = " ".join(s for s in _sentences(source) if _LYING_VERB_RE.search(s))
        found = _action_support(lying)
        if found:
            return found
    return committed


def _posture_support(
    prompt: Mapping[str, object], posture: str | None, committed: str | None = None
) -> _SitSupport:
    """Where the committed posture rests; empty for a posture without a support."""

    if posture == "sit":
        return _sit_support(prompt, committed)
    if posture in _HORIZONTAL_POSTURES:
        return _SitSupport(_lie_support(prompt, committed))
    return _SitSupport()


def _sit_on(support: str | None) -> str:
    return f"seated on the {support}" if support else posture_label("sit")


def _floor_legs(support: _SitSupport) -> str:
    return "" if support.cross_legged is False else "cross-legged "


def _sit_end_state(support: _SitSupport) -> str:
    name = support.name
    if not name or (name == "floor" and support.cross_legged is not False):
        return _SIT_END_STATE
    if name in _RAISED_SEATS:
        return (
            f"She ends fully down, seated upright on the {name}, her hips resting on it and her "
            "feet on the ground, torso upright and head clearly lower in the frame than at the "
            "start of the segment."
        )
    return (
        f"She ends fully down, seated {_floor_legs(support)}on the {name}, her hips and legs "
        "resting on it, torso upright and head clearly lower in the frame than at the start of "
        "the segment."
    )


def _sit_hold_motion(support: _SitSupport) -> str:
    name = support.name
    if not name or (name == "floor" and support.cross_legged is not False):
        return _HOLD_MOTION["sit"]
    if name in _RAISED_SEATS:
        return (
            f"The character stays seated upright on the {name}, her hips resting on it and her "
            "feet on the ground, torso upright and head low in the frame at seated height, and "
            "holds this seated pose for the whole segment."
        )
    return (
        f"The character stays seated {_floor_legs(support)}on the {name}, her hips and legs "
        "resting on it, torso upright and head low in the frame at seated height, and holds this "
        "seated pose for the whole segment."
    )


_GENERATED_SIT_END_RE = re.compile(
    r"She ends fully down, seated (?:low and cross-legged on the floor, her hips and legs resting "
    r"on the floor|upright on the [\w-]+, her hips resting on it and her feet on the ground|"
    r"(?:cross-legged )?on the [\w-]+, her hips and legs resting on it), torso upright and head "
    r"clearly lower in the frame than (?:when she stood|at the start of the segment)\."
)
_EARLIER_HOLD_MOTION = (
    "The character stays lying flat on the back on the ground, the whole body horizontal and "
    "the legs extended, and holds this for the whole segment without sitting up or standing up.",
    "The character stays lying face down on the stomach on the ground, the whole body "
    "horizontal, propped on the forearms with the head raised toward the camera, and holds "
    "this for the whole segment without getting up.",
    "The character stays lying on one side on the ground, the whole body horizontal, the head "
    "resting on the bent arm and facing the camera, and holds this for the whole segment "
    "without sitting up or standing up.",
    "The character stays crouching low with the knees deeply bent and holds this for the whole "
    "segment without standing up.",
    "The character stays kneeling on the ground and holds this for the whole segment without "
    "standing up.",
)


def _without_generated_posture_motion(text: str) -> str:
    """Performance without any hold or sit-down end state this module wrote."""

    original = str(text or "")
    cleaned = _GENERATED_SIT_END_RE.sub("", SEAT_HOLD_MOTION_RE.sub("", original))
    for hold in (*_HOLD_MOTION.values(), *_EARLIER_HOLD_MOTION):
        cleaned = cleaned.replace(hold, "")
    return original if cleaned == original else re.sub(r"\s{2,}", " ", cleaned).strip()


_SIT_DESCENT_RE = re.compile(
    r"\b(?:sits?|sitting|sat)\s+(?:back\s+)?down\b|\btakes?\s+a\s+seat\b|\blower(?:s|ed|ing)?\s+(?:herself|himself|themselves|(?:her|his|their)\s+(?:hips|body|bottom|weight))\b|\bbends?\s+(?:her|his|their)\s+knees\b|\bsettl\w*\b[^.]{0,40}\b(?:onto|into|down)\b|\bsinks?\s+(?:down|onto|into)\b|\bdescend\w*",
    re.IGNORECASE,
)
_REMAINS_SEATED_RE = re.compile(
    r"\b(?:remain(?:s|ing)?|stay(?:s|ing)?|still|already|keep(?:s|ing)?)\s+(?:seated|sitting)\b",
    re.IGNORECASE,
)
_STATIC_SEATED_RE = re.compile(r"\b(?:sits|sitting|seated|cross-legged)\b", re.IGNORECASE)


def _frame_is_seated(prompt: Mapping[str, object]) -> bool:
    """Whether the prompt already shows the character seated (not sitting down now)."""

    subject = _without_generated_posture_sentences(
        clean_subject_roles(str(prompt.get("Subject") or ""))
    )
    texts = (
        *(sentence for sentence in _sentences(subject) if _static_detail(sentence)),
        _environment_stance_text(prompt.get("Environment")),
        _camera_stance_text(prompt.get("Camera Language")),
    )
    return any(
        _STATIC_SEATED_RE.search(text) and not _SIT_DESCENT_RE.search(text) for text in texts
    )


_STANCE_ADVERBS = (
    r"(?:\s+(?:cross-legged|upright|comfortably|quietly|calmly|still|alone|down|back|straight|"
    r"low|tall|together|sideways|flat))*"
)
_ENV_STANCE_RE = re.compile(
    _CHARACTER_STANCE_RE.pattern
    + rf"(?P<adv>{_STANCE_ADVERBS})"
    + r"(?:\s+(?P<prep>on|onto|upon|atop|in|at|beside|by|near|next\s+to)\b"
    + r"(?:\s+(?P<art>a|an|the)\b)?)?",
    re.IGNORECASE,
)


def _environment_without_stance(
    environment: str, posture: str | None, support: str | None = None
) -> str:
    """Strip initial stance verbs from the Environment caption when they conflict with a committed
    posture while preserving the scene location and any seating support."""

    if posture in (None, "stand") or not environment:
        return environment
    family = _POSTURE_FAMILY.get(posture or "")

    def rewrite(match: re.Match[str]) -> str:
        if _verb_family(match["verb"]) == family:
            if family not in _SUPPORTED_FAMILIES or not support:
                return match.group(0)
            stated = _last_support(environment[match.start("verb") :].split(".", 1)[0])
            if not stated or stated == support:
                return match.group(0)
            if match["prep"] and match["art"]:
                opening = match.start() == 0 or environment[: match.start()].rstrip()[-1:] in ".!?"
                return match["art"].capitalize() if opening else match["art"].lower()
        plural = (
            match["who"].casefold() == "they" or (match["aux"] or "").strip().casefold() == "are"
        )
        tail = "".join(f" {part}" for part in (match["prep"], match["art"]) if part)
        return f"{match['who']} {'are' if plural else 'is'}{tail}"

    return _ENV_STANCE_RE.sub(rewrite, environment)


def _camera_without_stance(camera: str, posture: str | None, support: str | None = None) -> str:
    """Drop a Camera Language stance clause ("..., seated cross-legged on a rug") that disagrees."""

    family = _POSTURE_FAMILY.get(posture or "")
    if family is None or not camera:
        return camera

    def keep(match: re.Match[str]) -> str:
        if _verb_family(match["verb"]) == family:
            stated = _last_support(match["clause"])
            if family not in _SUPPORTED_FAMILIES or not support or not stated or stated == support:
                return match.group(0)
        return ""

    sentences = _sentences(camera)
    kept = [
        _CAMERA_STANCE_CLAUSE_RE.sub(keep, sentence)
        if _CAMERA_PERSON_RE.search(sentence)
        else sentence
        for sentence in sentences
    ]
    rewritten = camera if kept == sentences else " ".join(kept)
    return _environment_without_stance(rewritten, posture, support)


def _without_released_posture(prompt: dict[str, object]) -> dict[str, object]:
    """Strip residual committed-posture constraint text from a prompt when the posture is released."""

    info = prompt.get("Additional Information")
    if isinstance(info, str) and POSTURE_STATE_MARKER in info:
        kept = _without_posture_state_constraint(info).strip()
        if not kept or kept.rstrip(".").strip().casefold() == "none":
            kept = "None"
        elif kept[-1] not in ".!?。！？":
            kept += "."
        prompt["Additional Information"] = kept
    subject = prompt.get("Subject")
    if isinstance(subject, str) and _GENERATED_POSTURE_SENTENCE.search(subject):
        prompt["Subject"] = _without_generated_posture_sentences(subject)
    performance = prompt.get("Performance")
    if isinstance(performance, str) and performance:
        prompt["Performance"] = _without_generated_posture_motion(performance)
    return prompt


def apply_body_posture(
    prompt: Mapping[str, object],
    state: BodyPostureState | None,
    *,
    transition: bool = False,
) -> dict[str, object]:
    """Apply the committed posture and support across prompt fields as an authoritative constraint,
    replacing prior posture text and conflicting baseline stance wording."""

    result: dict[str, object] = dict(prompt)
    if state is None or not state.active:
        return _without_released_posture(result) if transition else result
    support = _posture_support(result, state.posture, state.support)
    already_seated = (
        state.posture == "sit"
        and _frame_is_seated(result)
        and not _RENDERED_STAND.search(str(result.get("Performance") or ""))
    )
    if state.posture == "baseline_stand":
        for field in ("Performance", "Additional Information"):
            if result.get(field):
                result[field] = _without_standing_scaffold(str(result[field]))
    label = _sit_on(support.name) if state.posture == "sit" else posture_label(state.posture)
    constraint = (
        f"{POSTURE_STATE_MARKER} the character is {label} and "
        "that posture is held continuously for the whole segment."
    )
    if state.posture != "baseline_stand":
        constraint += f" {_HELD_TO_THE_END}"
    if state.horizontal:
        constraint += (
            " Adjust the framing only as far as needed to keep the whole body inside the "
            "frame in this posture; keep the camera otherwise locked, at the same distance "
            "and angle, with no cuts."
        )
    existing = _without_posture_state_constraint(str(result.get("Additional Information") or ""))
    result["Additional Information"] = (
        f"{existing.rstrip('.')}. {constraint}"
        if existing and existing.casefold() != "none"
        else constraint
    )
    if result.get("Subject"):
        result["Subject"] = resolve_posture_subject(
            str(result["Subject"]), state, support=support.name
        )
    if state.posture == "baseline_stand":
        for field in ("Environment", "Performance"):
            if result.get(field):
                result[field] = _release_baseline_rest(str(result[field]))
    if result.get("Environment"):
        result["Environment"] = _environment_without_stance(
            str(result["Environment"]), state.posture, support.name
        )
    if state.horizontal:
        result["Camera Language"] = _HORIZONTAL_CAMERA
    elif result.get("Camera Language"):
        result["Camera Language"] = _camera_without_stance(
            str(result["Camera Language"]), state.posture, support.name
        )
    original_performance = str(result.get("Performance") or "")
    performance = _without_generated_posture_motion(original_performance)
    rendered = _RENDERED_POSTURE.get(state.posture or "")
    already_moving = (
        (rendered is not None and rendered.search(performance))
        or (state.horizontal and _RENDERED_LYING.search(performance))
        or (state.posture == "sit" and _SIT_DESCENT_RE.search(performance))
    )
    if (not transition or already_seated) and not already_moving:
        if state.posture == "sit":
            hold = _sit_hold_motion(support)
        elif state.horizontal:
            hold = _lie_hold_motion(state.posture or "", support.name)
        else:
            hold = _HOLD_MOTION[state.posture or ""]
        result["Performance"] = f"{hold} {performance.strip()}".strip()
    elif (
        state.posture == "sit"
        and performance.strip()
        and (
            _SIT_DESCENT_RE.search(performance)
            or _GENERATED_SIT_END_RE.search(original_performance)
            or (transition and not already_seated and not _REMAINS_SEATED_RE.search(performance))
        )
    ):
        result["Performance"] = f"{performance.strip()} {_sit_end_state(support)}"
    elif "Performance" in result:
        result["Performance"] = performance
    return result


_SIT_END_STATE = (
    "She ends fully down, seated low and cross-legged on the floor, her hips and legs resting on the "  # noqa: E501
    "floor, torso upright and head clearly lower in the frame than at the start of the segment."
)

_HORIZONTAL_CAMERA = (
    "The locked-off wide shot keeps the character's whole body inside the frame at all times; "
    "the camera remains static with no cuts."
)

_HOLD_MOTION = {
    "lie_supine": (
        "The character stays lying flat on the back on the ground, the whole body horizontal "
        "and the legs extended, and holds this lying pose for the whole segment."
    ),
    "lie_prone": (
        "The character stays lying face down on the stomach on the ground, the whole body "
        "horizontal, propped on the forearms with the head raised toward the camera, and holds "
        "this lying pose for the whole segment."
    ),
    "lie_on_side": (
        "The character stays lying on one side on the ground, the whole body horizontal, the "
        "head resting on the bent arm and facing the camera, and holds this lying pose for the "
        "whole segment."
    ),
    "crouch": (
        "The character stays crouching low with the knees deeply bent and holds this crouch for "
        "the whole segment."
    ),
    "kneel": (
        "The character stays kneeling on the ground and holds this kneeling pose for the whole "
        "segment."
    ),
    "sit": (
        "The character stays seated cross-legged on the floor, her hips and legs resting on the "
        "floor, torso upright and head low in the frame at seated height, and holds this seated "
        "pose for the whole segment."
    ),
    "baseline_stand": ("The character stays standing upright and holds a steady standing pose."),
}


_SEATED_CONTACT_SENTENCE = re.compile(
    r"^(?![^.!?]*\b(?:holds?|holding|grips?|gripping|carr\w+|clutch\w*)\b)"
    r"(?:(?:her|his|their)\s+(?:[\w-]+\s+){0,2}?(?:hands?|palms?|fingers?|arms?|elbows?|forearms?|"
    r"legs?|feet|foot|knees?)\b[^.!?]*\b(?:ankles?|knees?|laps?|thighs?|shins?|crossed\s+legs|"
    r"cross-legged)\b"
    r"|(?:her|his|their)\s+(?:legs|ankles|feet)\s+"
    r"(?:(?:are|remain|remains|stay|stays)\s+)?crossed\b"
    r"|(?:she|he|they)\s+(?:is\s+|are\s+)?(?:sits?|sitting|seated)\b[^.!?]*\bcross-legged\b)"
    r"[^.!?]*[.!?]?$",
    re.IGNORECASE,
)


def _without_seated_contact(subject: str) -> str:
    sentences = [s.strip() for s in re.split(r"(?<=[.!?。！？])\s+", subject) if s.strip()]
    kept = [s for s in sentences if not _SEATED_CONTACT_SENTENCE.match(s)]
    return " ".join(kept) if len(kept) != len(sentences) else subject


def _lie_hold_motion(posture: str, support: str | None) -> str:
    """The lying hold on the support a lying sentence names (a sofa, a bed, a rug)."""

    hold = _HOLD_MOTION[posture]
    if not support or support in ("floor", "ground"):
        return hold
    return hold.replace(" on the ground,", f" on the {support},", 1)


SEAT_HOLD_MOTION_RE = re.compile(
    r"The character stays seated (?:upright |cross-legged )?on the [\w-]+, her hips "
    r"(?:resting on it and her feet on the ground|and legs resting on (?:it|the floor)), "
    r"torso upright and head (?:clearly lower in the frame than when standing, and holds this "
    r"for the whole segment without standing up|low in the frame at seated height, and holds "
    r"this seated pose for the whole segment)\."
    + "".join(
        "|"
        + re.escape(_HOLD_MOTION[posture]).replace(
            re.escape(" on the ground,"), r" on the [\w-]+,", 1
        )
        for posture in sorted(_HORIZONTAL_POSTURES)
    )
)


def resolve_posture_subject(
    subject: str, state: BodyPostureState | None, *, support: str | None = None
) -> str:
    """Align static Subject text with the committed posture by dropping conflicting baseline sentences
    and writing the posture sentence once."""

    resolved = str(subject or "").strip()
    if not resolved or state is None or not state.active:
        return resolved
    if support is None:
        support = _posture_support({"Subject": resolved}, state.posture, state.support).name
    resolved = _without_generated_posture_sentences(resolved)
    if state.posture == "baseline_stand":
        resolved = _release_baseline_rest(resolved)
    resolved = _drop_conflicting_pose_claims(resolved, state.posture, support=support)
    if state.posture != "sit":
        resolved = _without_seated_contact(resolved)
    resolved = _identity_stance_for(resolved, state.posture)
    label = _sit_on(support) if state.posture == "sit" else posture_label(state.posture)
    sentence = f"The character is {label} and holds that posture."
    separator = "" if not resolved or resolved.endswith((".", "!", "?")) else "."
    return re.sub(r"\s{2,}", " ", f"{resolved}{separator} {sentence}").strip()


_STANCE_SENTENCE = re.compile(
    r"^(?P<subject>(?:she|he|they|the character|the subject|the woman|the man))\s+"
    r"(?:stands?|sits?|lies|reclines?)\b(?P<rest>.*)$",
    re.IGNORECASE | re.DOTALL,
)
_STANCE_APPEARANCE = re.compile(
    r"\b(?:in|wearing)\s+(?:a|an|the|her|his|their)?\s*(?P<look>[^.]*?"
    r"\b(?:dress|shirt|blouse|coat|jacket|hat|skirt|suit|sweater|hoodie|jeans|shorts|"
    r"uniform|gown|apron|scarf|glasses|sunglasses|top|outfit|clothes|t-shirt)\b[^.]*)",
    re.IGNORECASE,
)


def _without_stance(sentence: str) -> str | None:
    """The sentence's appearance with its stance removed; None if nothing is left."""

    match = _STANCE_SENTENCE.match(sentence)
    if match is None:
        return sentence
    look = _STANCE_APPEARANCE.search(match.group("rest"))
    if look is None:
        return None
    wears = "wears" if match.group("subject").lower() not in ("they",) else "wear"
    return f"{match.group('subject')} {wears} {look.group(0).split(None, 1)[1].rstrip('.')}."


_IDENTITY_STANCE = re.compile(
    r"^(?P<head>[^.]*?)\b(?P<verb>stands|standing)\b(?P<tail>(?:\s+(?:facing|indoors|outdoors|upright|straight|"
    r"tall|still|alone|in\s+a|in\s+front|against|at\s+the)\b)?[^.]*\.)",
    re.IGNORECASE,
)
_STANCE_VERB = {
    "sit": ("sits", "sitting"),
    "crouch": ("crouches", "crouching"),
    "kneel": ("kneels", "kneeling"),
    "lie_supine": ("lies on her back", "lying on her back"),
    "lie_prone": ("lies face down", "lying face down"),
    "lie_on_side": ("lies on one side", "lying on one side"),
}


def _identity_stance_for(subject: str, posture: str | None) -> str:
    """The first sentence's "stands" rewritten to the committed posture's verb (first sentence only)."""  # noqa: E501

    verbs = _STANCE_VERB.get(posture or "")
    if verbs is None or not subject:
        return subject
    first, sep, rest = subject.partition(". ")
    match = _IDENTITY_STANCE.match(first + ("." if not first.endswith(".") else ""))
    if match is None or re.match(r"^(?:she|he|they|the character)\b", first, re.IGNORECASE):
        return subject
    word = verbs[0] if match.group("verb").lower() == "stands" else verbs[1]
    start, end = match.span("verb")
    rewritten = first[:start] + word + first[end:]
    return rewritten + (sep + rest if sep else "")


_STATIVE_STANCE_SENTENCE = re.compile(
    r"^(?P<subject>she|he|they|the character|the subject|the woman|the man)\s+(?:is|are)\s+"
    r"(?P<verb>seated|sitting|standing|lying|reclining|kneeling|crouching)\b(?P<rest>.*)$",
    re.IGNORECASE | re.DOTALL,
)
_BODY_SUPPORT_SENTENCE = re.compile(
    r"^(?:her|his|their)\s+(?:body|hips|bottom|weight)\b[^.]*\b(?:supported\s+by|"
    r"rest(?:s|ing)?\s+on)\b[^.]*\b(?:as|while)\s+(?:she|he|they)\s+(?:is\s+|are\s+)?"
    r"(?P<verb>sits?|sitting|seated|stands?|standing|lies|lying|kneels?|kneeling|"
    r"crouch(?:es)?|crouching)\b",
    re.IGNORECASE,
)
_SEATED_LIMBS_RE = re.compile(
    r"\bin\s+(?:her|his|their)\s+lap\b|\bcross-legged\b|\bcrossed\s+(?:legs|ankles)\b|"
    r"\b(?:legs|ankles|feet)\s+(?:(?:are|remain|remains|stay|stays)\s+)?crossed\b|"
    r"\bnear\s+(?:her|his|their)\s+(?:crossed\s+)?(?:ankles|feet)\b",
    re.IGNORECASE,
)
_HOLDS_OR_WEARS_RE = re.compile(
    r"\b(?:holds?|holding|carr(?:y|ies|ying)|grips?|gripping|wears?|wearing|dressed)\b",
    re.IGNORECASE,
)
def _on_other_support(sentence: str, posture: str | None, support: str | None) -> bool:
    """A seated or lying sentence that names a support other than the committed one."""

    if _POSTURE_FAMILY.get(posture or "") not in _SUPPORTED_FAMILIES or not support:
        return False
    stated = _last_support(sentence)
    return stated is not None and stated != support


def _drop_conflicting_pose_claims(
    subject: str, posture: str | None, *, support: str | None = None
) -> str:
    """Drop pose sentences that disagree with the committed posture or its support."""

    agreement = _POSTURE_AGREEMENT.get(posture or "")
    family = _POSTURE_FAMILY.get(posture or "")
    kept = []
    for sentence in _sentences(subject):
        bare = _bare(sentence)
        marker = sentence[: len(sentence) - len(bare)]
        stance_claim = _STANCE_CLAIM_RE.search(bare)
        if stance_claim or _FACING_CLAIM_RE.search(bare):
            if agreement is not None and agreement.search(bare):
                if not _on_other_support(bare, posture, support):
                    kept.append(sentence)
            elif (
                not stance_claim
                and posture in _KEEPS_FACING
                and _stance_family(bare) in (None, family)
            ):
                kept.append(sentence)
            continue
        if _STANCE_SENTENCE.match(bare) and not (agreement is not None and agreement.search(bare)):
            rewritten = _without_stance(bare)
            if rewritten:
                kept.append(marker + rewritten)
            continue
        stance = _STATIVE_STANCE_SENTENCE.match(bare) or _BODY_SUPPORT_SENTENCE.match(bare)
        if stance is not None and family is not None and _verb_family(stance["verb"]) != family:
            look = (
                _STANCE_APPEARANCE.search(stance["rest"])
                if stance.re is _STATIVE_STANCE_SENTENCE
                else None
            )
            hold = _OBJECT_HOLD_RE.search(bare)
            if look is not None:
                wears = "wear" if stance["subject"].casefold() == "they" else "wears"
                kept.append(
                    f"{marker}{stance['subject']} {wears} "
                    f"{look.group(0).split(None, 1)[1].rstrip('.')}."
                )
            elif hold is not None and stance.re is _STATIVE_STANCE_SENTENCE:
                holds = "hold" if stance["subject"].casefold() == "they" else "holds"
                kept.append(
                    f"{marker}{stance['subject']} {holds} {bare[hold.end() :].strip().rstrip('.')}."
                )
            elif hold is not None:
                kept.append(sentence)
            continue
        if _on_other_support(bare, posture, support) and not _HOLDS_OR_WEARS_RE.search(bare):
            continue
        if (
            family not in (None, "sit")
            and _SEATED_LIMBS_RE.search(bare)
            and not _HOLDS_OR_WEARS_RE.search(bare)
        ):
            continue
        kept.append(sentence)
    resolved = " ".join(kept)
    if agreement is None:
        return resolved
    return _strip_disagreeing_pose_clauses(resolved, agreement)


def _strip_disagreeing_pose_clauses(subject: str, agreement: re.Pattern[str]) -> str:
    """Strip pose clauses that contradict the committed posture while preserving sentences that already
    match it."""

    for pattern in _POSE_CLAUSE_RES:
        # One pass per pattern: dropping a clause never invalidates offsets that
        # a later match in the same string still relies on.
        subject = pattern.sub(
            lambda match: match.group(0) if agreement.search(match.group(0)) else "",
            subject,
        )
    return re.sub(r"\s{2,}", " ", subject).strip()


def _without_posture_state_constraint(value: str) -> str:
    if POSTURE_STATE_MARKER not in value:
        return value
    kept = [
        part.strip()
        for part in value.split(". ")
        if POSTURE_STATE_MARKER not in part
        and not _NO_POSTURE_SENTENCE.search(part)
        and not _POSTURE_CONSTRAINT_TAIL.match(part.strip())
    ]
    return ". ".join(part for part in kept if part).strip()


_FAMILY_WORDS = (
    ("sit", re.compile(r"\b(?:sits?|sitting|seated|cross-legged)\b", re.IGNORECASE)),
    ("lie", re.compile(r"\b(?:lies|lying|reclin\w*)\b", re.IGNORECASE)),
    ("kneel", re.compile(r"\b(?:kneels?|kneeling)\b", re.IGNORECASE)),
    ("crouch", re.compile(r"\b(?:crouch(?:es|ing)?|squat(?:s|ting)?)\b", re.IGNORECASE)),
    ("stand", re.compile(r"\b(?:stands?|standing)\b", re.IGNORECASE)),
)
_ACTION_SENTENCE_RE = re.compile(
    r"\b(?:waves?|waving|reach(?:es|ing)?|picks?\s+up|lifts?|lifting|raises?|raising|nods?|"
    r"nodding|steps?\s+(?:forward|back|to|aside)|walks?|walking|claps?|clapping|points?|"
    r"pointing|spins?|jumps?|dances?|dancing|turns?\s+(?:her|his|their|around|to|toward)|"
    r"shakes?|bows?|stands?\s+up|sits?\s+down|lies\s+down|gets?\s+up|rises?|lowers?|bends?)\b",
    re.IGNORECASE,
)
_OBJECT_HOLD_RE = re.compile(
    r"\b(?:holds?|holding|grips?|gripping|carr(?:y|ies|ying)|clutch(?:es|ing)?|"
    r"cradl(?:e|es|ing))\b(?!\s+(?:nothing|no)\b)",
    re.IGNORECASE,
)
_MOTION_MARKERS_RE = re.compile(
    r"\b(?:then|while|before|after|until|once|slowly|repeatedly|gradually|quickly|again|"
    r"being|begins?|starts?|continues?|uncross\w*|drum\w*|pluck\w*|taps?|tapping|shift\w*|"
    r"sway\w*|rock(?:s|ing)\b|fidget\w*|swing\w*|upward|downward|toward\s+(?:her|his|their)\s+"
    r"(?:chest|head|face|mouth|lap|ankles?|knees?)|from\s+(?:her|his|their)\s+lap)\b"
    r"|\band\s+(?!(?:her|his|their|its|the|a|an|both|one)\b)[a-z]+(?:s|es)\b",
    re.IGNORECASE,
)


def _static_detail(sentence: str) -> bool:
    return not _ACTION_SENTENCE_RE.search(sentence) and not _MOTION_MARKERS_RE.search(sentence)


def _stance_family(text: str) -> str | None:
    return next((family for family, words in _FAMILY_WORDS if words.search(text)), None)


def subject_pronouns(subject: str) -> tuple[str, str, str]:
    """(subject pronoun, its "is" or "are", possessive) for sentences about the character."""

    return _pronouns(subject)


def _pronouns(subject: str) -> tuple[str, str, str]:
    """(subject pronoun, its "is", possessive) for generated sentences."""

    text = clean_subject_roles(subject)
    if re.search(r"\b(?:she|her|hers|herself|woman|girl|lady)\b", text, re.IGNORECASE):
        return "She", "is", "Her"
    if re.search(r"\b(?:he|his|him|himself|man|boy)\b", text, re.IGNORECASE):
        return "He", "is", "His"
    if re.search(r"\b(?:they|their|them)\b", text, re.IGNORECASE):
        return "They", "are", "Their"
    return "The character", "is", "The character's"


__all__ = [
    "POSTURE_STATE_MARKER",
    "BodyPostureState",
    "apply_body_posture",
    "confirm_body_posture",
    "infer_body_posture_from_render",
    "posture_from_constraint",
    "posture_label",
    "resolve_posture_subject",
    "subject_pronouns",
    "update_body_posture",
]
