"""Deterministic persistent-appearance state shared by Recap runtimes."""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass

from ..language import command_text

_ACCESSORY_TERMS = {
    "eyewear": ("eyewear", r"\b(?:eyewear|glasses|eyeglasses|spectacles|sunglasses|goggles?|monocle)\b"),
    "face_mask": ("face mask", r"\b(?:face\s+mask|facemask|mask|veil)\b"),
    "headwear": ("hat or headwear", r"\b(?:hat|cap|bonnet|helmet|headwear|headpiece|tiara|crown)\b"),
    "watch": ("watch", r"\bwatch\b"),
    "necklace": ("necklace", r"\bnecklace\b"),
    "earrings": ("earrings", r"\bearrings?\b"),
    "bracelet": ("bracelet or wristband", r"\b(?:bracelet|bangle|wristband)\b"),
    "ring": ("ring", r"\bring\b"),
    "brooch": ("brooch", r"\bbrooch\b"),
    "hair_accessory": (
        "hair tie, hair clip, headband, or hairpin",
        r"\b(?:hair\s+(?:tie|clip|pin|band)|headband|hairband)\b",
    ),
    "gloves": ("gloves", r"\bgloves?\b"),
    "headphones": ("headphones", r"\b(?:headphones?|earphones?|earbuds?|headset|earmuffs?)\b"),
    "scarf": ("scarf", r"\b(?:scarf|scarves|neckerchief|bandana|headscarf)\b"),
    "necktie": ("necktie or bow tie", r"\b(?:neck\s*tie|necktie|bow\s*tie)\b"),
    "bag": ("bag", r"\b(?:backpack|rucksack|handbag|purse|shoulder\s+bag|crossbody\s+bag|tote)\b"),
    "belt": ("belt", r"\bbelt\b"),
    "badge": ("badge or pin", r"\b(?:name\s+badge|badge|lanyard|pin)\b"),
    "outerwear": ("outerwear", r"\b(?:outerwear|raincoat|overcoat|coat|jacket|parka|windbreaker)\b"),
    "upper_body_garment": ("upper-body garment", r"\b(?:shirt|blouse|top|sweater|hoodie|vest)\b"),
    "lower_body_garment": ("lower-body garment", r"\b(?:trousers|pants|jeans|skirt|shorts|leggings)\b"),
    "full_body_garment": ("full-body garment", r"\b(?:dress|robe|uniform|costume|outfit)\b"),
    "apron": ("apron", r"\bapron\b"),
    "footwear": ("footwear", r"\b(?:footwear|shoes?|boots?|sneakers?|sandals?)\b"),
}
_GARMENT_KINDS = frozenset(
    {
        "outerwear",
        "upper_body_garment",
        "lower_body_garment",
        "full_body_garment",
        "apron",
        "footwear",
    }
)
_REMOVE_BEFORE_NOUN = r"(?:take|takes|taking|took)\s+off|remov(?:e|es|ed|ing)"
_WEAR_BEFORE_NOUN = r"(?:put|puts|putting)\s+on|wear(?:s|ing)?"
_NEGATION_SUFFIX = re.compile(r"(?:do\s+not|don't|not|never)\s*$", re.IGNORECASE)
_STEP_SPLIT = re.compile(r"\band\s+then\b|\bthen\b", re.IGNORECASE)
_CLAUSE_SPLIT = re.compile(r"(?<=[!?;,])")
_POLITE_REQUEST = re.compile(r"^\s*(?:can|could|would|will)\s+you\b", re.IGNORECASE)
_NOT_A_REQUEST = re.compile(
    r"^\s*(?:are|is|were|was)\s+(?:you|she|he|they|it)\s+(?:still\s+)?"
    r"(?:wearing|sitting|seated|standing|lying|kneeling|crouching)\b"
    r"|^\s*(?:did|have|has)\s+you\b"
    r"|\b(?:do|does)\s+(?:glasses|hats?|it|that|this)\s+(?:suit|look)\b",
    re.IGNORECASE,
)
_ACCESSORY_STATE_MARKER = "Current accessory state overrides earlier baseline appearance wording:"


@dataclass(frozen=True)
class AppearancePersistencePolicy:
    """Control which explicit posture, accessory, or garment changes persist after an action hold ends
    (`True` to retain the change, `False` to revert to the baseline)."""

    persist_accessories: bool = True
    persist_garments: bool = True
    persist_postures: bool = True
    transient_hold_seconds: float | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.persist_accessories, bool):
            raise TypeError("persist_accessories must be bool")
        if not isinstance(self.persist_garments, bool):
            raise TypeError("persist_garments must be bool")
        if not isinstance(self.persist_postures, bool):
            raise TypeError("persist_postures must be bool")
        if self.transient_hold_seconds is not None:
            if isinstance(self.transient_hold_seconds, bool) or not isinstance(
                self.transient_hold_seconds, (int, float)
            ):
                raise TypeError("transient_hold_seconds must be a number or None")
            if not 0 < float(self.transient_hold_seconds) <= 30:
                raise ValueError("transient_hold_seconds must be in (0, 30]")
            object.__setattr__(self, "transient_hold_seconds", float(self.transient_hold_seconds))

    def persists(self, kind: str) -> bool:
        return self.persist_garments if kind in _GARMENT_KINDS else self.persist_accessories


@dataclass(frozen=True)
class AccessoryFeedback:
    """Committed worn state for supported wearable slots, where `phrases` maps worn slots to
    replacement item descriptions."""

    states: tuple[tuple[str, bool], ...] = ()
    phrases: tuple[tuple[str, str], ...] = ()

    def __post_init__(self) -> None:
        normalized: dict[str, bool] = {}
        for kind, present in self.states:
            if kind not in _ACCESSORY_TERMS:
                raise ValueError(f"unsupported accessory kind: {kind!r}")
            if not isinstance(present, bool):
                raise TypeError("accessory state must be bool")
            normalized[kind] = present
        phrase_map: dict[str, str] = {}
        for kind, phrase in self.phrases:
            if kind not in _ACCESSORY_TERMS:
                raise ValueError(f"unsupported accessory kind: {kind!r}")
            text = " ".join(str(phrase or "").split())
            if normalized.get(kind) is True and text:
                phrase_map[kind] = text[:80]
        object.__setattr__(self, "states", tuple(sorted(normalized.items())))
        object.__setattr__(self, "phrases", tuple(sorted(phrase_map.items())))

    def as_dict(self) -> dict[str, bool]:
        return dict(self.states)

    def phrase_dict(self) -> dict[str, str]:
        return dict(self.phrases)


def _clause_is_not_a_request(clause: str) -> bool:
    """True for an opinion, a status question, or the past. Polite requests stay."""

    text = clause.strip()
    if not text or _POLITE_REQUEST.search(text):
        return not text
    return _NOT_A_REQUEST.search(text) is not None


def accessory_request_text(text: str) -> str:
    """Extract clauses that express a wearable put-on or removal request, excluding questions about
    appearance or state."""

    return " ".join(
        clause
        for clause in _CLAUSE_SPLIT.split(command_text(text))
        if not _clause_is_not_a_request(clause)
    )


_BARE_WEAR = re.compile(
    r"^\s*(?:put(?:\s+it)?\s+back\s+on|puts?\s+it\s+back\s+on)\s*$",
    re.IGNORECASE,
)
_GENERIC_WEAR_TOKEN = frozenset({"coat", "jacket", "shirt", "pants", "skirt", "shoes", "shoe"})
_SPEECH_GAP = r"[^,;|]"


def _action_steps(text: str) -> list[str]:
    """Split a wearable request into ordered steps on sequence markers and sentence breaks."""

    return [piece.strip() for piece in _STEP_SPLIT.split(text) if piece.strip()] or [text.strip()]


def _worn_phrase(noun: str, snippet: str) -> str:
    """The noun phrase a sentence actually put on, when it is more specific than the slot label."""

    found = re.search(
        rf"\b((?:a|an|the|her|his|their)\s+(?:pair\s+of\s+)?(?:[A-Za-z]+\s+){{0,3}}(?:{noun}))\b",
        snippet,
        flags=re.IGNORECASE,
    )
    if found is None:
        return ""
    phrase = " ".join(found.group(1).split())
    words = [
        word
        for word in phrase.split()
        if word.casefold() not in {"a", "an", "the", "her", "his", "their", "of"}
    ]
    if not words or (len(words) == 1 and words[0].casefold() in _GENERIC_WEAR_TOKEN):
        return ""
    return phrase


def _wear_phrase(noun: str, step: str) -> str:
    """The item a wear step names when it is not the slot's generic word."""

    tokens = [match.group(0) for match in re.finditer(noun, step, flags=re.IGNORECASE)]
    if not tokens:
        return ""
    token = tokens[-1].strip()
    return "" if token.casefold() in _GENERIC_WEAR_TOKEN else token


def _transitions_in(step: str, noun: str) -> list[tuple[int, bool]]:
    patterns = (
        (rf"(?:{_REMOVE_BEFORE_NOUN}){_SPEECH_GAP}{{0,24}}?(?:{noun})", False),
        (rf"(?:{noun})\s+(?:(?:is|are|was|were)\s+)?(?:back\s+)?(?:off|removed)", False),
        (rf"(?:{_WEAR_BEFORE_NOUN}){_SPEECH_GAP}{{0,24}}?(?:{noun})", True),
        (rf"(?:{noun})\s+(?:(?:is|are|was|were)\s+)?(?:back\s+)?(?:on|worn)", True),
    )
    found: list[tuple[int, bool]] = []
    for pattern, present in patterns:
        found.extend(
            (match.start(), present)
            for match in re.finditer(pattern, step, flags=re.IGNORECASE)
            if not _NEGATION_SUFFIX.search(step[max(0, match.start() - 16) : match.start()])
        )
    return found


def _baseline_wears(kind: str, baseline_subject: str) -> bool:
    """Return True if the baseline Subject description indicates the specified wearable is already
    worn, ignoring negated mentions."""

    _label, noun = _ACCESSORY_TERMS[kind]
    absent = r"(?:\b(?:without|no|not\s+wearing|lacks?)\s+(?:\w+\s+){0,3})"
    for match in re.finditer(noun, baseline_subject or "", flags=re.IGNORECASE):
        before = baseline_subject[max(0, match.start() - 40) : match.start()]
        if not re.search(absent + r"$", before, flags=re.IGNORECASE):
            return True
    return False


def accessory_transition_kinds(
    previous: AccessoryFeedback | None,
    current: AccessoryFeedback | None,
    *,
    baseline_subject: str = "",
) -> tuple[str, ...]:
    """Return non-garment accessory kinds whose committed worn state changed between turns to trigger
    physical reach animations."""

    before = previous.as_dict() if previous is not None else {}
    after = current.as_dict() if current is not None else {}
    kinds = []
    for kind, present in sorted(after.items()):
        if kind in _GARMENT_KINDS or before.get(kind) == present:
            continue
        if present and kind not in before and _baseline_wears(kind, baseline_subject):
            continue
        kinds.append(kind)
    return tuple(kinds)


def update_accessory_feedback(
    previous: AccessoryFeedback | None,
    text: str,
    *,
    policy: AppearancePersistencePolicy | None = None,
) -> AccessoryFeedback:
    """Apply persisted put-on/remove transitions selected by package policy."""

    states = previous.as_dict() if previous is not None else {}
    phrases = previous.phrase_dict() if previous is not None else {}
    resolved_policy = policy or AppearancePersistencePolicy()
    if not isinstance(resolved_policy, AppearancePersistencePolicy):
        raise TypeError("policy must be an AppearancePersistencePolicy")
    source = accessory_request_text(text)
    last_kind = ""
    for step in _action_steps(source):
        chosen: dict[str, tuple[int, bool]] = {}
        step_phrases: dict[str, str] = {}
        for kind, (_label, noun) in _ACCESSORY_TERMS.items():
            if not resolved_policy.persists(kind):
                continue
            transitions = _transitions_in(step, noun)
            if not transitions:
                continue
            position, present = max(transitions, key=lambda item: item[0])
            chosen[kind] = (position, present)
            if present:
                phrase = _wear_phrase(noun, step)
                if phrase:
                    step_phrases[kind] = phrase
        if not chosen and _BARE_WEAR.search(step) and last_kind:
            if resolved_policy.persists(last_kind):
                states[last_kind] = True
            continue
        for kind, (_position, present) in chosen.items():
            states[kind] = present
            if present and kind in step_phrases:
                phrases[kind] = step_phrases[kind]
            elif not present:
                phrases.pop(kind, None)
        if chosen:
            last_kind = max(chosen.items(), key=lambda item: item[1][0])[0]
    return AccessoryFeedback(tuple(states.items()), tuple(phrases.items()))


_RENDER_WEAR = (
    r"\b(?:puts?|putting|slips?|slipping|pulls?|pulling|places?|placing|fits?|fitting|"
    r"settles?|settling|wraps?|wrapping|ties?|tying|drapes?|draping|dons?|donning)\b"
    r"(?:\s+on)?"
)
_RENDER_REMOVE = (
    r"\b(?:takes?|taking|pulls?|pulling|slips?|slipping|lifts?|lifting)\b[^.;]{0,40}?\boff\b"
    r"|\b(?:removes?|removing|unties?|untying|unwraps?|unwrapping|unclasps?|unclasping|"
    r"unhooks?|unhooking|unfastens?|unfastening|unbuckles?|unbuckling)\b"
)
_RENDER_REMOVE_PRONOUN = (
    r"\b(?:removes?|removing|unclasps?|unclasping|unhooks?|unhooking|unfastens?|"
    r"unfastening|unbuckles?|unbuckling|takes?\s+off|taking\s+off|pulls?\s+off|slips?\s+off)"
)
_ON_THE_BODY = (
    r"(?:\b(?:over|on|onto|around|across|behind)\s+(?:both\s+)?(?:her|his|their|its)\s+"
    r"(?:left\s+|right\s+)?"
    r"(?:ears?|eyes|face|head|hair|neck|shoulders?|wrists?|fingers?|hands|chest|waist|feet|nose)\b"
    r"|\b(?:over|on|onto|around)\s+both\s+(?:ears?|eyes|shoulders?|wrists?)\b"
    r"|\bon\s*$|\bon\b(?=\s*[.;,]))"
)
_RENDER_WEAR_SPAN = r"(?:(?!\boff\b)[^.;]){0,48}?"
_RENDER_REMOVE_SPAN = (
    r"(?:(?!\b(?:puts?|putting|slips?|slipping|places?|placing|fits?|fitting|"
    r"settles?|settling|wraps?|wrapping|ties?|tying|drapes?|draping|dons?|donning)\b)"
    r"[^.;]){0,48}?"
)
_DYNAMIC_SENTENCE = re.compile(r"\(\d+\)\s*\(D\)\s*([^()]*?)(?=\s*\(\d+\)\s*\(|$)", re.S)


def rendered_dynamic_text(subject_raw: str, performance: str) -> str:
    """The turn's own action text: its (D) Subject sentences and Performance."""

    dynamic = " ".join(
        m.group(1).strip() for m in _DYNAMIC_SENTENCE.finditer(str(subject_raw or ""))
    )
    return " ".join(part for part in (dynamic, str(performance or "").strip()) if part)


def rendered_accessory_transitions(
    text: str,
    policy: AppearancePersistencePolicy | None = None,
) -> tuple[dict[str, bool], dict[str, str]]:
    """Kinds this turn's motion actually puts on or takes off, last match wins."""

    policy = policy or AppearancePersistencePolicy()
    found: dict[str, bool] = {}
    phrases: dict[str, str] = {}
    if not text:
        return found, phrases
    for kind, (_label, noun) in _ACCESSORY_TERMS.items():
        if not policy.persists(kind):
            continue
        transitions: list[tuple[int, bool, str]] = []
        for pattern, present in (
            (rf"(?:{_RENDER_REMOVE}){_RENDER_REMOVE_SPAN}(?:{noun})", False),
            (rf"(?:{noun})[^.;]{{0,24}}?\boff\b", False),
            (
                rf"(?:{_RENDER_WEAR}){_RENDER_WEAR_SPAN}(?:{noun})"
                rf"(?=[^.;]*?{_ON_THE_BODY}|\s*[.;,]|\s+(?:to|and|with)\b)",
                True,
            ),
            (
                rf"(?:{noun})[^.;]{{0,60}}?(?:{_RENDER_WEAR})\s+(?:them|it)\b"
                rf"[^.;]{{0,24}}?{_ON_THE_BODY}",
                True,
            ),
            (
                rf"(?:{noun})[^.;]{{0,60}}?(?:{_RENDER_REMOVE_PRONOUN})\s+(?:them|it)\b",
                False,
            ),
        ):
            transitions.extend(
                (match.start(), present, match.group(0) if present else "")
                for match in re.finditer(pattern, text, flags=re.IGNORECASE)
            )
        if not transitions:
            continue
        _position, present, snippet = max(transitions, key=lambda item: item[0])
        found[kind] = present
        if present:
            phrase = _worn_phrase(noun, snippet)
            if phrase:
                phrases[kind] = phrase
    return found, phrases


def infer_accessory_feedback_from_render(
    previous: AccessoryFeedback | None,
    subject_raw: str,
    performance: str,
    *,
    policy: AppearancePersistencePolicy | None = None,
) -> AccessoryFeedback:
    """Infer committed wearable state changes from rendered Subject descriptions for accessory kinds
    not explicitly mentioned in the user's utterance."""

    states = previous.as_dict() if previous is not None else {}
    phrases = previous.phrase_dict() if previous is not None else {}
    resolved_policy = policy or AppearancePersistencePolicy()
    text = rendered_dynamic_text(subject_raw, performance)
    found, rendered_phrases = rendered_accessory_transitions(text, resolved_policy)
    states.update(found)
    for kind, present in found.items():
        if present and kind in rendered_phrases:
            phrases[kind] = rendered_phrases[kind]
        elif not present:
            phrases.pop(kind, None)
    return AccessoryFeedback(tuple(states.items()), tuple(phrases.items()))


def apply_accessory_feedback(
    prompt: Mapping[str, object],
    feedback: AccessoryFeedback | None,
) -> dict[str, object]:
    """Attach final accessory state as an authoritative render constraint."""

    result: dict[str, object] = dict(prompt)
    if feedback is None or not feedback.states:
        return result

    clauses = []
    for kind, present in feedback.states:
        label = _ACCESSORY_TERMS[kind][0]
        if present:
            phrase = feedback.phrase_dict().get(kind, "")
            worn = f"{phrase}, as the {label}," if phrase else f"the {label}"
            clauses.append(f"{worn} is worn securely and remains in its stable worn position")
        else:
            clauses.append(
                f"the {label} is fully off the face or body and must not reappear as worn"
            )
    state = f"{_ACCESSORY_STATE_MARKER} " + "; ".join(clauses) + "."
    existing = _without_accessory_state_constraint(str(result.get("Additional Information") or ""))
    if existing and existing.casefold() != "none":
        state = f"{existing.rstrip('.')}. {state}"
    result["Additional Information"] = state
    return result


def resolve_accessory_subject(
    subject: str,
    feedback: AccessoryFeedback | None,
) -> str:
    """State every committed worn or removed wearable as an explicit Subject sentence.

    Earlier baseline wording is left in place: the ``Additional Information`` constraint states that
    the committed state overrides it, so no prose is rewritten here.
    """

    resolved = str(subject or "").strip()
    if not resolved or feedback is None:
        return resolved
    for kind, present in feedback.states:
        label = _ACCESSORY_TERMS[kind][0]
        if present:
            phrase = feedback.phrase_dict().get(kind, "")
            sentence = (
                f"The character wears {phrase}." if phrase else f"The character wears the {label}."
            )
        else:
            copula = "are" if label in {"earrings", "gloves", "headphones"} else "is"
            sentence = f"No {label} {copula} worn on the character."
        if sentence.casefold() not in resolved.casefold():
            separator = "" if resolved.endswith((".", "!", "?")) else "."
            resolved = f"{resolved}{separator} {sentence}".strip()
    return resolved


def apply_active_accessory_state(
    prompt: Mapping[str, object],
    feedback: AccessoryFeedback | None,
) -> dict[str, object]:
    """Compose the one active visual prompt from a base and accessory state."""

    result = apply_accessory_feedback(prompt, feedback)
    subject = result.get("Subject")
    if isinstance(subject, str):
        result["Subject"] = resolve_accessory_subject(subject, feedback)
    environment = result.get("Environment")
    if isinstance(environment, str) and environment and feedback is not None and feedback.states:
        from .scene_items import environment_for_accessory_state

        result["Environment"] = environment_for_accessory_state(environment, feedback.as_dict())
    return result


def _without_accessory_state_constraint(value: str) -> str:
    text = value.strip()
    marker = text.find(_ACCESSORY_STATE_MARKER)
    if marker >= 0:
        text = text[:marker].rstrip(" .")
    return text


__all__ = [
    "AccessoryFeedback",
    "AppearancePersistencePolicy",
    "apply_active_accessory_state",
    "apply_accessory_feedback",
    "infer_accessory_feedback_from_render",
    "resolve_accessory_subject",
    "update_accessory_feedback",
]
