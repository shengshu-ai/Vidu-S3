"""Define held-object placements with unified prompt sentences, transition phrases, and occupied-hand
rules for intent detection and queue prompt composition."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass, replace

_SLOT_TOKEN_RE = re.compile(r"^[a-z][a-z0-9-]{0,63}$")
_SIDE_WORD_RE = re.compile(r"\b(left|right)\b")


@dataclass(frozen=True)
class R2VObjectPlacement:
    """Define a held-object placement with `{target}` and `{appearance}` templates for `sentence` and
    `destination`, occupied `hands` for collision detection, and an `overhead` flag to suppress
    conflicting gesture text."""

    slot: str
    sentence: str
    destination: str
    hands: frozenset[str] = frozenset()
    overhead: bool = False
    auto: bool = False
    alias_of: str | None = None
    shared: bool = False
    surface_borne: bool = False
    pattern: re.Pattern[str] | None = None
    relation: str | None = None
    contact: str | None = None
    occluded: bool = False


_HAND_HELD_SENTENCE = (
    "The exact Image1 subject's {side} hand holds {target} raised in front of the "
    "torso in clear view, at natural hand-held scale, with the object's longest "
    "side no greater than the length of that gripping hand and the object not "
    "spanning the torso, with continuous natural contact and weight support; "
    "exactly one instance exists, in that hand alone; {appearance}"
)
_HAND_OVERHEAD_SENTENCE = (
    "The exact Image1 subject's {side} hand holds {target} raised above the top of "
    "the Image1 subject's own head, the subject's {side} arm extended upward so the "
    "whole object stays higher than the subject's head and fully inside the frame, "
    "at natural hand-held scale with continuous natural contact and weight support; "
    "exactly one instance exists, in that hand alone; {appearance}"
)


def _hand_placement(side: str) -> R2VObjectPlacement:
    return R2VObjectPlacement(
        slot=f"{side}-hand",
        sentence=_HAND_HELD_SENTENCE.replace("{side}", side),
        destination=f"in and supported by the {side} hand in front of the torso",
        hands=frozenset({side}),
        auto=True,
        relation=f"in its {side} hand raised in front of the torso",
        contact=f"the {side} hand visibly touches and supports it in front of the torso",
    )


def _hand_overhead_placement(side: str) -> R2VObjectPlacement:
    return R2VObjectPlacement(
        slot=f"{side}-hand-overhead",
        sentence=_HAND_OVERHEAD_SENTENCE.replace("{side}", side),
        destination=f"in the {side} hand of the raised {side} arm, held above the head",
        hands=frozenset({side}),
        overhead=True,
        relation=f"in its {side} hand held above its head on a raised {side} arm",
        contact=f"the raised {side} hand visibly grips and supports it above the head",
    )


def r2v_head_contact_slot(hands: frozenset[str]) -> str:
    """A crown contact is one placement, distinguished by its steadying hands."""

    if hands == frozenset({"left", "right"}):
        return "both-hands-head-top"
    if len(hands) == 1 and hands <= {"left", "right"}:
        return f"{next(iter(hands))}-hand-head-top"
    if not hands:
        return "head-top"
    raise ValueError("head support hands must be left, right, both, or neither")


_HEAD_CONTACT_SLOTS = frozenset(
    {"head-top", "left-hand-head-top", "right-hand-head-top", "both-hands-head-top"}
)


def r2v_slot_contacts_crown(slot: str) -> bool:
    return slot in _HEAD_CONTACT_SLOTS


def _supported_crown_placement(hands: frozenset[str]) -> R2VObjectPlacement:
    hand = "both hands" if len(hands) == 2 else f"the anatomical {next(iter(hands))} hand"
    contact = (
        "the object's base rests on the hair above the crown while "
        f"{hand} maintains contact with its side to steady it"
    )
    return R2VObjectPlacement(
        slot=r2v_head_contact_slot(hands),
        sentence=(
            "The exact Image1 subject holds {target} with its base resting on the hair "
            f"above the Image1 subject's crown, with {hand} against its side to steady it; "
            "the object's base and the head remain in contact, the subject's face stays "
            "visible below it, and exactly one instance exists at natural scale; {appearance}"
        ),
        destination=f"resting on the hair above the crown and steadied by {hand}",
        hands=hands,
        overhead=True,
        relation=f"resting on its hair above the crown and steadied by {hand}",
        contact=contact,
    )


_SUPPORTED_CROWN_PLACEMENTS = tuple(
    _supported_crown_placement(hands)
    for hands in (frozenset({"left"}), frozenset({"right"}), frozenset({"left", "right"}))
)

_BOTH_HANDS_PLACEMENT = R2VObjectPlacement(
    slot="hands",
    sentence=(
        "The exact Image1 subject holds {target} with both hands at natural "
        "hand-held scale in continuous natural contact at chest center; exactly one "
        "instance exists, in those hands alone; {appearance}"
    ),
    destination="at chest center and supported by both hands",
    hands=frozenset({"left", "right"}),
    relation="with both hands at chest center",
    contact="both hands visibly touch and support it at chest center",
)

_R2V_OBJECT_PLACEMENTS: tuple[R2VObjectPlacement, ...] = (
    _hand_placement("left"),
    _hand_placement("right"),
    R2VObjectPlacement(
        slot="head-top",
        sentence=(
            "The exact Image1 subject balances {target} on top of the Image1 subject's own "
            "head, resting on the hair above the crown so the whole object sits higher than "
            "the subject's head and only the object's base touches the hair; the subject's "
            "own face, ears and complete head stay fully visible and unobstructed below it, "
            "at natural scale with stable gravity support; exactly one instance exists, on "
            "the head alone; {appearance}"
        ),
        destination="resting on top of the hair above the crown, clear of the face",
        overhead=True,
        relation="balanced on its hair above the crown, with its own head left fully visible",
        contact=(
            "the top of the hair visibly touches and supports it while the face and "
            "complete head stay visible below it"
        ),
    ),
    _BOTH_HANDS_PLACEMENT,
    _hand_overhead_placement("left"),
    _hand_overhead_placement("right"),
    replace(_BOTH_HANDS_PLACEMENT, slot="both-hands", alias_of="hands"),
    *_SUPPORTED_CROWN_PLACEMENTS,
)


_PLACED_ON_CROWN_RE = re.compile(
    r"\b(?:place|places|placing|put|puts|putting|rest|rests|resting|lower|lowers|lowering|balance|balances|balancing|set|sets|setting)\b[^,;.!?]{0,65}\b(?:on|onto)\s+(?:top\s+of\s+)?(?:(?:the|her|his|your|their)\s+)?(?:head|crown)\b",
    re.I,
)
_NONEXECUTING_HEAD_CLAUSE_RE = re.compile(
    r"\b(?:not|never|without|if|don't|doesn't)\b",
    re.I,
)
_STEADY_CROWN_HAND = {
    side: re.compile(
        rf"\b(?:(?:her|his|their|your|the)\s+)?(?:anatomical\s+)?{side}\s+hand\s+"
        r"(?:(?:continues?\s+to|keeps?)\s+)?(?:steady|steadies|steadying|supports?|supporting)\b"
        r"|\b(?:steady|steadies|steadying|supports?|supporting)\b[^,;.!?]{0,60}"
        rf"\b(?:with|using)\s+(?:(?:her|his|their|your|the)\s+)?(?:anatomical\s+)?"
        rf"{side}\s+hand\b",
        re.I,
    )
    for side in ("left", "right")
}


def requested_r2v_head_support(text: str) -> str | None:
    """Match an explicit crown placement combined with named continuous hand support, excluding simple
    raises."""

    clauses = [
        clause
        for clause in re.split(r"[，,。.!?;；]+", str(text or ""))
        if not _NONEXECUTING_HEAD_CLAUSE_RE.search(clause)
    ]
    if not any(_PLACED_ON_CROWN_RE.search(clause) for clause in clauses):
        return None
    hands = r2v_steadying_hands("; ".join(clauses))
    return r2v_head_contact_slot(hands) if hands else None


def r2v_steadying_hands(text: str) -> frozenset[str]:
    """Read named hand contact, which on its own does not relocate the object."""

    return frozenset(side for side, pattern in _STEADY_CROWN_HAND.items() if pattern.search(text))


def r2v_crown_contact_clauses(text: str) -> tuple[tuple[str, bool], ...]:
    """Return explicit crown-contact clauses and whether each asks to execute."""

    return tuple(
        (clause, not bool(_NONEXECUTING_HEAD_CLAUSE_RE.search(clause)))
        for clause in re.split(r"[，,。.!?;；]+", str(text or ""))
        if _PLACED_ON_CROWN_RE.search(clause)
    )


@dataclass(frozen=True)
class _SidedPlacement:
    """Declare a placement with left and right variants so requests without an explicit side can
    resolve to a free hand."""

    suffix: str
    sentence: str
    destination: str
    pattern: re.Pattern[str] | None = None
    spends_hand: bool = True
    relation: str | None = None
    contact: str | None = None
    occluded: bool = False


_SIDED_OBJECT_PLACEMENTS: tuple[_SidedPlacement, ...] = (
    _SidedPlacement(
        suffix="palm-up",
        sentence=(
            "The exact Image1 subject's {side} hand holds {target} on the flat, upturned "
            "{side} palm, that forearm raised in front of the torso and the fingers open "
            "rather than wrapped around it, at natural hand-held scale with continuous "
            "natural contact and weight support; exactly one instance exists, on that palm "
            "alone; {appearance}"
        ),
        destination="resting on the open {side} palm in front of the torso",
        pattern=re.compile(
            r"\b(?:flat|open|upturned)\s+palm\b|\bon\s+(?:the|your|his|her)\s+(?:left\s+|right\s+)?palm\b",
            re.I,
        ),
    ),
    _SidedPlacement(
        suffix="hand-beside-face",
        sentence=(
            "The exact Image1 subject's {side} hand holds {target} raised beside the Image1 "
            "subject's own face at cheek height, kept clear of the face so the subject's own "
            "features stay fully visible and unobstructed, at natural hand-held scale with "
            "continuous natural contact and weight support; exactly one instance exists, in "
            "that hand alone; {appearance}"
        ),
        destination=(
            "in the {side} hand, raised beside the face at cheek height and clear of the features"
        ),
        pattern=re.compile(
            r"\bbeside\s+(?:the|your|his|her)\s+(?:face|cheek|head)\b|\bnext\s+to\s+(?:the|your|his|her)\s+(?:face|cheek)\b",
            re.I,
        ),
    ),
    _SidedPlacement(
        suffix="hand-extended",
        sentence=(
            "The exact Image1 subject's {side} hand holds {target} out on an extended {side} "
            "arm reaching forward toward the camera, presented at the front of the frame and "
            "clear of the torso, at natural hand-held scale with continuous natural contact "
            "and weight support; exactly one instance exists, in that hand alone; {appearance}"
        ),
        destination="held out toward the camera on the extended {side} arm",
        pattern=re.compile(
            r"\b(?:hold|holds|held|reach|reaches|extend|extends|extended|offer|offers|offered|present|presents|presented)[^.!?]{0,40}\b(?:toward|towards|to|at|into)\s+(?:the\s+)?(?:camera|viewer|lens|screen)\b",
            re.I,
        ),
    ),
    _SidedPlacement(
        suffix="underarm",
        sentence=(
            "The exact Image1 subject holds {target} tucked under the Image1 subject's own "
            "{side} arm, gripped between the upper arm and the side of the ribcage with that "
            "elbow held down against the body, at natural scale with continuous natural "
            "contact and weight support; exactly one instance exists, under that arm alone; "
            "{appearance}"
        ),
        destination="tucked under the {side} arm against the ribs",
        pattern=re.compile(
            r"\barmpit\b|\bunder\s+(?:the|your|his|her)\s+(?:left\s+|right\s+)?arm\b",
            re.I,
        ),
    ),
    _SidedPlacement(
        suffix="elbow-crook",
        sentence=(
            "The exact Image1 subject carries {target} cradled in the crook of the Image1 "
            "subject's own {side} elbow, that forearm folded up across the front of the torso "
            "to support it from below, at natural scale with continuous natural contact and "
            "weight support; exactly one instance exists, in that arm alone; {appearance}"
        ),
        destination="cradled in the crook of the {side} elbow",
        pattern=re.compile(
            r"\bcrook\s+of\s+(?:the|your|his|her)\s+(?:left\s+|right\s+)?(?:arm|elbow)\b",
            re.I,
        ),
    ),
    _SidedPlacement(
        suffix="hip",
        sentence=(
            "The exact Image1 subject carries {target} propped against the Image1 subject's "
            "own {side} hip, supported from below by that forearm with the elbow bent at the "
            "waist, at natural scale with continuous natural contact and weight support; "
            "exactly one instance exists, on that hip alone; {appearance}"
        ),
        destination="propped on the {side} hip and carried by the {side} arm",
        pattern=re.compile(
            r"\bon\s+(?:the|your|his|her)\s+(?:left\s+|right\s+)?hip\b",
            re.I,
        ),
    ),
    _SidedPlacement(
        suffix="shoulder",
        sentence=(
            "The exact Image1 subject balances {target} on the Image1 subject's own {side} "
            "shoulder, resting against the side of the neck so the whole object stays above "
            "the collarbone and fully inside the frame, at natural scale with stable contact "
            "and weight support; the subject's own face and head stay fully visible and "
            "unobstructed; exactly one instance exists, on that shoulder alone; {appearance}"
        ),
        destination="resting on the {side} shoulder beside the neck",
        pattern=re.compile(
            r"\b(?:on|onto|against|to)\s+(?:(?:the|your|his|her|its|my)\s+)?(?:(?:left|right)\s+)?shoulder\b|^(?:left|right)\s+shoulder[.!?]?$",
            re.I,
        ),
        spends_hand=False,
    ),
    _SidedPlacement(
        suffix="knee",
        sentence=(
            "The exact Image1 subject's {side} hand holds {target} resting on the Image1 "
            "subject's own {side} knee, the {side} hand grips it and holds it up there, "
            "clear of the floor, at natural hand-held scale with continuous natural contact "
            "and weight support; the subject's own face and head stay fully visible and "
            "unobstructed; exactly one instance exists, on the {side} knee alone; {appearance}"
        ),
        destination="resting on the {side} knee",
        pattern=re.compile(
            r"\b(?:put|puts|set|sets|place|places|placed|rest|rests|resting|balance|balances|hold|holds|held)\b(?![^.!?]{0,12}\b(?:hands?|legs?|feet|foot)\b)[^.!?]{0,30}\bon(?:to)?\s+(?:the|your|his|her|my)\s+(?:left\s+|right\s+)?knees?\b",
            re.I,
        ),
        relation="in its {side} hand, held up against the {side} knee clear of the floor",
        contact=(
            "the {side} hand grips it and holds it up against the {side} knee, its base "
            "clear of the floor, never sitting on the floor"
        ),
    ),
    _SidedPlacement(
        suffix="chest",
        sentence=(
            "The exact Image1 subject's {side} hand holds {target} against the center of the "
            "Image1 subject's own chest, held close in clear view in front of the torso, at "
            "natural hand-held scale with continuous natural contact and weight support; "
            "exactly one instance exists, in that hand alone; {appearance}"
        ),
        destination="against chest center and supported by the {side} hand",
    ),
    _SidedPlacement(
        suffix="behind-back",
        sentence=(
            "The exact Image1 subject's {side} hand holds {target} behind the back, screened "
            "from the camera by the Image1 subject's own torso so only the subject's own "
            "{side} arm reaching back stays visible, at natural scale with continuous natural "
            "contact and weight support; exactly one instance exists, behind the back alone; "
            "{appearance}"
        ),
        destination="held behind the back by the {side} hand, screened by the torso",
        occluded=True,
    ),
)

_UNSIDED_OBJECT_PLACEMENTS: tuple[R2VObjectPlacement, ...] = (
    R2VObjectPlacement(
        slot="on-surface",
        sentence=(
            "The exact Image1 subject sets {target} down on the nearest flat surface in "
            "front of the Image1 subject, where it stands under its own weight carried by "
            "that surface rather than by the subject, fully inside the frame at natural "
            "scale; exactly one instance exists, on that surface alone; {appearance}"
        ),
        destination="set down on the surface in front of the subject and no longer held",
        shared=True,
        surface_borne=True,
        pattern=re.compile(
            r"\b(?:puts?|putting|sets?|setting|lays?|laying|places?|placing|rest(?:s|ing)?)\b[^.!?]{0,24}\bon\s+(?:the\s+)?(?:table|desk|counter|surface|floor|ground)\b",
            re.I,
        ),
    ),
    R2VObjectPlacement(
        slot="behind-back",
        sentence=(
            "The exact Image1 subject holds {target} behind the back with both hands, screened "
            "from the camera by the Image1 subject's own torso so only the arms reaching back "
            "stay visible, at natural scale with continuous natural contact and weight "
            "support; exactly one instance exists, behind the back alone; {appearance}"
        ),
        destination="held behind the back, screened by the torso",
        occluded=True,
        hands=frozenset({"left", "right"}),
        pattern=re.compile(
            r"\bbehind\s+(?:the|your|his|her)\s+back\b",
            re.I,
        ),
    ),
)


def _expand_sided_placements() -> tuple[R2VObjectPlacement, ...]:
    expanded: list[R2VObjectPlacement] = []
    for sided in _SIDED_OBJECT_PLACEMENTS:
        for side in ("left", "right"):
            expanded.append(
                R2VObjectPlacement(
                    slot=f"{side}-{sided.suffix}",
                    sentence=sided.sentence.replace("{side}", side),
                    destination=sided.destination.replace("{side}", side),
                    hands=frozenset({side}) if sided.spends_hand else frozenset(),
                    pattern=sided.pattern,
                    relation=sided.relation.replace("{side}", side) if sided.relation else None,
                    contact=sided.contact.replace("{side}", side) if sided.contact else None,
                    occluded=sided.occluded,
                )
            )
    return tuple(expanded)


_R2V_OBJECT_PLACEMENTS += _expand_sided_placements() + _UNSIDED_OBJECT_PLACEMENTS
_R2V_OBJECT_PLACEMENTS_BY_SLOT = {p.slot: p for p in _R2V_OBJECT_PLACEMENTS}
_SIDED_MIRRORS = {
    f"{side}-{sided.suffix}": f"{other}-{sided.suffix}"
    for sided in _SIDED_OBJECT_PLACEMENTS
    if sided.spends_hand
    for side, other in (("left", "right"), ("right", "left"))
}
_TABLE_PLACEMENT_PATTERNS: tuple[re.Pattern[str], ...] = tuple(
    [p.pattern for p in _SIDED_OBJECT_PLACEMENTS if p.pattern is not None]
    + [p.pattern for p in _UNSIDED_OBJECT_PLACEMENTS if p.pattern is not None]
)
_UNNAMED_OBJECT_PLACEMENT = R2VObjectPlacement(
    slot="",
    sentence=(
        "The exact Image1 subject holds {target} against the body in one stable position "
        "at natural scale with continuous natural contact and weight support; exactly one "
        "instance exists; {appearance}"
    ),
    destination="held against the body in one stable position",
)


_RUNTIME_OBJECT_PLACEMENTS: dict[str, R2VObjectPlacement] = {}
_MAX_RUNTIME_PLACEMENTS = 256


def register_r2v_object_placement(placement: R2VObjectPlacement) -> R2VObjectPlacement:
    """Make a resolved placement renderable and bookable for this process."""

    if not isinstance(placement, R2VObjectPlacement):
        raise TypeError("placement must be an R2VObjectPlacement")
    if not _SLOT_TOKEN_RE.fullmatch(placement.slot):
        raise ValueError(f"invalid placement slot: {placement.slot!r}")
    authored = _R2V_OBJECT_PLACEMENTS_BY_SLOT.get(placement.slot)
    if authored is not None:
        return authored
    if len(_RUNTIME_OBJECT_PLACEMENTS) >= _MAX_RUNTIME_PLACEMENTS:
        _RUNTIME_OBJECT_PLACEMENTS.clear()
    _RUNTIME_OBJECT_PLACEMENTS[placement.slot] = placement
    return placement


def r2v_mirrored_placement(slot: str | None) -> R2VObjectPlacement | None:
    """Return the opposite-side equivalent of a one-handed placement whose side is determined solely by
    hand availability, or None if not mirrorable. Returns existing registrations as-is and leaves
    new mirrored slots for the caller to register."""

    normalized = str(slot or "").strip().lower()
    if normalized in _SIDED_MIRRORS:
        return _R2V_OBJECT_PLACEMENTS_BY_SLOT[_SIDED_MIRRORS[normalized]]
    placement = _RUNTIME_OBJECT_PLACEMENTS.get(normalized)
    if placement is None or len(placement.hands) != 1:
        return None
    if set(_SIDE_WORD_RE.findall(placement.slot)) != set(placement.hands):
        return None

    def swapped(text: str | None) -> str | None:
        if text is None:
            return None
        return _SIDE_WORD_RE.sub(
            lambda match: "right" if match.group(1) == "left" else "left", text
        )

    mirrored_slot = str(swapped(placement.slot))
    return _RUNTIME_OBJECT_PLACEMENTS.get(mirrored_slot) or replace(
        placement,
        slot=mirrored_slot,
        sentence=str(swapped(placement.sentence)),
        destination=str(swapped(placement.destination)),
        hands=frozenset(str(swapped(hand)) for hand in placement.hands),
        relation=swapped(placement.relation),
        contact=swapped(placement.contact),
    )


def r2v_object_placement(slot: str | None) -> R2VObjectPlacement:
    """Return the placement a slot renders as, or the unnamed fallback."""

    normalized = str(slot or "").strip().lower().replace("_", "-")
    return (
        _R2V_OBJECT_PLACEMENTS_BY_SLOT.get(normalized)
        or _RUNTIME_OBJECT_PLACEMENTS.get(normalized)
        or _UNNAMED_OBJECT_PLACEMENT
    )


def r2v_slot_occupied_hands(slot: str | None) -> frozenset[str]:
    """The hands a placement ties up. Two objects collide on a shared hand."""

    return r2v_object_placement(slot).hands


def r2v_slot_is_shared(slot: str | None) -> bool:
    """Whether two objects may occupy this placement at once."""

    return r2v_object_placement(slot).shared


def r2v_slot_is_surface_borne(slot: str | None) -> bool:
    """Whether the scene, rather than the subject, carries the object."""

    return r2v_object_placement(slot).surface_borne


def r2v_placement_scale(slot: str | None) -> str:
    """Return the scale wording for an object in the given placement, avoiding hand-held sizing when
    the object is set down."""

    return "at natural scale" if r2v_slot_is_surface_borne(slot) else "at natural hand-held scale"


def r2v_surface_borne_slots() -> tuple[str, ...]:
    """Return all placements from the table, including runtime registrations, that require a supporting
    scene surface."""

    return tuple(
        dict.fromkeys(
            slot
            for placements in (_R2V_OBJECT_PLACEMENTS_BY_SLOT, _RUNTIME_OBJECT_PLACEMENTS)
            for slot, placement in placements.items()
            if placement.surface_borne
        )
    )


def r2v_placement_relation(slot: str | None) -> str:
    """How the Summary says where this placement puts the object."""

    placement = r2v_object_placement(slot)
    return placement.relation or placement.destination


def r2v_placement_contact(slot: str | None, *, visible: bool = True) -> str:
    """What touches and supports the object; legacy callers retain visible contact."""

    placement = r2v_object_placement(slot)
    if placement.contact:
        return placement.contact
    if placement.surface_borne:
        return (
            f"it stays {placement.destination}, its weight carried by that surface "
            "rather than by the subject"
        )
    contact = "visible" if visible else "continuous natural"
    return f"it stays {placement.destination}, in {contact} contact and fully supported"


_RESOLVED_SPEECH_SLOTS: dict[str, str] = {}


def normalized_r2v_speech(speech: str) -> str:
    """The form a resolved placement is remembered under."""

    return unicodedata.normalize("NFKC", str(speech or "")).strip().lower()


_THIRD_PERSON_POSSESSIVE_RE = re.compile(
    r"\b(?:the|a|an)\s*"
    r"(?:character|subject|person|presenter|avatar|figure|sitter|performer)"
    r"(?:'s|’s)\s+",
    re.IGNORECASE,
)


def r2v_intent_text(text: str) -> str:
    """Return normalized text for placement matching while leaving the caller's original action wording
    unchanged."""

    normalized = unicodedata.normalize("NFKC", str(text or ""))
    return _THIRD_PERSON_POSSESSIVE_RE.sub("her ", normalized)


def remember_r2v_placement_speech(speech: str, slot: str) -> None:
    """Teach this process that one phrasing asks for one resolved placement."""

    text = normalized_r2v_speech(speech)
    if not text or not _SLOT_TOKEN_RE.fullmatch(slot):
        return
    if len(_RESOLVED_SPEECH_SLOTS) >= _MAX_RUNTIME_PLACEMENTS:
        _RESOLVED_SPEECH_SLOTS.clear()
    _RESOLVED_SPEECH_SLOTS[text] = slot


def _resolved_speech_slot(text: str) -> str | None:
    return _RESOLVED_SPEECH_SLOTS.get(normalized_r2v_speech(text))


def is_runtime_r2v_placement(slot: str) -> bool:
    """True for a placement resolved while this process has been running."""

    return slot in _RUNTIME_OBJECT_PLACEMENTS


def resolved_r2v_speech_slot(text: str) -> str | None:
    """The placement one phrasing was resolved to, if it ever was."""

    return _resolved_speech_slot(text)


def r2v_named_placement_slots() -> tuple[str, ...]:
    """Every placement a request may ask for by name, canonical names only."""

    return tuple(
        placement.slot for placement in _R2V_OBJECT_PLACEMENTS if placement.alias_of is None
    )


_ASSIGNED_PLACEMENTS: dict[tuple[str, str], tuple[tuple[str, str], ...]] = {}


def r2v_placement_arrangement(layers: Sequence[object]) -> str:
    """A stable name for the held-object arrangement a proposal answered."""

    return "|".join(
        sorted(
            f"{layer.id}@{layer.semantic_slot}"
            for layer in layers
            if getattr(layer, "application_kind", None) == "object"
        )
    )


def remember_r2v_placement_assignment(
    speech: str,
    arrangement: str,
    moves: Sequence[tuple[str, str]],
) -> None:
    """Record the mapping of held objects to placements for an utterance, including when no objects
    move."""

    text = normalized_r2v_speech(speech)
    if not text:
        return
    if len(_ASSIGNED_PLACEMENTS) >= _MAX_RUNTIME_PLACEMENTS:
        _ASSIGNED_PLACEMENTS.clear()
    _ASSIGNED_PLACEMENTS[(text, str(arrangement))] = tuple(
        (str(reference_id), str(slot)) for reference_id, slot in moves
    )


def r2v_assigned_placement(
    speech: str,
    layers: Sequence[object],
) -> tuple[tuple[str, str], ...] | None:
    """The moves already decided for this utterance against this arrangement."""

    key = (normalized_r2v_speech(speech), r2v_placement_arrangement(layers))
    return _ASSIGNED_PLACEMENTS.get(key)


def r2v_speech_has_assignment(speech: str) -> bool:
    """Whether some arrangement of this utterance has already been decided."""

    text = normalized_r2v_speech(speech)
    return any(recorded == text for recorded, _arrangement in _ASSIGNED_PLACEMENTS)


def forget_r2v_placement_assignments() -> None:
    """Drop every recorded assignment. Sessions must not inherit each other's."""

    _ASSIGNED_PLACEMENTS.clear()


__all__ = [
    "R2VObjectPlacement",
    "forget_r2v_placement_assignments",
    "is_runtime_r2v_placement",
    "normalized_r2v_speech",
    "r2v_intent_text",
    "r2v_assigned_placement",
    "r2v_mirrored_placement",
    "r2v_named_placement_slots",
    "r2v_object_placement",
    "r2v_placement_arrangement",
    "r2v_slot_occupied_hands",
    "register_r2v_object_placement",
    "remember_r2v_placement_assignment",
    "remember_r2v_placement_speech",
    "resolved_r2v_speech_slot",
    "r2v_speech_has_assignment",
]
