"""Resolve unauthored held-object placement requests by generating a structured model query
(`r2v_placement_request`) and assembling validated responses into standard placement clauses
(`parse_r2v_placement_answer`)."""

from __future__ import annotations

import json
import re
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass

from ..prompts.library import load_r2v_placement_system_prompt
from .placement_table import (
    R2VObjectPlacement,
    r2v_assigned_placement,
    r2v_crown_contact_clauses,
    r2v_head_contact_slot,
    r2v_named_placement_slots,
    r2v_object_placement,
    r2v_placement_arrangement,
    r2v_slot_is_surface_borne,
    r2v_slot_occupied_hands,
    r2v_speech_has_assignment,
    r2v_steadying_hands,
    r2v_surface_borne_slots,
    register_r2v_object_placement,
    remember_r2v_placement_assignment,
    remember_r2v_placement_speech,
)
from .queue import (
    _BOTH_HANDS_RE,
    _CLAUSE_SPLIT_RE,
    _LEFT_SIDE_RE,
    _MOVE_TO_LEFT_HAND_RE,
    _MOVE_TO_RIGHT_HAND_RE,
    _NEGATED_PLACEMENT_RE,
    _RIGHT_SIDE_RE,
    _named_held_object_slot,
    _placement_without_unchanged_hand_clauses,
    names_held_object_destination,
    names_r2v_reference_entity,
    r2v_object_slots_conflict,
    r2v_speech_names_absent_object,
    r2v_speech_moves_missing_object,
)

_BODY_PART_WORDS = frozenset(
    {
        "ankle",
        "arm",
        "armpit",
        "back",
        "belly",
        "bicep",
        "calf",
        "cheek",
        "chest",
        "chin",
        "collarbone",
        "crown",
        "ear",
        "elbow",
        "eye",
        "face",
        "finger",
        "fingers",
        "fingertip",
        "fingertips",
        "fist",
        "foot",
        "forearm",
        "forehead",
        "hair",
        "hand",
        "hands",
        "head",
        "heel",
        "hip",
        "jaw",
        "knee",
        "knuckle",
        "knuckles",
        "lap",
        "leg",
        "mouth",
        "neck",
        "nose",
        "palm",
        "ribcage",
        "ribs",
        "shin",
        "shoulder",
        "shoulders",
        "stomach",
        "temple",
        "thigh",
        "throat",
        "thumb",
        "toe",
        "torso",
        "waist",
        "wrist",
    }
)
_SUPPORT_PHRASES = frozenset(
    {
        "balanced on",
        "cradled in",
        "draped over",
        "held against",
        "hooked over",
        "pinched between",
        "pressed against",
        "resting on",
        "tucked under",
    }
)
_ANCHOR_RE = re.compile(r"^[a-z][a-z' -]{1,39}$")
_LOWER_LIMB_RE = re.compile(
    r"\b(?:both\s+)?(?P<part>knees?|thighs?|laps?|legs?|shins?|calf|calves)\b"
)
_LOWER_LIMB_SINGULAR = {
    "knees": "knee",
    "thighs": "thigh",
    "lap": "thigh",
    "laps": "thigh",
    "legs": "leg",
    "shins": "shin",
    "calves": "calf",
}
_LEG_SIDE_RE = re.compile(
    r"\b(?:left|right)\s+(?:knee|thigh|leg|lap|shin|calf)",
    re.I,
)


def _names_a_leg_side(speech: str) -> bool:
    return bool(_LEG_SIDE_RE.search(_normalized_request(speech)))


def _names_a_body_part(anchor: str) -> bool:
    """Return True if the normalized anchor text names a valid singular or plural subject body part."""

    words = re.findall(r"[a-z]+", anchor)
    return any(word in _BODY_PART_WORDS or word.rstrip("s") in _BODY_PART_WORDS for word in words)


_JSON_OBJECT_RE = re.compile(r"\{.*\}", re.S)
_UNKNOWN_PLACEMENT_RE = re.compile(
    r"\b(?:put|place|rest|hang|balance|tuck|hold|move|drape|prop|perch|set|lay|press|"
    r"pinch|hook|cradle|carry|wedge|slip)\b[^.!?]{0,40}"
    r"\b(?:on|in|onto|into|against|under|over|behind|beside|around|between|atop|across)\b"
    r"[^.!?]{0,20}"
    r"\b(?:head|hair|forehead|face|cheek|nose|mouth|chin|jaw|ear|neck|throat|shoulder|"
    r"shoulders|chest|back|waist|hip|belly|stomach|lap|thigh|leg|knee|shin|calf|ankle|"
    r"foot|heel|toe|arm|forearm|elbow|armpit|wrist|hand|palm|finger|fingers|fingertip|"
    r"fingertips|thumb|knuckle|knuckles|torso|ribs|ribcage|collarbone|crown|temple)\b",
    re.I,
)
_NOT_A_PLACEMENT_RE = re.compile(
    r"\b(?:wear|wearing|put\s+on|take\s+off|remove|throw\s+away|get\s+rid\s+of|put\s+(?:it\s+)?away)\b",
    re.I,
)
_MAX_CACHED_PLACEMENTS = 256


@dataclass(frozen=True)
class R2VPlacementRequest:
    """One model call the package needs the caller to make for it."""

    system_prompt: str
    user_prompt: str
    speech: str
    cache_key: str
    hands_free: tuple[str, ...] = ("left", "right")


@dataclass(frozen=True)
class R2VPlacementAnswer:
    """The four facts a resolved placement is built from."""

    anchor: str
    support: str
    hands: frozenset[str]
    above_head: bool

    @property
    def slot(self) -> str:
        """A token for the queue to book the placement under."""

        if self.support in {"resting on", "balanced on"} and self.anchor in {
            "head",
            "head top",
            "top of head",
            "top of the head",
            "crown",
            "hair above crown",
            "hair above the crown",
        }:
            return r2v_head_contact_slot(self.hands)
        return re.sub(r"[^a-z0-9]+", "-", self.anchor).strip("-")[:64]


_placement_cache: dict[str, R2VPlacementAnswer | None] = {}


def _normalized_request(speech: str) -> str:
    return unicodedata.normalize("NFKC", str(speech or "")).strip().lower()


def r2v_requests_unnamed_placement(
    speech: str,
    *,
    current_slot: str = "",
    layers=None,
) -> bool:
    """True when the speaker asked for a placement the table cannot name."""

    text = _normalized_request(speech)
    if not text or _NOT_A_PLACEMENT_RE.search(text):
        return False
    if not _UNKNOWN_PLACEMENT_RE.search(text):
        return False
    if _named_held_object_slot(speech, current_slot=current_slot) is not None:
        return False
    if layers is not None:
        if r2v_assigned_placement(speech, layers) is not None:
            return False
        if r2v_speech_names_absent_object(speech, layers):
            return False
    elif r2v_speech_has_assignment(speech):
        return False
    return _cache_key(text, current_slot) not in _placement_cache


def _cache_key(text: str, current_slot: str) -> str:
    return f"{current_slot}\x1f{text}"


def r2v_placement_request(
    speech: str,
    *,
    current_slot: str = "",
    object_description: str = "",
    layers=None,
    hands_free: Sequence[str] | None = None,
    system_prompt: str | None = None,
) -> R2VPlacementRequest | None:
    """Build the model request needed to resolve an R2V placement, or return None if no model call is
    needed. ``hands_free`` lists available hands starting with the current holder (defaulting to
    both hands), and ``system_prompt`` overrides the default prompt while still requiring JSON
    compatible with ``parse_r2v_placement_answer``."""

    if system_prompt is not None and not str(system_prompt).strip():
        raise ValueError("placement system_prompt cannot be blank")
    text = _normalized_request(speech)
    if not r2v_requests_unnamed_placement(text, current_slot=current_slot, layers=layers):
        return None
    held = f"The object is {object_description.strip()}. " if object_description.strip() else ""
    where = (
        f"It is currently placed at: {current_slot}. " if str(current_slot or "").strip() else ""
    )
    free = ""
    if hands_free is not None:
        hands_free = tuple(hand for hand in hands_free if hand in ("left", "right"))
        free = f"Hands no other object holds: {', '.join(hands_free) or 'none'}. "
    return R2VPlacementRequest(
        system_prompt=(
            str(system_prompt).strip()
            if system_prompt is not None
            else load_r2v_placement_system_prompt()
        ),
        user_prompt=f"{held}{where}{free}The speaker said: {str(speech or '').strip()}",
        speech=str(speech or ""),
        cache_key=_cache_key(text, str(current_slot or "")),
        hands_free=("left", "right") if hands_free is None else hands_free,
    )


def r2v_queue_placement_request(
    speech: str,
    layers,
    *,
    system_prompt: str | None = None,
) -> R2VPlacementRequest | None:
    """Build the placement resolver request for the specific held object named in the utterance, or the
    sole held object when none is named."""

    held = _held_objects(layers)
    if not held:
        return r2v_placement_request(speech, layers=layers, system_prompt=system_prompt)
    named = [layer for layer in held if names_r2v_reference_entity(speech, layer)]
    layer = named[0] if len(named) == 1 else held[-1]
    taken = {
        hand
        for other in held
        if other.id != layer.id
        for hand in r2v_slot_occupied_hands(other.semantic_slot)
    }
    return r2v_placement_request(
        speech,
        current_slot=layer.semantic_slot,
        object_description=layer.reference.description,
        layers=layers,
        hands_free=_free_hands(layer.semantic_slot, taken),
        system_prompt=system_prompt,
    )


def _free_hands(current_slot: str, taken) -> tuple[str, ...]:
    """Return the tuple of hands available for an object, ordered with its current holding hand first
    to avoid unnecessary hand swaps."""

    own = r2v_slot_occupied_hands(current_slot)
    order = sorted(("left", "right"), key=lambda hand: hand not in own)
    return tuple(hand for hand in order if hand not in taken)


R2V_SUBJECT_PLACEMENT_MARKER = "PLACEMENT:"
_SUBJECT_PLACEMENT_LINE_RE = re.compile(
    rf"^[ \t]*{R2V_SUBJECT_PLACEMENT_MARKER}[ \t]*(.*)$",
    re.IGNORECASE | re.MULTILINE,
)
_TRAILING_JSON_RE = re.compile(
    r"(?:```[ \t]*[a-z]*[ \t]*\r?\n)?"
    r"(?P<json>\{\s*[\"']moves[\"']\s*:.*?\})"
    r"[ \t]*\r?\n?(?:```)?\s*\Z",
    re.IGNORECASE | re.DOTALL,
)


def split_r2v_subject_placement(raw: str) -> tuple[str, str]:
    """Extract and remove a trailing JSON placement answer (either a marked line or a fenced block)
    from Subject output sentences."""

    text = str(raw or "")
    match = _SUBJECT_PLACEMENT_LINE_RE.search(text)
    if match is not None:
        return (
            (text[: match.start()] + text[match.end() :]).strip(),
            match.group(1).strip(),
        )
    trailing = _TRAILING_JSON_RE.search(text)
    if trailing is None:
        return text, ""
    return (
        (text[: trailing.start()] + text[trailing.end() :]).strip(),
        str(trailing.group("json")).strip(),
    )


def adopt_r2v_placement(
    request: R2VPlacementRequest,
    reply: str,
) -> R2VObjectPlacement | None:
    """Validate and record a model placement reply on the request, caching invalid replies as refusals
    so the object remains in place without retrying on repeated phrasing."""

    if not isinstance(request, R2VPlacementRequest):
        raise TypeError("request must be an R2VPlacementRequest")
    answer = parse_r2v_placement_answer(
        reply,
        hands_free=request.hands_free,
        side_named=_names_a_leg_side(request.speech),
    )
    if len(_placement_cache) >= _MAX_CACHED_PLACEMENTS:
        _placement_cache.clear()
    _placement_cache[request.cache_key] = answer
    if answer is None:
        return None
    placement = r2v_placement_from_answer(answer)
    remember_r2v_placement_speech(request.speech, placement.slot)
    return placement


def parse_r2v_placement_answer(
    raw: str,
    *,
    hands_free: Sequence[str] = ("left", "right"),
    side_named: bool = True,
) -> R2VPlacementAnswer | None:
    """Parse and validate a model placement reply against plain-language body-part anchors, or reject
    it if any check fails. `hands_free` supplies preferred free hands for unsided knee/thigh
    anchors, or reassigns a busy hand when `side_named` is false."""

    match = _JSON_OBJECT_RE.search(str(raw or ""))
    if match is None:
        return None
    try:
        payload = json.loads(match.group(0))
    except (TypeError, ValueError):
        return None
    if not isinstance(payload, dict):
        return None

    anchor = unicodedata.normalize("NFKC", str(payload.get("anchor") or "")).strip().lower()
    anchor = re.sub(r"\s+", " ", anchor)
    if not _ANCHOR_RE.fullmatch(anchor):
        return None
    if not _names_a_body_part(anchor):
        return None

    support = str(payload.get("support") or "").strip().lower()
    if support not in _SUPPORT_PHRASES:
        return None

    raw_hands = payload.get("hands")
    if raw_hands is None:
        raw_hands = ()
    if isinstance(raw_hands, str):
        raw_hands = (raw_hands,)
    if not isinstance(raw_hands, (list, tuple)):
        return None
    hands = frozenset(str(hand).strip().lower() for hand in raw_hands)
    if hands - {"left", "right"}:
        return None
    for side, other in (("left", "right"), ("right", "left")):
        if re.search(rf"\b{side}\b", anchor) and hands == frozenset({other}):
            return None
    limb = _LOWER_LIMB_RE.search(anchor)
    if limb is not None and len(hands) < 2:
        free = [hand for hand in hands_free if hand in ("left", "right")]
        side = next((s for s in ("left", "right") if re.search(rf"\b{s}\b", anchor)), None)
        if side is None or (not side_named and side not in free):
            pick = next((hand for hand in free if hand in hands), None) or next(iter(free), None)
            if pick is None:
                return None
            if side is not None:
                anchor = re.sub(rf"\b{side}\b", pick, anchor, count=1)
            else:
                part = limb.group("part")
                anchor = (
                    f"{anchor[: limb.start()]}{pick} "
                    f"{_LOWER_LIMB_SINGULAR.get(part, part)}{anchor[limb.end() :]}"
                )
            side = pick
        hands = frozenset({side})

    answer = R2VPlacementAnswer(
        anchor=anchor,
        support=support,
        hands=hands,
        above_head=bool(payload.get("above_head")),
    )
    return answer if answer.slot else None


def r2v_placement_from_answer(answer: R2VPlacementAnswer) -> R2VObjectPlacement:
    """Compose the authored sentence shape around a resolved placement."""

    if not isinstance(answer, R2VPlacementAnswer):
        raise TypeError("answer must be an R2VPlacementAnswer")
    authored = r2v_object_placement(answer.slot)
    if authored.slot:
        return authored
    opening = f"The exact Image1 subject {'holds' if answer.hands else 'balances'}"
    kept = ""
    relation = contact = None
    if answer.hands and _LOWER_LIMB_RE.search(answer.anchor):
        if len(answer.hands) == 1:
            side = next(iter(answer.hands))
            opening = f"The exact Image1 subject's {side} hand holds"
            grip, its = f"the {side} hand grips", f"its {side} hand"
        else:
            grip, its = "both hands grip", "both hands"
        kept = f" {grip} it and holds it up there, clear of the floor,"
        relation = f"in {its}, held up against the {answer.anchor} clear of the floor"
        contact = (
            f"{grip} it and holds it up against the {answer.anchor}, its base clear of "
            "the floor, never sitting on the floor"
        )
    scale = "natural hand-held scale" if answer.hands else "natural scale"
    height = (
        " so the whole object stays higher than the subject's head and fully inside the frame,"
        if answer.above_head
        else ""
    )
    return register_r2v_object_placement(
        R2VObjectPlacement(
            slot=answer.slot,
            sentence=(
                f"{opening} {{target}} {answer.support} the Image1 subject's own "
                f"{answer.anchor},{kept}{height} at {scale} with continuous natural "
                "contact and weight support; the subject's own face and head stay fully "
                f"visible and unobstructed; exactly one instance exists, on the "
                f"{answer.anchor} alone; {{appearance}}"
            ),
            destination=f"{answer.support} the {answer.anchor}",
            hands=answer.hands,
            overhead=answer.above_head,
            relation=relation,
            contact=contact,
        )
    )


@dataclass(frozen=True)
class R2VPlacementMove:
    """One held object and the placement it was assigned."""

    reference_id: str
    slot: str


@dataclass(frozen=True)
class R2VPlacementAssignmentRequest:
    """The proposal question one utterance owes, and what it is about."""

    question: str
    speech: str
    arrangement: str


def _held_objects(layers):
    return tuple(layer for layer in layers if layer.application_kind == "object")


def r2v_speech_may_move_an_object(speech: str) -> bool:
    """Return whether an utterance may describe an object placement and warrants model evaluation,
    excluding only definite non-placements."""

    text = _normalized_request(speech)
    if not text or _NOT_A_PLACEMENT_RE.search(text):
        return False
    return bool(names_held_object_destination(speech)) or bool(_UNKNOWN_PLACEMENT_RE.search(text))


def r2v_placement_assignment_request(
    speech: str,
    layers,
) -> R2VPlacementAssignmentRequest | None:
    """The question to fold into Subject, or None when there is nothing to ask."""

    held = _held_objects(layers)
    if not held or not r2v_speech_may_move_an_object(speech):
        return None
    if r2v_speech_names_absent_object(speech, layers):
        return None
    inventory = "\n".join(
        f"- id={layer.id} | currently: {layer.semantic_slot} | it is: "
        f"{layer.reference.description.strip()[:160]}"
        for layer in held
    )
    return R2VPlacementAssignmentRequest(
        question=(
            "Placement Question:\n"
            "After your numbered sentences, add one final line that starts with "
            f"{R2V_SUBJECT_PLACEMENT_MARKER} and contains one JSON object and nothing "
            "else. This line is not part of the Subject and is removed before the "
            "Subject is used.\n\n"
            "The subject is holding these objects:\n"
            f"{inventory}\n\n"
            f"The speaker said: {str(speech or '').strip()}\n\n"
            "Answer which of those objects the speaker moved and where each one ends "
            'up: {"moves": [{"object": "<id>", "slot": "<name>"}]}. Use the ids '
            "exactly as written above. Leave out any object the speaker did not move; "
            'answer {"moves": []} if the speaker moved none of them.\n\n'
            "A slot must be one of:\n"
            f"{', '.join(r2v_named_placement_slots())}\n\n"
            "Reading the slots:\n"
            "- Raising or lifting something (raise, lift, elevate, hold up) puts it in a "
            "hand: left-hand-overhead or right-hand-overhead.\n"
            "- head-top is only for balancing it on the crown of the head with both "
            "hands free (balance it on the head, rest it on top of the head). Raising "
            "it to head height and raising it above the head name the same height, but "
            "a hand is still holding it up, so those are -overhead slots, not "
            "head-top.\n"
            "- Placing the object's base on the crown while a named hand keeps steadying "
            "it uses left-hand-head-top or right-hand-head-top; both-hands-head-top "
            "keeps both hands in contact. These end with contact on the hair and the "
            "named hands, unlike an overhead hold or a hands-free balance. A sequence "
            "that first raises the object and then places its base on the head ends "
            "at that contact, not suspended above it.\n"
            "- Lowering something (put down, lower, hang it down) brings it back to "
            "left-hand or right-hand, whatever it was doing before — off the head, "
            "down from overhead, out of a two-handed hold. Two objects lowered "
            "together take one hand each: one left-hand, one right-hand. "
            "On-surface is only for a speaker who names furniture or the floor "
            "(put it on the table, throw it on the floor, set it on the table). A "
            "plain 'put down' or 'lower' on its own is never on-surface.\n"
            "- hands is one object cradled in both arms. It is never the answer for "
            "two objects at once, and never the answer for an ordinary lowering.\n"
            "- left-hand and right-hand are the ordinary way to hold something, at "
            "chest height in front of the torso. Plain holding (hold it in the hand, "
            "hold it, carry it) means these.\n"
            "- An -overhead slot is a raised arm, not an ordinary hold, so an object "
            "already in one does not satisfy a request to hold it in the hand — that "
            "request brings it down to left-hand or right-hand. Answer with an "
            "-overhead slot only when the speaker asked to raise something this turn.\n"
            "- left-knee and right-knee hold the object on a knee (place it on the "
            "knee, put it on the left knee, on her knee). A standing subject cannot "
            "rest it there unaided, so the hand on that side keeps it there and holds "
            "nothing else. With no side named, the knee is on the side whose hand is "
            "free once the other moves are done.\n"
            "- Sides never change on their own. An object currently on the left stays "
            "on the left and an object on the right stays on the right, whatever else "
            "changes about how it is held: right-hand becomes right-hand-overhead, "
            "left-hand-overhead becomes left-hand. Move an object across to the other "
            "side only when the speaker names that side, or when a knee needs the hand "
            "that is free. An object with no side at "
            "all — it was in hands, on the head, or on a surface — is the only kind "
            "that gets a side picked for it, and it takes one the others leave free.\n\n"
            "One object per hand and one object per slot, except on-surface, which "
            "holds any number. Two objects may swap places, and an object the speaker "
            "did not mention stays where it is.\n\n"
            "If the speaker named a body part no slot above covers — a thigh, a "
            "shoulder blade, the top of a foot — you must answer with "
            '{"object": "<id>", "anchor": "<body part>", "support": "<phrase>", '
            '"hands": [<hands>], "above_head": <true or false>} for that object '
            "instead of a slot, where support is one of: "
            f"{', '.join(sorted(_SUPPORT_PHRASES))}. "
            'hands lists the hands that grip the object there, as "left", "right", '
            "both, or none. A shoulder that carries the object spends no hand, so "
            "its hands is []. A thigh or the lap cannot hold an object up while the "
            "subject stands, so a hand keeps it there: pick a side whose hand is free "
            "once the other moves are done, and name that side in the anchor and in "
            'hands, as "<side> thigh" with hands ["<side>"]. '
            "A hand named in hands cannot hold anything else. above_head is true "
            "only when the object ends up higher than the top of the head. "
            "Do not substitute a slot from the list for a body part it does not name."
        ),
        speech=str(speech or ""),
        arrangement=r2v_placement_arrangement(layers),
    )


def adopt_r2v_placement_assignment(
    request: R2VPlacementAssignmentRequest,
    reply: str,
    layers,
) -> tuple[R2VPlacementMove, ...] | None:
    """Check a proposal against the table and the queue, then record it."""

    if not isinstance(request, R2VPlacementAssignmentRequest):
        raise TypeError("request must be an R2VPlacementAssignmentRequest")
    moves = parse_r2v_placement_assignment(reply, layers, speech=request.speech)
    if (
        moves is None
        or _surface_for_a_body_part(request.speech, moves)
        or _substitutes_a_slot_for_a_body_part(request.speech, moves)
        or _leaves_out_the_knee(request.speech, moves)
        or _keeps_an_object_out_of_its_named_hand(request.speech, moves, layers)
        or _drops_requested_head_support(request.speech, moves, layers)
        or _takes_the_hand_of_an_object_left_alone(request.speech, moves, layers)
        or _stands_in_for_a_missing_object(request.speech, moves, layers)
    ):
        return None
    remember_r2v_placement_assignment(
        request.speech,
        request.arrangement,
        tuple((move.reference_id, move.slot) for move in moves),
    )
    if len(moves) == 1:
        remember_r2v_placement_speech(request.speech, moves[0].slot)
    return moves


def _drops_requested_head_support(speech, moves, layers) -> bool:
    """A proposal must keep each named object's own requested crown contact."""

    if not moves:
        return False
    scopes = r2v_placement_clause_scopes(speech, layers)
    if scopes is None:
        return False
    destinations = {layer.id: layer.semantic_slot for layer in layers}
    destinations.update((move.reference_id, move.slot) for move in moves)
    original = {layer.id: layer.semantic_slot for layer in layers}
    for reference_id, scope in scopes.items():
        contacts = r2v_crown_contact_clauses(scope)
        if not contacts:
            continue
        endpoint = r2v_crown_placement_endpoint(scope)
        expected = (
            _named_held_object_slot(
                endpoint,
                current_slot=original[reference_id],
                active_layers=tuple(layer for layer in layers if layer.id != reference_id),
            )
            if endpoint
            else original[reference_id]
        )
        if expected is not None and destinations[reference_id] != expected:
            return True
    return False


def r2v_placement_clause_scopes(speech, layers) -> dict[str, str] | None:
    """Group clauses and adjacent continuations by explicitly named object. Repeated names continue the
    same scope, new single objects start a new scope, and multi-object clauses remain collective for
    joint-placement planning."""

    held = _held_objects(layers)
    scopes: dict[str, list[str]] = {}
    owner: str | None = None
    prefix: list[str] = []
    for clause in _CLAUSE_SPLIT_RE.split(str(speech or "")):
        if not clause.strip():
            continue
        named = [layer.id for layer in held if names_r2v_reference_entity(clause, layer)]
        if len(named) > 1:
            return None
        if named:
            owner = named[0]
            scopes.setdefault(owner, []).extend(prefix)
            prefix.clear()
        if owner is None:
            prefix.append(clause)
        else:
            scopes.setdefault(owner, []).append(clause)
    if not scopes:
        return {held[0].id: str(speech)} if len(held) == 1 else None
    return {reference_id: "; ".join(clauses) for reference_id, clauses in scopes.items()}


def r2v_crown_placement_endpoint(scope: str) -> str:
    """Extract the final executable placement and its trailing support clauses so intermediate or
    negated crown contacts do not override the final destination."""

    if not r2v_crown_contact_clauses(scope):
        return scope
    selected: list[str] = []
    blocked = False
    for part in _CLAUSE_SPLIT_RE.split(scope):
        for clause in re.split(r"\b(?:and\s+)?then\b", part, flags=re.I):
            contacts = r2v_crown_contact_clauses(clause)
            if contacts and not any(executable for _text, executable in contacts):
                blocked = True
                continue
            if not contacts and r2v_steadying_hands(clause):
                if not blocked and selected:
                    selected.append(clause)
                continue
            candidate = _placement_without_unchanged_hand_clauses(clause)
            if candidate.strip() and names_held_object_destination(candidate):
                selected = [clause]
                blocked = False
            elif not blocked and selected:
                selected.append(clause)
    return "; ".join(selected)


def _stands_in_for_a_missing_object(
    speech: str,
    moves: tuple[R2VPlacementMove, ...],
    layers,
) -> bool:
    """Return whether a proposal moves an unnamed held object while an explicitly named object is
    absent from held items."""

    if not r2v_speech_moves_missing_object(speech, layers):
        return False
    by_id = {layer.id: layer for layer in layers}
    return any(
        move.reference_id in by_id
        and not names_r2v_reference_entity(speech, by_id[move.reference_id])
        for move in moves
    )


def _surface_for_a_body_part(speech: str, moves: tuple[R2VPlacementMove, ...]) -> bool:
    """Return whether a proposal assigns a surface slot when the speaker specified only a body part and
    no surface."""

    if not any(r2v_slot_is_surface_borne(move.slot) for move in moves):
        return False
    if not _UNKNOWN_PLACEMENT_RE.search(_normalized_request(speech)):
        return False
    text = str(speech or "")
    for slot in r2v_surface_borne_slots():
        pattern = r2v_object_placement(slot).pattern
        if pattern is not None and pattern.search(text):
            return False
    return True


def _leaves_out_the_knee(speech: str, moves: tuple[R2VPlacementMove, ...]) -> bool:
    """Return whether the utterance requests a knee placement that a non-empty proposal omits."""

    knee = r2v_object_placement("left-knee").pattern
    if not moves or knee is None:
        return False
    if not knee.search(_NEGATED_PLACEMENT_RE.sub(" ", str(speech or ""))):
        return False
    return not any(r2v_object_placement(move.slot).pattern is knee for move in moves)


def _keeps_an_object_out_of_its_named_hand(
    speech: str,
    moves: tuple[R2VPlacementMove, ...],
    layers,
) -> bool:
    """Return whether a non-empty proposal fails to place an object into the hand explicitly named for
    it in its own clause."""

    if not moves:
        return False
    held = _held_objects(layers)
    ends_up = {layer.id: layer.semantic_slot for layer in held}
    ends_up.update((move.reference_id, move.slot) for move in moves)
    for clause in _CLAUSE_SPLIT_RE.split(_NEGATED_PLACEMENT_RE.sub(" ", str(speech or ""))):
        named = [layer for layer in held if names_r2v_reference_entity(clause, layer)]
        if len(named) != 1:
            continue
        for side, pattern in (("left", _MOVE_TO_LEFT_HAND_RE), ("right", _MOVE_TO_RIGHT_HAND_RE)):
            if pattern.search(clause) and side not in r2v_slot_occupied_hands(ends_up[named[0].id]):
                return True
    return False


def _takes_the_hand_of_an_object_left_alone(
    speech: str,
    moves: tuple[R2VPlacementMove, ...],
    layers,
) -> bool:
    """Return whether a proposal displaces an unmentioned object from its hand when the speaker did not
    specify that hand's side, both hands, or an object-free utterance."""

    if not moves:
        return False
    text = _NEGATED_PLACEMENT_RE.sub(" ", str(speech or ""))
    held = _held_objects(layers)
    named = {layer.id for layer in held if names_r2v_reference_entity(text, layer)}
    if not named or _BOTH_HANDS_RE.search(text):
        return False
    sides_named = {
        side
        for side, pattern in (("left", _LEFT_SIDE_RE), ("right", _RIGHT_SIDE_RE))
        if pattern.search(text)
    }
    for layer in held:
        if layer.id in named:
            continue
        taken = {
            hand
            for move in moves
            if move.reference_id != layer.id
            for hand in r2v_slot_occupied_hands(move.slot)
        }
        if set(r2v_slot_occupied_hands(layer.semantic_slot)) & (taken - sides_named):
            return True
    return False


def _substitutes_a_slot_for_a_body_part(
    speech: str,
    moves: tuple[R2VPlacementMove, ...],
) -> bool:
    """Return whether a proposal substitutes a table slot (or cached composed slot) for a requested
    body part that the placement table does not cover and the utterance did not name."""

    text = str(speech or "")
    if not _UNKNOWN_PLACEMENT_RE.search(_normalized_request(text)):
        return False
    listed = set(r2v_named_placement_slots())
    if _named_held_object_slot(text) in listed:
        return False
    for move in moves:
        if move.slot not in listed:
            continue
        pattern = r2v_object_placement(move.slot).pattern
        if pattern is None or not pattern.search(text):
            return True
    return False


def parse_r2v_placement_assignment(
    reply: str,
    layers,
    *,
    speech: str | None = None,
) -> tuple[R2VPlacementMove, ...] | None:
    """Parse a placement proposal into a complete list of moves or reject the entire proposal. An empty
    list is valid when no objects move; if `speech` is given, an unspecified knee side may shift to
    a free hand."""

    match = _JSON_OBJECT_RE.search(str(reply or ""))
    if match is None:
        return None
    try:
        payload = json.loads(match.group(0))
    except (TypeError, ValueError):
        return None
    if not isinstance(payload, dict):
        return None
    raw_moves = payload.get("moves")
    if not isinstance(raw_moves, (list, tuple)):
        return None
    if not raw_moves:
        return ()

    held = _held_objects(layers)
    if not held:
        return None
    proposed: dict[str, dict] = {}
    for raw_move in raw_moves:
        if not isinstance(raw_move, dict):
            return None
        layer = _named_layer(raw_move.get("object"), held)
        if layer is None or layer.id in proposed:
            return None
        proposed[layer.id] = raw_move
    listed = set(r2v_named_placement_slots())
    unmoved = {
        hand
        for layer in held
        if layer.id not in proposed
        for hand in r2v_slot_occupied_hands(layer.semantic_slot)
    }
    side_named = True if speech is None else _names_a_leg_side(speech)
    assigned: dict[str, str] = {}
    for layer in sorted(
        (layer for layer in held if layer.id in proposed),
        key=lambda layer: (
            _raw_slot(proposed[layer.id]) not in listed
            or bool(_LOWER_LIMB_RE.search(_raw_slot(proposed[layer.id]).replace("-", " ")))
        ),
    ):
        taken = unmoved | {
            hand for slot in assigned.values() for hand in r2v_slot_occupied_hands(slot)
        }
        slot = _proposed_slot(
            proposed[layer.id],
            hands_free=_free_hands(layer.semantic_slot, taken),
            side_named=side_named,
        )
        if slot is None:
            return None
        assigned[layer.id] = slot
    if not _arrangement_is_sound(assigned, held):
        return None
    return tuple(
        R2VPlacementMove(reference_id=layer.id, slot=assigned[layer.id])
        for layer in held
        if layer.id in assigned
    )


def _named_layer(raw_object, held):
    """The one held object a proposal means, or None if it is not one of them."""

    name = unicodedata.normalize("NFKC", str(raw_object or "")).strip()
    if not name:
        return None
    for layer in held:
        if layer.id == name:
            return layer
    matched = [layer for layer in held if names_r2v_reference_entity(name, layer)]
    return matched[0] if len(matched) == 1 else None


def _raw_slot(raw_move) -> str:
    return unicodedata.normalize("NFKC", str(raw_move.get("slot") or "")).strip().lower()


def _proposed_slot(
    raw_move,
    *,
    hands_free: Sequence[str] = ("left", "right"),
    side_named: bool = True,
) -> str | None:
    """The slot token a move resolves to, composing a new placement if needed."""

    raw_slot = _raw_slot(raw_move)
    if raw_slot:
        if not _LOWER_LIMB_RE.search(raw_slot.replace("-", " ")):
            return raw_slot if r2v_object_placement(raw_slot).slot else None
        placement = r2v_object_placement(raw_slot)
        if placement.slot:
            raw_move = {
                "support": next(
                    (
                        phrase
                        for phrase in _SUPPORT_PHRASES
                        if placement.destination.startswith(f"{phrase} the ")
                    ),
                    "resting on",
                ),
                "hands": sorted(placement.hands),
                "above_head": placement.overhead,
            }
        raw_move = {
            **raw_move,
            "anchor": raw_slot.replace("-", " "),
            "support": raw_move.get("support") or "resting on",
        }
    answer = parse_r2v_placement_answer(
        json.dumps(raw_move), hands_free=hands_free, side_named=side_named
    )
    return r2v_placement_from_answer(answer).slot if answer is not None else None


def _arrangement_is_sound(assigned: dict[str, str], held) -> bool:
    """Return whether all proposed moves are mutually compatible without conflicting destinations,
    ignoring unmentioned objects that the planner can relocate."""

    occupied: list[str] = []
    for _reference_id, slot in assigned.items():
        if any(r2v_object_slots_conflict(previous, slot) for previous in occupied):
            return False
        occupied.append(slot)
    return True


__all__ = [
    "R2VPlacementAnswer",
    "R2VPlacementAssignmentRequest",
    "R2VPlacementMove",
    "R2VPlacementRequest",
    "adopt_r2v_placement",
    "adopt_r2v_placement_assignment",
    "parse_r2v_placement_answer",
    "parse_r2v_placement_assignment",
    "r2v_placement_assignment_request",
    "r2v_placement_from_answer",
    "r2v_placement_request",
    "r2v_queue_placement_request",
    "r2v_requests_unnamed_placement",
    "r2v_speech_may_move_an_object",
]
