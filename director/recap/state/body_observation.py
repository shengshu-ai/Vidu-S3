"""Extract and format observed character body state from the latest settled frame as non-authoritative
pose evidence, deferring object identity and hand occupancy to the committed queue."""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

BODY_STATE_PARTS = (
    "stance",
    "torso",
    "head",
    "gaze",
    "screen_left_arm_hand",
    "screen_right_arm_hand",
    "legs_feet",
)

BODY_STATE_SYSTEM_PROMPT = (
    "You observe one video frame of a single person. Report the person's current body "
    "state as one JSON object with these keys, each a short English phrase taken from what "
    "is visible: "
    '"stance" (standing, sitting, kneeling or lying, and the support under the body such '
    'as floor, rug, sofa, chair or bed), "torso" (upright or leaning, and its direction '
    'relative to the camera), "head" (tilt and turn), "gaze" (where the eyes look), '
    '"screen_left_arm_hand" and "screen_right_arm_hand" (the arm and hand on the left and '
    "on the right half of the image: elbow bend, height, and where the hand rests or what "
    'it touches or grips), "legs_feet" (position of the legs and feet), "held_objects" (a '
    'list with one object per entry: {"name": ..., "color": ..., "hand": "screen-left", '
    '"screen-right", "both" or "none"}), and "unknown" (a list of the keys above whose body '
    "part the image hides or crops). Use screen-left and screen-right for every side. Write "
    "the state the frame shows at this instant. List every hidden part under unknown."
)
BODY_STATE_USER_PROMPT = "Describe this person's current body state."

_OBJECT_CONTACT_RE = re.compile(
    r"[,;]?\s*(?:\band\s+)?(?:\b(?:gripping|holding|holds?|grips?|grasping|grabbing|"
    r"supporting|carrying|cradling|clutching|cupping|pinching|squeezing|balancing)\b|"
    r"\bresting\s+(?:under|beneath|below)\b|"
    r"\b(?:wrapped|curled|closed)\s+around\s+(?:a|an|the)\b|"
    r"\b(?:resting|placed|lying)\s+on\s+top\s+of\b|\bon\s+top\s+of\s+(?:a|an|the)\b)[^,;.]*",
    re.IGNORECASE,
)
_COMMON_OBJECT_NOUNS = (
    "cup mug glass bottle jar can box gift present package parcel ball toy doll plush teddy "
    "bear phone smartphone camera book notebook card pen pencil bag purse basket flower "
    "flowers bouquet rose roses plant pot vase plate bowl tray racket bat umbrella fan "
    "microphone mic remote controller tablet laptop handle strap ribbon lid stem"
).split()
_HIDDEN_CLAUSE_RE = re.compile(
    r"\b(?:not\s+(?:visible|shown|seen|in\s+(?:the\s+)?(?:frame|view|shot|image|picture))|"
    r"(?:out\s+of|outside(?:\s+of)?|below|beneath|beyond|under)\s+(?:the\s+)?"
    r"(?:frame|view|shot|image|picture)|off[- ]?(?:screen|frame|camera)|"
    r"(?:cannot|can\s*not|can't)\s+be\s+seen|cropped|cut\s+off|invisible|unknown|unclear)\b|"
    r"^\s*(?:(?:partly|partially|mostly|fully)\s+)?(?:hidden|obscured|occluded)\b",
    re.IGNORECASE,
)
_LEADING_SUBJECT_RE = re.compile(
    r"^(?:(?:she|he|they|it)|the\s+(?:person|woman|man|girl|boy|character|subject))\s+"
    r"(?:is|are)\s+|^(?:(?:her|his|their|the)\s+)?(?:torso|upper\s+body|body|head|gaze|"
    r"legs(?:\s+and\s+feet)?)\s+(?:is|are)\s+",
    re.IGNORECASE,
)
_UNKNOWN_PART_RES = (
    ("legs_feet", re.compile(r"\blegs_feet\b|\b(?:legs?|knees?|lower\s+(?:body|half))\b", re.I)),
    ("torso", re.compile(r"\btorso\b", re.I)),
    ("head", re.compile(r"\bhead\b", re.I)),
    ("gaze", re.compile(r"\b(?:gaze|eyes?)\b", re.I)),
    ("stance", re.compile(r"\bstance\b", re.I)),
)
_ARM_WORD_RE = re.compile(r"\b(?:arms?|hands?|elbows?|wrists?|forearms?|fingers?)\b", re.I)
_BODY_WORDS = frozenset(
    "hand hands arm arms knee knees lap thigh thighs leg legs chest shoulder shoulders".split()
)
_SCREEN_SIDE_RE = re.compile(r"\bscreen[- ](left|right)\b", re.IGNORECASE)
_SIDE_PHRASE_RE = re.compile(
    r"\b(?P<owner>(?:her|his|their|its)\s+|the\s+(?:person|woman|man|girl|boy|subject|"
    r"character)'s\s+)?(?:the\s+)?(?P<screen>screen[- ])?(?P<side>left|right)"
    r"(?P<part>\s+(?:knee|thigh|leg|ankle|foot|hip|shin|hand|arm|shoulder|wrist|elbow)s?)?\b",
    re.IGNORECASE,
)
_CLOTHING_CLAUSE_RE = re.compile(r",?\s*\bwearing\b[^,;.]*", re.IGNORECASE)
_DANGLING_HAND_RE = re.compile(
    r"(?:^|,)\s*(?:(?:the|her|his|their)\s+)?(?:hands?|fingers?|palms?)\s*$", re.IGNORECASE
)
_FACES_CAMERA_RE = re.compile(
    r"\b(?:fac(?:es|ing)\s+(?:the\s+)?(?:camera|viewer|lens|forward|front)|front-facing|"
    r"toward(?:s)?\s+the\s+camera)\b",
    re.IGNORECASE,
)
_TURNED_AWAY_RE = re.compile(
    r"\b(?:back\s+to\s+the\s+camera|faces?\s+away|facing\s+away|profile|sideways|"
    r"turned\s+(?:to\s+the\s+side|away))\b",
    re.IGNORECASE,
)
_MIRROR = {"left": "right", "right": "left"}


@dataclass(frozen=True)
class BodyStateMoment:
    """The settled moment a frame shows; an observation of that frame is bound to it."""

    epoch: int
    queue_revision: int
    body_generation: int

    @property
    def body(self) -> tuple[int, int]:
        """What the body's state depends on; a new epoch alone leaves it unchanged."""

        return (self.queue_revision, self.body_generation)


@dataclass(frozen=True)
class BodyStateObservation:
    """One observed body state, bound to the media it was read from."""

    parts: Mapping[str, str]
    held_objects: tuple[tuple[str, str], ...] = ()
    unknown: tuple[str, ...] = ()
    epoch: int = 0
    queue_revision: int = 0
    body_generation: int = 0
    pts_ms: int | None = None
    model: str = ""

    def __post_init__(self) -> None:
        parts = {
            key: " ".join(str(value).split())
            for key, value in dict(self.parts).items()
            if key in BODY_STATE_PARTS and isinstance(value, str) and value.strip()
        }
        object.__setattr__(self, "parts", parts)
        for name in ("epoch", "queue_revision", "body_generation"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a non-negative integer")
        if self.pts_ms is not None and (
            isinstance(self.pts_ms, bool) or not isinstance(self.pts_ms, int) or self.pts_ms < 0
        ):
            raise ValueError("pts_ms must be a non-negative integer or None")

    @property
    def faces_camera(self) -> bool:
        """Whether screen sides can be mirrored into the character's own sides."""

        torso = self.parts.get("torso", "")
        head = self.parts.get("head", "")
        if _TURNED_AWAY_RE.search(torso) or _TURNED_AWAY_RE.search(head):
            return False
        if _FACES_CAMERA_RE.search(torso):
            return True
        return bool(
            _FACES_CAMERA_RE.search(head)
            or re.search(r"\b(?:camera|lens)\b", self.parts.get("gaze", ""), re.IGNORECASE)
        )

    def as_dict(self) -> dict[str, object]:
        return {
            "parts": dict(self.parts),
            "held_objects": [list(pair) for pair in self.held_objects],
            "unknown": list(self.unknown),
            "epoch": self.epoch,
            "queue_revision": self.queue_revision,
            "body_generation": self.body_generation,
            **({"pts_ms": self.pts_ms} if self.pts_ms is not None else {}),
            **({"model": self.model} if self.model else {}),
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, object]) -> BodyStateObservation:
        if not isinstance(raw, Mapping):
            raise ValueError("serialized body state must be a mapping")
        parts = raw.get("parts") or {}
        held = raw.get("held_objects") or []
        unknown = raw.get("unknown") or []
        if not isinstance(parts, Mapping):
            raise ValueError("body state parts must be a mapping")
        if not isinstance(held, list) or not isinstance(unknown, list):
            raise ValueError("body state held_objects and unknown must be lists")
        return cls(
            parts={str(key): str(value) for key, value in parts.items()},
            held_objects=tuple(
                (str(pair[0]), str(pair[1]))
                for pair in held
                if isinstance(pair, (list, tuple)) and len(pair) == 2
            ),
            unknown=tuple(str(item) for item in unknown),
            epoch=_counter(raw.get("epoch", 0)),
            queue_revision=_counter(raw.get("queue_revision", 0)),
            body_generation=_counter(raw.get("body_generation", 0)),
            pts_ms=None if raw.get("pts_ms") is None else _counter(raw.get("pts_ms")),
            model=str(raw.get("model") or ""),
        )


def _counter(value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError("body state counters must be integers")
    return value


def parse_body_state_observation(
    text: str,
    *,
    epoch: int,
    queue_revision: int,
    body_generation: int,
    pts_ms: int | None = None,
    model: str = "",
) -> BodyStateObservation | None:
    """Parse the model's JSON answer; None when it holds no usable part."""

    raw = _json_object(text)
    if raw is None:
        return None
    held: list[tuple[str, str]] = []
    objects = raw.get("held_objects")
    for item in objects if isinstance(objects, list) else ():
        if not isinstance(item, Mapping):
            continue
        name = " ".join(str(item.get("name") or "").split())
        where = " ".join(
            str(
                item.get("hand")
                or item.get("gripped_by")
                or item.get("grip")
                or item.get("held_by")
                or ""
            ).split()
        )
        if name:
            held.append((name, where))
    listed = raw.get("unknown")
    if isinstance(listed, str):
        listed = [listed]
    unknown = tuple(
        clean
        for clean in (
            " ".join(item.split())
            for item in (listed if isinstance(listed, list) else ())
            if isinstance(item, str)
        )
        if clean and clean.casefold() not in {"none", "n/a", "nothing"}
    )
    observation = BodyStateObservation(
        parts={key: raw[key] for key in BODY_STATE_PARTS if isinstance(raw.get(key), str)},
        held_objects=tuple(held),
        unknown=unknown,
        epoch=epoch,
        queue_revision=queue_revision,
        body_generation=body_generation,
        pts_ms=pts_ms,
        model=model,
    )
    return observation if observation.parts else None


def _json_object(text: str) -> dict | None:
    found = re.search(r"\{.*\}", str(text or ""), re.DOTALL)
    if found is None:
        return None
    try:
        value = json.loads(found.group(0))
    except json.JSONDecodeError:
        return None
    return value if isinstance(value, dict) else None


@dataclass(frozen=True)
class HeldHand:
    """Record a hand holding a reference in the committed queue, pairing the short caption `entity`
    name with the full `description` caption."""

    side: str
    entity: str
    description: str = ""


@dataclass(frozen=True)
class BodyStateSentences:
    """Per-part sentences in body order, and what the frame shows against the queue."""

    sentences: tuple[str, ...] = ()
    conflicts: tuple[str, ...] = ()

    @property
    def text(self) -> str:
        return " ".join(self.sentences)


def body_state_sentences(
    observation: BodyStateObservation,
    *,
    pronoun: str = "She",
    be: str = "is",
    possessive: str = "Her",
    held_hands: Iterable[HeldHand] = (),
) -> BodyStateSentences:
    """Format observed visible body state into one sentence per body part, omitting frame-observed
    object contact, taking held references from the queue, and using anatomical sides only when
    facing the camera."""

    parts = visible_body_parts(observation)
    faces = observation.faces_camera
    owner = possessive.lower()
    held = {hand.side: hand for hand in held_hands}
    nouns = _observed_object_nouns(observation)
    sentences: list[str] = []
    conflicts: list[str] = []
    written: set[str] = set()

    def sided(text: str) -> str:
        return _own_sides(_CLOTHING_CLAUSE_RE.sub("", text), faces, owner)

    if parts.get("stance"):
        sentences.append(_sentence(f"{pronoun} {be} {_stance_phrase(sided(parts['stance']))}"))
    if parts.get("torso"):
        sentences.append(_sentence(f"{possessive} torso is {_lowered(sided(parts['torso']))}"))
    if parts.get("head"):
        sentences.append(_sentence(f"{possessive} head is {_lowered(sided(parts['head']))}"))
    if parts.get("gaze"):
        looks = "look" if be == "are" else "looks"
        sentences.append(_gaze_sentence(sided(parts["gaze"]), f"{pronoun} {looks}", possessive))
    arms = []
    for screen_side in ("left", "right"):
        text = parts.get(f"screen_{screen_side}_arm_hand", "")
        if not text:
            continue
        side = _MIRROR[screen_side] if faces else None
        arms.append(
            {
                "screen_side": screen_side,
                "side": side,
                "text": text,
                "observed": _observed_object(observation, screen_side),
                "pose": sided(_without_object_contact(text, nouns)),
                "hold": held.get(side) if side else None,
                "doubt": False,
            }
        )
    swapped = False
    for arm in arms:
        hold, observed, side = arm["hold"], arm["observed"], arm["side"]
        if hold is not None:
            if observed and hold.description and not _names_reference(observed, hold):
                conflicts.append(
                    f"the queue holds {hold.entity} in the {side} hand; "
                    f"the frame shows {observed} there"
                )
                arm["doubt"] = True
            elif not observed and not _OBJECT_CONTACT_RE.search(arm["text"]):
                conflicts.append(
                    f"the queue holds {hold.entity} in the {side} hand; "
                    "the frame shows that hand empty"
                )
                arm["doubt"] = True
        elif side and observed:
            for other in held.values():
                if other.side != side and _names_reference(observed, other):
                    conflicts.append(
                        f"the queue holds {other.entity} in the {other.side} hand; "
                        f"the frame shows it in the {side} hand"
                    )
                    swapped = True
    for arm in arms:
        hold, side, pose = arm["hold"], arm["side"], arm["pose"]
        if swapped or arm["doubt"]:
            pose = ""
        if hold is not None:
            written.add(hold.side)
            sentences.append(
                _sentence(
                    f"{possessive} {side} hand holds {hold.entity}"
                    + (f", with {pose}" if pose else "")
                )
            )
        elif pose:
            name = (
                f"{possessive} {side} arm"
                if side
                else f"The arm on the screen-{arm['screen_side']} side"
            )
            sentences.append(_sentence(f"{name} is posed with {pose}"))
    for side in ("left", "right"):
        hold = held.get(side)
        if hold is not None and side not in written:
            sentences.append(_sentence(f"{possessive} {side} hand holds {hold.entity}"))
    if parts.get("legs_feet"):
        sentences.append(_legs_sentence(sided(parts["legs_feet"]), possessive))
    return BodyStateSentences(tuple(sentences), tuple(conflicts))


def visible_body_parts(observation: BodyStateObservation) -> dict[str, str]:
    """Extract visible body parts from an observation, omitting `unknown` parts and clauses describing
    out-of-frame pieces."""

    hidden = _unknown_parts(observation.unknown)
    visible: dict[str, str] = {}
    for key, text in observation.parts.items():
        if key in hidden:
            continue
        kept = ", ".join(
            clause
            for clause in re.split(r"\s*[,;]\s*", _LEADING_SUBJECT_RE.sub("", text).strip())
            if clause and not _HIDDEN_CLAUSE_RE.search(clause)
        )
        if kept.strip(" .,"):
            visible[key] = kept
    return visible


def _unknown_parts(unknown: Iterable[str]) -> frozenset[str]:
    hidden: set[str] = set()
    for item in unknown:
        for key, pattern in _UNKNOWN_PART_RES:
            if pattern.search(item):
                hidden.add(key)
        text = item.casefold()
        for screen_side in ("left", "right"):
            if f"screen_{screen_side}_arm_hand" in text:
                hidden.add(f"screen_{screen_side}_arm_hand")
        if _ARM_WORD_RE.search(text):
            sides = set(re.findall(r"\b(left|right)\b", text))
            for screen_side in sides or {"left", "right"}:
                if sides or re.search(r"\b(?:both|arms|hands)\b", text):
                    hidden.add(f"screen_{screen_side}_arm_hand")
    return frozenset(hidden)


def _own_sides(text: str, faces: bool, owner: str) -> str:
    """Convert screen-side references to the character's anatomical sides for a camera-facing body
    while preserving already-anatomical or bare directional terms."""

    if not faces:
        return text

    def own(found: re.Match[str]) -> str:
        side = found["side"].casefold()
        part = (found["part"] or "").lower()
        if found["screen"]:
            return f"{owner} {_MIRROR[side]}{part}"
        if found["owner"]:
            return f"{owner} {side}{part}"
        if part:
            return f"{owner} {_MIRROR[side]}{part}"
        return found.group(0)

    return _SIDE_PHRASE_RE.sub(own, text)


def _sentence(text: str) -> str:
    text = " ".join(text.split()).strip(" ,;")
    return text if text.endswith((".", "!", "?")) else f"{text}."


def _lowered(text: str) -> str:
    text = text.strip().rstrip(".")
    return text[:1].lower() + text[1:] if text[:2] != text[:2].upper() else text


def _stance_phrase(stance: str) -> str:
    return re.sub(r"^(sitting|standing|kneeling|lying)\s*,\s*", r"\1 ", _lowered(stance))


def _gaze_sentence(gaze: str, looks: str, possessive: str) -> str:
    text = _lowered(gaze)
    eyes = re.match(r"^(?:(?:her|his|their|the)\s+)?eyes\s+(?:are\s+)?(?P<rest>.+)$", text)
    if eyes:
        text = eyes["rest"]
        if not re.match(r"^(?:looking|gazing)\b", text):
            return _sentence(f"{possessive} eyes are {text}")
    looking = re.match(r"^(?:looking|gazing)\s+(?P<rest>.+)$", text)
    if looking:
        return _sentence(f"{looks} {looking['rest']}")
    if re.match(r"^(?:directly|straight|down|up|toward|towards|at)\b", text):
        return _sentence(f"{looks} {text}")
    if re.match(r"^(?:closed|shut|half-closed|half\s+closed|downcast|lowered)\b", text):
        return _sentence(f"{possessive} eyes are {text}")
    return _sentence(f"{possessive} gaze is {text}")


def _legs_sentence(legs: str, possessive: str) -> str:
    text = _lowered(legs)
    if re.match(
        r"^(?:crossed|folded|bent|extended|stretched|tucked|together|apart|straight)\b", text
    ):
        return _sentence(f"{possessive} legs are {text}")
    return _sentence(f"{possessive} legs and feet rest with {text}")


def _observed_object(observation: BodyStateObservation, screen_side: str) -> str:
    for name, where in observation.held_objects:
        sides = {side.casefold() for side in _SCREEN_SIDE_RE.findall(where)}
        if sides == {screen_side}:
            return name
    return ""


def reference_name(description: str) -> str:
    """A short name for a reference from its caption: "the tall ceramic mug"."""

    head = re.split(
        r"[,;.!?\n]|\b(?:with|without|in|on|at|against|near|beside|behind|under|above|"
        r"holding|held|wearing|showing|featuring|that|which|whose)\b",
        " ".join(str(description or "").split()),
        maxsplit=1,
        flags=re.IGNORECASE,
    )[0].strip()
    head = re.sub(r"^(?:a|an|the|one)\s+", "", head, flags=re.IGNORECASE).strip()
    return f"the {head[:1].lower()}{head[1:]}" if head else "the object"


def _observed_object_nouns(observation: BodyStateObservation) -> tuple[str, ...]:
    """The head noun of every object the frame shows held: "gift box" -> "box"."""

    nouns = []
    for name, _where in observation.held_objects:
        words = [word for word in re.findall(r"[a-z]+", name.casefold()) if len(word) > 2]
        if words and words[-1] not in _BODY_WORDS:
            nouns.append(words[-1])
    return tuple(dict.fromkeys(nouns))


def _names_reference(observed: str, hold: HeldHand) -> bool:
    words = {word for word in re.findall(r"[a-z]+", observed.casefold()) if len(word) > 2}
    return bool(words & set(re.findall(r"[a-z]+", hold.description.casefold())))


def _without_object_contact(text: str, nouns: Iterable[str] = ()) -> str:
    """Strip clauses describing hand-object contact or held objects from an arm and hand pose
    description."""

    pose = _OBJECT_CONTACT_RE.sub("", text)
    names = tuple(dict.fromkeys((*nouns, *_COMMON_OBJECT_NOUNS)))
    named = re.compile(r"\b(?:" + "|".join(map(re.escape, names)) + r")(?:e?s)?\b", re.I)
    pose = ", ".join(
        clause for clause in re.split(r"\s*[,;]\s*", pose) if clause and not named.search(clause)
    )
    pose = re.sub(r"\s*,\s*,", ",", pose).strip(" ,;.")
    pose = _DANGLING_HAND_RE.sub("", pose).strip(" ,;.")
    return _lowered(pose) if pose else ""


__all__ = [
    "BODY_STATE_PARTS",
    "BODY_STATE_SYSTEM_PROMPT",
    "BODY_STATE_USER_PROMPT",
    "BodyStateMoment",
    "BodyStateObservation",
    "BodyStateSentences",
    "HeldHand",
    "body_state_sentences",
    "parse_body_state_observation",
    "reference_name",
    "visible_body_parts",
]
