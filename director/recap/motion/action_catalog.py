"""Built-in action vocabulary and per-prompt hold durations."""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import Literal

from .camera import compiled_shot_hold_seconds
from ..language import command_text

ActionPlanningMode = Literal["specialized", "atomic"]
FRONT_FACING_RECOVERY_HOLD_SECONDS = 2.0
FULL_BODY_ROTATION_HOLD_SECONDS = 5.0
R2V_QUEUE_RECOMPOSITION_HOLD_SECONDS = 5.0
R2V_WALK_THROUGH_HOLD_SECONDS = 15.0


@dataclass(frozen=True)
class BuiltinActionCapability:
    """One action family recognized by the deterministic planner."""

    id: str
    label: str
    planning_mode: ActionPlanningMode
    trigger_examples: tuple[str, ...]
    supports_count: bool = False
    default_count: int | None = None
    stop_supported: bool = True
    notes: str = ""


_ACTION_PATTERNS = {
    "stand": re.compile(
        r"\bstand(?:s|ing)?\b|\bris(?:e|es|en|ing)\b",
        re.IGNORECASE,
    ),
    "clap": re.compile(
        r"\bclap(?:s|ped|ping)?\b",
        re.IGNORECASE,
    ),
    "squat": re.compile(
        r"\bsquat|lower(?:s|ed|ing)? .*?(?:thigh|90 degrees)",
        re.IGNORECASE,
    ),
    "balance": re.compile(r"\bbalanc|single-leg", re.IGNORECASE),
    "sit": re.compile(
        r"\bsit(?:s|ting)?\s+(?:back|down)",
        re.IGNORECASE,
    ),
    "wave": re.compile(r"\bwave", re.IGNORECASE),
    "arm-motion": re.compile(
        r"\b(?:raise(?:s|d|ing)?|lift(?:s|ed|ing)?|lower(?:s|ed|ing)?|descend(?:s|ed|ing)?|extend(?:s|ed|ing)?|bend(?:s|ing)?|bent)\b",
        re.IGNORECASE,
    ),
    "accessory-transition": re.compile(
        r"\b(?:remove|take(?:s|n|ing)?\s+off|put(?:s|ting)?\s+on|wear(?:s|ing)?)\b.{0,64}\b(?:glasses|eyeglasses|spectacles|sunglasses|face\s+mask|mask|hat|cap|bonnet|helmet|headwear|headpiece|tiara|crown|watch|necklace|earrings?|bracelet|bangle|wristband|ring|brooch|hair\s+(?:tie|clip|pin)|headband|gloves?)\b",
        re.IGNORECASE,
    ),
    "turn": re.compile(
        r"\b(?:turn|spin|rotat)",
        re.IGNORECASE,
    ),
    "walk": re.compile(r"\bwalk", re.IGNORECASE),
    "jump": re.compile(r"\bjump", re.IGNORECASE),
    "nod": re.compile(r"\bnod(?:s|ded|ding)?\b", re.IGNORECASE),
    "shake": re.compile(r"\bshake(?:s|n|ing)?\b", re.IGNORECASE),
    "point": re.compile(r"\bpoint(?:s|ed|ing)?\b", re.IGNORECASE),
    "pick-place": re.compile(
        r"\bpick(?:s|ed|ing)?\s+up\b|\bplace(?:s|d|ing)?\b",
        re.IGNORECASE,
    ),
    "touch": re.compile(r"\btouch(?:es|ed|ing)?\b", re.IGNORECASE),
    "bow": re.compile(r"\bbow(?:s|ed|ing)?\b", re.IGNORECASE),
    "kneel": re.compile(r"\bkneel(?:s|ed|ing)?\b", re.IGNORECASE),
}

_FULL_BODY_ROTATION_PATTERN = re.compile(
    r"\b(?:(?:one|two|three|four|five|six|seven|eight|nine|ten|a|single|\d+)\s+full\s+(?:turns?|rotations?)|complet(?:e|es|ed|ing)\s+(?:(?:one|two|three|four|five|six|seven|eight|nine|ten|a|\d+)\s+)?(?:full|360[- ]degree)(?:\s+full[- ]body)?\s+(?:turns?|rotations?)|360[- ]degree(?:\s+full[- ]body)?\s+(?:turns?|rotations?)|spin(?:s|ning|ned)?(?:\s+around)?)\b",
    re.IGNORECASE,
)
_BODY_TURN_PATTERN = re.compile(
    r"\b(?:full\s+(?:body\s+)?turn|full-body\s+turn|spin(?:s|ning|ned)?|rotat(?:e|es|ed|ing|ion|ions)|pivot(?:s|ed|ing)?)\b|\bturn(?:s|ed|ing)?\s+(?:around|away|back|to|toward|through|\d+\s*degrees?)\b|\bturn(?:s|ed|ing)?.{0,32}\b(?:whole|entire)\s+body\b|\bturn(?:s|ed|ing)?.{0,24}\b(?:body|torso|hips)\b|\b(?:whole|entire)\s+body.{0,32}\bturn(?:s|ed|ing)?\b",
    re.IGNORECASE,
)
_LOCAL_TURN_VERB = (
    r"(?:turn(?:s|ed|ing)?|rotat(?:e|es|ed|ing|ion|ions)|"
    r"spin(?:s|ning|ned)?|pivot(?:s|ed|ing)?)"
)
_LOCAL_TURN_PART = r"(?:wrists?|palms?|hands?|forearms?|arms?|heads?|necks?)"
_LOCAL_TURN_TARGET = (
    r"(?:both\s+of\s+)?"
    r"(?:(?:the|a|my|your|his|her|its|their|\w+['’]s)\s+)?"
    r"(?:(?:raised|lowered|left|right|both)\s+)*" + _LOCAL_TURN_PART
)
_HELD_OBJECT_TURN_TARGET = (
    r"(?:(?:the|a|his|her|their)\s+)?(?:ball|bottle)\s+in\s+"
    r"(?:(?:the|his|her|their)\s+)?(?:(?:left|right)\s+)?hand"
)
_LOCAL_MOVEMENT_TARGET = rf"(?:{_LOCAL_TURN_TARGET}|{_HELD_OBJECT_TURN_TARGET})"
_BODY_TURN_TARGET = (
    r"(?:(?:the|my|your|his|her|its|their)\s+)?"
    r"(?:(?:whole|entire|upper|lower)\s+)?(?:body|torso|hips)\b"
)
_NEGATED_BODY_TURN_PATTERN = re.compile(
    rf"\b(?:without\s+|(?:do|does|did)\s+not\s+){_LOCAL_TURN_VERB}\s+{_BODY_TURN_TARGET}",
    re.IGNORECASE,
)
_TURN_TARGET_JOIN = r"\s*(?:,\s*(?:and\s+)?|and\s+|as\s+well\s+as\s+|along\s+with\s+)(?:then\s+)?"
_SHARED_BODY_TURN_TARGET_PATTERN = re.compile(
    rf"(?:{_TURN_TARGET_JOIN}{_LOCAL_MOVEMENT_TARGET}\b)*{_TURN_TARGET_JOIN}{_BODY_TURN_TARGET}"
    r"(?!\s+(?:stays?|remains?)\s+(?:still|motionless|stationary)\b)",
    re.IGNORECASE,
)
_LOCAL_TURN_PATTERN = re.compile(
    rf"\b{_LOCAL_TURN_VERB}\s+"
    rf"(?:(?:slightly|gently|slowly|briefly|only|just)\s+)*"
    rf"(?:(?:of|at)\s+)?{_LOCAL_MOVEMENT_TARGET}\b|"
    rf"\b{_LOCAL_TURN_PART}\s+"
    rf"(?:(?:is|are|was|were|will|can|should|slightly|gently|slowly|briefly)\s+)*"
    rf"{_LOCAL_TURN_VERB}\b",
    re.IGNORECASE,
)
_LOCAL_PRONOUN_POSE = (
    r"(?:upright|centered|centred|steady|stable|still|level|raised|lowered|relaxed)"
)
_LOCAL_PRONOUN_TURN_PATTERN = re.compile(
    r"\b(?:keep(?:s|ing)?|kept|hold(?:s|ing)?|held)[ \t]+"
    r"(?:(?:the|a|my|your|his|her|its|their)[ \t]+)?"
    r"(?:(?:left|right|raised|lowered)[ \t]+)*"
    r"(?P<part>wrist|palm|hand|forearm|arm|head|neck)[ \t]+"
    rf"{_LOCAL_PRONOUN_POSE}(?:[ \t]+and[ \t]+{_LOCAL_PRONOUN_POSE})*"
    r"[ \t]*,?[ \t]+(?:and[ \t]+(?:then[ \t]+)?|then[ \t]+)"
    rf"(?P<turn>{_LOCAL_TURN_VERB}[ \t]+"
    r"(?:(?:slightly|gently|slowly|smoothly|briefly|only|just)[ \t]+)*it)\b",
    re.IGNORECASE,
)
_LOCAL_HEAD_CONTINUATION_PATTERN = re.compile(
    r"[ \t]+(?:(?:slightly|gently|slowly|smoothly|briefly)[ \t]+)*"
    r"to[ \t]+(?:the[ \t]+)?(?:left|right)"
    r"(?:[ \t]+until[ \t]+(?:her|his|their)[ \t]+(?:left|right)[ \t]+ear[ \t]+"
    r"approaches[ \t]+(?:her|his|their)[ \t]+(?:left|right)[ \t]+shoulder)?"
    r"(?:,[ \t]*pauses?[ \t]+briefly)?"
    r"(?:,?[ \t]+(?:and[ \t]+)?returns?[ \t]+to[ \t]+the[ \t]+cent(?:er|re))?"
    r"[ \t]+(?:before|then|and[ \t]+then)[ \t]+"
    r"(?P<turn>rotat(?:e|es|ing)|turn(?:s|ing)?)[ \t]+"
    r"(?:(?:slightly|gently|slowly|smoothly|briefly)[ \t]+)*"
    r"to[ \t]+(?:the[ \t]+)?(?:left|right)\b",
    re.IGNORECASE,
)
_PRONOUN_BODY_TARGET_PATTERN = re.compile(
    rf"\b(?:{_BODY_TURN_TARGET}|(?:hip|chest|waist)\b|"
    r"(?:the|my|your|his|her|its|their)[ \t]+(?:(?:upper|lower)[ \t]+)?back\b)"
    r"(?![ \t]+(?:(?:stays?|remains?)[ \t]+)?(?:still|motionless|stationary)\b)",
    re.IGNORECASE,
)
_LOCAL_ANATOMY_TURN_PATTERNS = (
    re.compile(
        r"\b(?:head|neck)[ \t]*,[ \t]*(?P<turn>pivot(?:s|ed|ing)?)[ \t]+at[ \t]+"
        r"(?:(?:the|her|his|their)[ \t]+)?cervical[ \t]+spine\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bwithout[ \t]+(?:significant[ \t]+)?eye[ \t]+(?P<turn>rotation)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"(?:^|(?<=[.!?;]))\s*(?:(?:her|his|their|the)[ \t]+)?shoulders?[ \t]+"
        r"(?:depress(?:es|ed|ing)?[ \t]+and[ \t]+)?"
        r"(?P<turn>rotat(?:e|es|ed|ing))[ \t]+downward\b",
        re.IGNORECASE,
    ),
)
_ANATOMY_SENTENCE_BOUNDARY = re.compile(r"[.!?](?!\d)")
_ANATOMY_BODY_ORIENTATION_PATTERN = re.compile(
    r"\b(?:fac(?:e|es|ed|ing)[ \t]+away|(?:back|side)[- \t]+fac(?:e|es|ed|ing))\b",
    re.IGNORECASE,
)
_LOCAL_ORIENTATION_SUBJECT = r"(?:head|neck|face|eyes?|gaze)"
_LOCAL_ORIENTATION_TURN_PATTERN = re.compile(
    r"(?:^|(?<=[.!?;]))\s*(?:her|his|their|the)\s+"
    rf"{_LOCAL_ORIENTATION_SUBJECT}"
    rf"(?:\s+and\s+(?:(?:her|his|their|the)\s+)?{_LOCAL_ORIENTATION_SUBJECT})*"
    r"\s+(?:(?:slightly|gently|slowly|smoothly|briefly)\s+)*"
    rf"(?P<turn>{_LOCAL_TURN_VERB})\b",
    re.IGNORECASE,
)
_LOCAL_ORIENTATION_END = re.compile(
    r"\s*(?:(?:slightly|gently|slowly|smoothly|briefly)\s+)*"
    r"(?:(?:to|towards?)\s+(?:(?:the|a)\s+)?"
    r"(?:camera(?:\s+lens)?|lens|left|right|window)(?:\s+directly)?)?"
    r"(?:\s+while\s+(?:her|his|their)\s+(?:torso|body|hips)\s+"
    r"(?:stays?|remains?)\s+(?:still|motionless|stationary))?\s*",
    re.IGNORECASE,
)
_OBJECT_TURN_VERB = r"(?:turn(?:s|ed|ing)?|rotat(?:e|es|ed|ing))"
_OBJECT_TURN_PATTERN = re.compile(
    rf"\b(?P<turn>{_OBJECT_TURN_VERB})[ \t]+"
    r"(?:(?:slightly|gently|slowly|smoothly|briefly|only|just)[ \t]+)*"
    r"(?:(?:the|a|his|her|their)[ \t]+)?"
    r"(?P<target>(?:(?:clear|glass)[ \t]+)*(?:ball|bottle)|"
    r"[a-z-]+(?:[ \t]+[a-z-]+){0,4}?)\b"
    r"(?P<relation>[ \t]+in[ \t]+(?:his|her|their)[ \t]+(?:left|right)[ \t]+hand"
    r"(?:[ \t]+around[ \t]+its[ \t]+(?:vertical[ \t]+)?axis)?"
    r"|[ \t]+around[ \t]+its[ \t]+(?:vertical[ \t]+)?axis|"
    r"(?=[,.;!?]|$|[ \t]+(?:(?:slightly|gently|slowly|smoothly|briefly)\b|"
    r"to[ \t]+(?:display|show)\b)))",
    re.IGNORECASE,
)
_OBJECT_TURN_PERSON_TARGET = re.compile(
    r"\b(?:body|torso|hips?|head|neck|waist|shoulders?|person|people|actor|"
    r"character|human|man|woman|boy|girl|child|baby|he|she|they|it|object|item|"
    r"target|other|another)\b",
    re.I,
)
_OBJECT_FINGER_DISPLAY = re.compile(
    r",\s*using\s+(?:his|her|their)\s+fingers\s+to\s+"
    r"(?P<turn>turn)\s+the\s+[a-z-]+\s+body\s+so\s+that\s+"
    r"the\s+[a-z-]+(?:\s+[a-z-]+){0,3}\s+liquid\s+and\s+the\s+"
    r"(?:[a-z-]+\s+){0,3}stopper\s+are\s+(?:clearly\s+)?displayed\s+"
    r"to\s+the\s+viewer\s*",
    re.I,
)
_OBJECT_TURN_CONTINUATION_PATTERN = re.compile(
    r"[ \t]*(?:,[ \t]*(?:(?:and[ \t]+)?then[ \t]+)?|[ \t]+and[ \t]+)"
    rf"(?P<turn>{_OBJECT_TURN_VERB}[ \t]+"
    r"(?:(?:slightly|gently|slowly|smoothly|briefly|only|just)[ \t]+)*it)\b",
    re.IGNORECASE,
)
_OBJECT_TURN_END_PATTERN = re.compile(
    r"[ \t]*(?:(?:slightly|gently|slowly|smoothly|briefly)[ \t]*)*"
    r"(?:around[ \t]+its[ \t]+vertical[ \t]+axis[ \t]+)?"
    r"(?:to[ \t]+(?:display|show)[ \t]+"
    r"(?:its[ \t]+(?:shape|body)|"
    r"the[ \t]+[a-z0-9-]+(?:[ \t]+[a-z0-9-]+){0,4}[ \t]+body[ \t]+and[ \t]+"
    r"the[ \t]+[a-z0-9-]+(?:[ \t]+[a-z0-9-]+){0,4}[ \t]+liquid[ \t]+inside|"
    r"the[ \t]+(?:(?:full[ \t]+)?body[ \t]+of[ \t]+the[ \t]+)?"
    r"(?:(?:clear|glass)[ \t]+)*(?:bottle|container|ball)(?:[ \t]+body)?"
    r"(?:[ \t]+and[ \t]+its[ \t]+[a-z]+(?:-[a-z]+)*[ \t]+contents)?)"
    r"(?:[ \t]+with[ \t]+its[ \t]+(?:transparent[ \t]+)?"
    r"[a-z]+(?:-[a-z]+)*[ \t]+liquid[ \t]+and[ \t]+cork[ \t]+stopper)?"
    r")?[ \t]*",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class _ObjectDisplayDetail:
    """Syntax of an owned object's geometry/contents; reference grounding is separate."""

    part: str
    modifiers: str
    contents: str | None


_OBJECT_DISPLAY_DETAIL = re.compile(
    r"(?:its|the)\s+(?:(?:(?:full|entire|complete)\s+)?"
    r"(?:side|circumference|perimeter)\s+of\s+(?:its|the)\s+)?"
    r"(?P<modifiers>(?:[a-z0-9-]+\s+){0,4}?)(?P<part>body|shape|surface|side)"
    r"(?:\s+and\s+(?:its|the)\s+(?P<contents>[a-z0-9-]+(?:\s+[a-z0-9-]+){0,4})"
    r"\s+liquid\s+(?:inside|within))?",
    re.I,
)
_OBJECT_MATERIAL_DISPLAY_DETAIL = re.compile(
    r"(?:its|the)\s+(?P<material>(?:(?:clear|transparent|translucent|matte|polished|"
    r"smooth|rough|natural)\s+)*(?:glass|metal|wood|rubber|foam|plastic|ceramic|"
    r"fabric|leather|paper|stone))"
    r"(?:\s+and\s+(?:its|the)\s+(?P<contents>[a-z0-9-]+(?:\s+[a-z0-9-]+){0,4})"
    r"\s+liquid\s+(?:inside|within))?",
    re.I,
)
_OBJECT_AXIS_DISPLAY_END = re.compile(
    r"\s*(?:(?:slightly|gently|slowly|smoothly|briefly|carefully)\s+)*"
    r"(?:around\s+its\s+(?:vertical\s+)?axis\s+)?"
    r"to\s+(?:display|show)\s+(?P<detail>.+?)\s*",
    re.I,
)


def _parse_object_display_detail(text: str) -> _ObjectDisplayDetail | None:
    """Consume a display purpose without treating additional actions as modifiers."""

    detail = _OBJECT_DISPLAY_DETAIL.fullmatch(text.strip())
    if detail is None:
        material = _OBJECT_MATERIAL_DISPLAY_DETAIL.fullmatch(text.strip())
        return (
            _ObjectDisplayDetail("material", material["material"].casefold(), material["contents"])
            if material is not None
            else None
        )
    modifiers = detail["modifiers"].strip().casefold()
    if set(re.findall(r"[a-z]+", modifiers)) & {
        "of",
        "his",
        "her",
        "their",
        "my",
        "your",
        "our",
        "another",
        "other",
        "and",
        "or",
        "to",
        "from",
        "in",
        "on",
    }:
        return None
    return _ObjectDisplayDetail(detail["part"].casefold(), modifiers, detail["contents"])


def _has_local_object_display_end(text: str) -> bool:
    end = _OBJECT_AXIS_DISPLAY_END.fullmatch(text)
    return end is not None and _parse_object_display_detail(end["detail"]) is not None


@dataclass(frozen=True)
class _StaticMaintenance:
    """One unchanged pose or support relation; its owner is validated by the caller."""

    kind: str
    target: str = ""
    owner: str = ""
    side: str = ""
    span: tuple[int, int] = (0, 0)


_STATIC_MAINTENANCE_START = re.compile(r",\s*(?:while\s+)?(?=(?:keeping|maintaining)\b)", re.I)
_STATIC_SUPPORT = re.compile(
    r"(?:keeping|maintaining)\s+"
    r"(?P<target>(?:the|this|that)\s+[a-z-]+(?:\s+[a-z-]+){0,8}?)"
    r"(?:['’]s\s+position)?\s+(?:(?:securely|steady|visible)\s+)*in\s+"
    r"(?P<owner>his|her|their)\s+(?:(?P<side>left|right)\s+)?hand(?!s(?=$|[\s.,;:!?]))",
    re.I,
)
_STATIC_GRIP = re.compile(
    r"maintaining\s+(?P<owner>his|her|their)\s+"
    r"(?:(?P<side>left|right)(?:[- ]hand)?\s+)?grip\s+on\s+"
    r"(?P<target>(?:the|this|that)\s+[a-z-]+(?:\s+[a-z-]+){0,8})",
    re.I,
)
_STATIC_BODY_STATE = re.compile(
    r"keeping\s+(?P<owner>his|her|their)\s+"
    r"(?P<parts>head and torso|head|torso)\s+(?:stable|steady)",
    re.I,
)
_STATIC_POSTURE = re.compile(
    r"(?:maintaining\s+(?P<owner>his|her|their)\s+upright\s+posture|"
    r"keeping\s+(?P<pose_owner>his|her|their)\s+posture\s+upright)",
    re.I,
)
_STATIC_OBJECT_STATE = re.compile(
    r"(?:keeping|maintaining)\s+"
    r"(?P<target>(?:the|this|that)\s+[a-z-]+(?:\s+[a-z-]+){0,8}?)\s+"
    r"(?:stable|steady|centered|centred|visible)"
    r"(?:\s+and\s+(?:stable|steady|centered|centred|visible))*"
    r"(?:\s+in\s+view)?",
    re.I,
)


def _parse_static_maintenance_tail(text: str) -> tuple[int, tuple[_StaticMaintenance, ...]] | None:
    """Parse independently coordinated static relations while preserving original spans, invalidating
    the parse on unknown conjuncts or operations."""

    for start in _STATIC_MAINTENANCE_START.finditer(text):
        tail = text[start.end() :].rstrip(".!? ")
        tail = re.sub(r"\s+throughout\s+(?:the|this)\s+transition$", "", tail, flags=re.I)
        clauses = re.split(r"\s+and\s+(?=(?:keeping|maintaining)\b)", tail, flags=re.I)
        parsed = []
        offset = 0
        for clause in clauses:
            clause_start = tail.index(clause, offset)
            offset = clause_start + len(clause)
            support = _STATIC_SUPPORT.fullmatch(clause) or _STATIC_GRIP.fullmatch(clause)
            body = _STATIC_BODY_STATE.fullmatch(clause)
            posture = _STATIC_POSTURE.fullmatch(clause)
            stable = _STATIC_OBJECT_STATE.fullmatch(clause)
            if support is not None:
                parsed.append(
                    _StaticMaintenance(
                        "support", support["target"], support["owner"], support["side"] or ""
                    )
                )
            elif body is not None:
                parsed.append(_StaticMaintenance("body-state", body["parts"], body["owner"]))
            elif posture is not None:
                parsed.append(
                    _StaticMaintenance("posture", owner=posture["owner"] or posture["pose_owner"])
                )
            elif stable is not None:
                parsed.append(_StaticMaintenance("object-state", stable["target"]))
            else:
                break
            parsed[-1] = replace(
                parsed[-1], span=(start.end() + clause_start, start.end() + offset)
            )
        else:
            return start.start(), tuple(parsed)
    return None


def _has_static_reference_support(text: str) -> bool:
    """Recognize support even when an unknown suffix prevents a complete static parse."""

    return _STATIC_SUPPORT.search(text) is not None or _STATIC_GRIP.search(text) is not None


_OBJECT_PART_DISPLAY = re.compile(
    r"\s*,\s*(?:(?:smoothly|slowly|gently|carefully)\s+)*"
    r"(?P<turn>turning|rotating)\s+(?P<part>.+?)\s+to\s+(?:display|show)\s+"
    r"(?P<detail>.+)",
    re.I,
)
_OBJECT_PART = r"(?:(?:[a-z0-9-]+)\s+){0,4}?(?:body|surface|side)"


def _object_part_belongs_to(part: str, target: str) -> bool:
    """Resolve only a local object's generic or explicitly owned geometric part."""

    if re.fullmatch(rf"(?:its|the)\s+{_OBJECT_PART}", part, re.I):
        return (
            re.search(
                r"\b(?:human|person|man|woman|character|whole|entire|full|complete|upper|lower)\b",
                part,
                re.I,
            )
            is None
        )
    possessive = re.fullmatch(
        rf"the\s+(?P<owner>[a-z-]+(?:\s+[a-z-]+){{0,4}})['’]s\s+{_OBJECT_PART}", part, re.I
    )
    of_owner = re.fullmatch(
        rf"the\s+{_OBJECT_PART}\s+of\s+the\s+(?P<owner>[a-z-]+(?:\s+[a-z-]+){{0,4}})",
        part,
        re.I,
    )
    owned = possessive or of_owner
    return owned is not None and owned["owner"].casefold() == target.casefold()


@dataclass(frozen=True)
class _LocalObjectPartDisplay:
    turn_span: tuple[int, int]
    detail: _ObjectDisplayDetail


def _parse_local_object_part_display(text: str, target: str) -> _LocalObjectPartDisplay | None:
    """Bind a display continuation to the same direct object and its static context."""

    maintenance = _parse_static_maintenance_tail(text)
    detail_text = text
    if maintenance is not None:
        start, clauses = maintenance
        if any(
            clause.kind != "object-state"
            or re.sub(r"^(?:the|this|that)\s+", "", clause.target, flags=re.I).casefold()
            != target.casefold()
            for clause in clauses
        ):
            return None
        detail_text = text[:start]
    display = _OBJECT_PART_DISPLAY.fullmatch(detail_text.rstrip(".!? "))
    if display is None or not _object_part_belongs_to(display["part"], target):
        return None
    detail = _parse_object_display_detail(display["detail"])
    return _LocalObjectPartDisplay(display.span("turn"), detail) if detail is not None else None


_ROTATION_CONTINUATION_PATTERN = re.compile(
    r"\b(?:current\s+back-facing\s+pose|remaining\s+half-turn)\b",
    re.IGNORECASE,
)

BUILTIN_ACTION_CAPABILITIES = (
    BuiltinActionCapability(
        id="stand",
        label="stand up",
        planning_mode="atomic",
        trigger_examples=("stand up",),
    ),
    BuiltinActionCapability(
        id="clap",
        label="clap",
        planning_mode="specialized",
        trigger_examples=("clap three times",),
        supports_count=True,
        default_count=2,
        notes="Fixed hand position, contact phase, and count rules.",
    ),
    BuiltinActionCapability(
        id="squat",
        label="squat",
        planning_mode="specialized",
        trigger_examples=("squat and stand back up",),
        notes="Splits the squat and return to standing into fixed phases.",
    ),
    BuiltinActionCapability(
        id="balance",
        label="balance on one leg",
        planning_mode="atomic",
        trigger_examples=("balance on one leg",),
    ),
    BuiltinActionCapability(
        id="sit",
        label="sit down",
        planning_mode="atomic",
        trigger_examples=("sit back down",),
    ),
    BuiltinActionCapability(
        id="wave",
        label="wave",
        planning_mode="atomic",
        trigger_examples=("wave",),
    ),
    BuiltinActionCapability(
        id="arm-motion",
        label="raise, lower, or bend an arm",
        planning_mode="atomic",
        trigger_examples=("raise one arm",),
    ),
    BuiltinActionCapability(
        id="accessory-transition",
        label="take off or put on a face or head accessory",
        planning_mode="atomic",
        trigger_examples=("take off the glasses",),
        notes="Frees one hand first, then completes an explicit hand-to-accessory path.",
    ),
    BuiltinActionCapability(
        id="turn",
        label="turn or spin around",
        planning_mode="specialized",
        trigger_examples=("spin twice",),
        supports_count=True,
        default_count=2,
        notes="Splits full rotations by turn and ends facing the camera.",
    ),
    BuiltinActionCapability(
        id="walk",
        label="walk",
        planning_mode="atomic",
        trigger_examples=("walk forward",),
    ),
    BuiltinActionCapability(
        id="jump",
        label="jump",
        planning_mode="atomic",
        trigger_examples=("jump",),
    ),
    BuiltinActionCapability(
        id="nod",
        label="nod",
        planning_mode="atomic",
        trigger_examples=("nod",),
    ),
    BuiltinActionCapability(
        id="shake",
        label="shake the head",
        planning_mode="atomic",
        trigger_examples=("shake the head",),
    ),
    BuiltinActionCapability(
        id="point",
        label="point",
        planning_mode="atomic",
        trigger_examples=("point left",),
    ),
    BuiltinActionCapability(
        id="pick-place",
        label="pick up or put down",
        planning_mode="atomic",
        trigger_examples=("pick up the cup",),
    ),
    BuiltinActionCapability(
        id="touch",
        label="touch",
        planning_mode="atomic",
        trigger_examples=("touch the shoulder",),
    ),
    BuiltinActionCapability(
        id="bow",
        label="bow",
        planning_mode="atomic",
        trigger_examples=("bow",),
    ),
    BuiltinActionCapability(
        id="kneel",
        label="kneel",
        planning_mode="atomic",
        trigger_examples=("kneel",),
    ),
)

_CAPABILITIES_BY_ID = {capability.id: capability for capability in BUILTIN_ACTION_CAPABILITIES}

_ACTION_PROMPT_HOLD_SECONDS = {
    "stand": 3.0,
    "clap": 4.0,
    "squat": 4.0,
    "balance": 3.0,
    "sit": 8.0,
    "wave": 2.5,
    "arm-motion": 2.5,
    "accessory-transition": 5.0,
    "turn": 5.0,
    "walk": 3.0,
    "jump": 2.5,
    "nod": 2.0,
    "shake": 2.0,
    "point": 2.5,
    "pick-place": 3.0,
    "touch": 2.5,
    "bow": 2.5,
    "kneel": 3.0,
}
_UNMATCHED_ACTION_PROMPT_HOLD_SECONDS = 3.0
_R2V_WALK_THROUGH_PATTERN = re.compile(
    r"\b0-2s\b.*\b2-3s\b.*\b3-15s\b.*\breferenced environment\b",
    re.IGNORECASE | re.DOTALL,
)
_R2V_QUEUE_RECOMPOSITION_PATTERN = re.compile(
    r"\bpositively re-establish\b.*\bcomplete active composition\b",
    re.IGNORECASE | re.DOTALL,
)
SCENE_ITEM_HOLD_SECONDS = 5.0
_SCENE_ITEM_PERFORMANCE = re.compile(
    r"\bthe place it was taken from is empty afterwards\b|\bsets it down on\b.*\bthen lowers\b",
    re.IGNORECASE | re.DOTALL,
)
_R2V_RECOMPOSE_BOILERPLATE = re.compile(
    r"\bImmediately recompose the first output frame\b"
    r".*(?:\bcomplete active target state\b|\brestored Image1 visual baseline\b)"
    r"|\bCarry the current visible state into the first output frame after this boundary\b"
    r".*\bcomplete target state arrives at the next boundary\b",
    re.IGNORECASE | re.DOTALL,
)


def match_builtin_actions(text: str) -> tuple[BuiltinActionCapability, ...]:
    """Return deterministic action families recognized in ``text``."""

    text = command_text(text)
    return tuple(
        _CAPABILITIES_BY_ID[action_id]
        for action_id, pattern in _ACTION_PATTERNS.items()
        if pattern.search(text)
    )


def contains_builtin_action(text: str) -> bool:
    text = command_text(text)
    return any(pattern.search(text) for pattern in _ACTION_PATTERNS.values())


def builtin_action_ids(text: str) -> set[str]:
    return {capability.id for capability in match_builtin_actions(text)}


def contains_full_body_rotation(text: str) -> bool:
    """Return whether text requests a complete rotation rather than a partial turn."""

    return bool(_FULL_BODY_ROTATION_PATTERN.search(command_text(text)))


def contains_turn_action(text: str) -> bool:
    """Return whether text contains any turn or rotation action."""

    return bool(_ACTION_PATTERNS["turn"].search(command_text(text)))


def _anatomy_turn_shares_body_context(text: str, match: re.Match[str]) -> bool:
    """A body target in this sentence makes the new local interpretation uncertain."""

    start, end = 0, len(text)
    for boundary in _ANATOMY_SENTENCE_BOUNDARY.finditer(text):
        if boundary.end() <= match.start():
            start = boundary.end()
        elif boundary.start() >= match.end():
            end = boundary.start()
            break
    return bool(
        _PRONOUN_BODY_TARGET_PATTERN.search(text, start, end)
        or _ANATOMY_BODY_ORIENTATION_PATTERN.search(text, start, end)
    )


def contains_body_turn_action(text: str) -> bool:
    """Return whether text requests body rotation rather than local movement."""

    text = _NEGATED_BODY_TURN_PATTERN.sub(lambda match: " " * len(match.group()), command_text(text))
    for match in _OBJECT_TURN_PATTERN.finditer(text):
        target = match["target"]
        if _OBJECT_TURN_PERSON_TARGET.search(target) or (
            not match["relation"]
            and re.fullmatch(r"(?:(?:clear|glass)\s+)*(?:ball|bottle)", target, re.I) is None
        ):
            continue
        boundary = _ANATOMY_SENTENCE_BOUNDARY.search(text, match.end())
        end = boundary.start() if boundary else len(text)
        continuation = _OBJECT_TURN_CONTINUATION_PATTERN.match(text, match.end())
        local_end = continuation.end() if continuation is not None else match.end()
        finger_display = _OBJECT_FINGER_DISPLAY.fullmatch(text[local_end:end])
        part_turn = (
            _parse_local_object_part_display(text[local_end:end], target)
            if match["relation"]
            else None
        )
        suffix = text[local_end:end]
        if (
            finger_display is None
            and part_turn is None
            and _OBJECT_TURN_END_PATTERN.fullmatch(suffix) is None
            and not _has_local_object_display_end(suffix)
        ):
            continue
        if part_turn is not None:
            start, stop = (local_end + offset for offset in part_turn.turn_span)
            text = text[:start] + " " * (stop - start) + text[stop:]
        if finger_display is not None:
            start, stop = finger_display.span("turn")
            start, stop = local_end + start, local_end + stop
            text = text[:start] + " " * (stop - start) + text[stop:]
        if continuation is not None:
            start, stop = continuation.span("turn")
            text = text[:start] + " " * (stop - start) + text[stop:]
        start, stop = match.span("turn")
        text = text[:start] + " " * (stop - start) + text[stop:]
    for match in _LOCAL_PRONOUN_TURN_PATTERN.finditer(text):
        if _PRONOUN_BODY_TARGET_PATTERN.search(
            text, match.end()
        ) or _ANATOMY_BODY_ORIENTATION_PATTERN.search(text, match.end()):
            continue
        if match.group("part").lower() in {"head", "neck"}:
            continuation = _LOCAL_HEAD_CONTINUATION_PATTERN.match(text, match.end())
            if continuation is not None:
                start, end = continuation.span("turn")
                text = text[:start] + " " * (end - start) + text[end:]
        start, end = match.span("turn")
        text = text[:start] + " " * (end - start) + text[end:]
    for pattern in (*_LOCAL_ANATOMY_TURN_PATTERNS, _LOCAL_ORIENTATION_TURN_PATTERN):
        for match in pattern.finditer(text):
            if _anatomy_turn_shares_body_context(text, match):
                continue
            if pattern is _LOCAL_ORIENTATION_TURN_PATTERN:
                boundary = _ANATOMY_SENTENCE_BOUNDARY.search(text, match.end())
                end = boundary.start() if boundary else len(text)
                if text[match.end() : end].strip() and (
                    _LOCAL_ORIENTATION_END.fullmatch(text, match.end(), end) is None
                ):
                    continue
            start, end = match.span("turn")
            text = text[:start] + " " * (end - start) + text[end:]
    body_context = _LOCAL_TURN_PATTERN.sub(
        lambda match: (
            match.group()
            if _SHARED_BODY_TURN_TARGET_PATTERN.match(text, match.end())
            else " " * len(match.group())
        ),
        text,
    )
    return bool(_BODY_TURN_PATTERN.search(body_context))


def action_prompt_hold_seconds(
    prompt: Mapping[str, str],
    *,
    transient_hold_seconds: float | None = None,
) -> float:
    """Return the minimum hold duration in seconds for a rendered body-action prompt, or 0 for
    reference transitions."""

    performance = str(prompt.get("Performance") or "").strip()
    if not performance or performance.casefold() in {"(none)", "none"}:
        return 0.0
    if _R2V_RECOMPOSE_BOILERPLATE.search(performance):
        return 0.0
    context = "\n".join(
        part for part in (str(prompt.get("Subject") or "").strip(), performance) if part
    )
    if _R2V_WALK_THROUGH_PATTERN.search(context):
        return R2V_WALK_THROUGH_HOLD_SECONDS
    if _R2V_QUEUE_RECOMPOSITION_PATTERN.search(context):
        return R2V_QUEUE_RECOMPOSITION_HOLD_SECONDS
    camera_hold = compiled_shot_hold_seconds(performance)
    if _SCENE_ITEM_PERFORMANCE.search(performance):
        return max(SCENE_ITEM_HOLD_SECONDS, camera_hold)
    if transient_hold_seconds is not None:
        return max(float(transient_hold_seconds), camera_hold)
    if _ROTATION_CONTINUATION_PATTERN.search(context):
        return max(2.5, camera_hold)
    matches = match_builtin_actions(context)
    if not matches:
        return max(_UNMATCHED_ACTION_PROMPT_HOLD_SECONDS, camera_hold)
    matched_hold = max(_ACTION_PROMPT_HOLD_SECONDS[item.id] for item in matches)
    if contains_full_body_rotation(context):
        return max(FULL_BODY_ROTATION_HOLD_SECONDS, matched_hold, camera_hold)
    return max(matched_hold, camera_hold)


__all__ = [
    "BUILTIN_ACTION_CAPABILITIES",
    "FRONT_FACING_RECOVERY_HOLD_SECONDS",
    "FULL_BODY_ROTATION_HOLD_SECONDS",
    "R2V_QUEUE_RECOMPOSITION_HOLD_SECONDS",
    "R2V_WALK_THROUGH_HOLD_SECONDS",
    "BuiltinActionCapability",
    "action_prompt_hold_seconds",
    "builtin_action_ids",
    "contains_body_turn_action",
    "contains_builtin_action",
    "contains_full_body_rotation",
    "contains_turn_action",
    "match_builtin_actions",
]
