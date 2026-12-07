# ruff: noqa: E501
"""Classify free-text motion and camera slot directives (`classify_interface`) and format recognized
operations into shot-size-independent Summary, opening camera, and action sentences with explicit
end states (`interface_pieces`), returning `None` for unrecognized inputs so they pass through
verbatim."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

from ..language import command_text

InterfaceOp = Literal[
    "walk_away",
    "walk_left",
    "walk_right",
    "walk_forward",
    "cam_closer",
    "cam_farther",
    "tilt_down",
    "tilt_up",
    "pan_left",
]
INTERFACE_OPS: tuple[str, ...] = (
    "walk_away",
    "walk_left",
    "walk_right",
    "walk_forward",
    "cam_closer",
    "cam_farther",
    "tilt_down",
    "tilt_up",
    "pan_left",
)

INTERFACE_OP_KEY = "_interface_op"

_LEFT = r"left"
_RIGHT = r"right"

_CAM_TILT_DOWN = re.compile(
    r"tilt\w*\b[^.;]{0,24}\bdown|\bdown(?:ward)?\b[^.;]{0,12}\btilt",
    re.I,
)
_CAM_TILT_UP = re.compile(
    r"tilt\w*\b[^.;]{0,24}\bup(?:ward)?\b|\bup(?:ward)?\b[^.;]{0,12}\btilt",
    re.I,
)
_CAM_CLOSER = re.compile(
    r"\b(?:closer|nearer|zoom(?:s|ed|ing)?[ -]?in)\b|\bpush\w*\b[^.;]{0,24}\bin\b|\bdoll(?:y|ies|ying)\b[^.;]{0,12}\bin\b|\bcamera\b[^.;]{0,40}\b(?:toward|towards)\b[^.;]{0,20}\b(?:avatar|character|subject|her|him)\b",
    re.I,
)
_CAM_FARTHER = re.compile(
    r"\b(?:(?:farther|further)(?!\s+(?:left|right|up|down|along|ahead|forward|into|than|toward))|pull(?:s|ed|ing)?[ -]?back|doll(?:y|ies|ying)[ -]?(?:out|back)|zoom(?:s|ed|ing)?[ -]?out|move(?:s|d)?\s+(?:the\s+)?camera\s+(?:\d+\s*\w+\s+)?away)\b",
    re.I,
)
_CAM_TRUCK = re.compile(
    rf"\bcamera\b[^.;]{{0,30}}\b({_LEFT}|{_RIGHT})\b|\b(?:pan|truck|dolly)\w*\s+(?:the\s+)?(?:camera\s+)?({_LEFT}|{_RIGHT})\b",
    re.I,
)
_CAM_FREE_MOVE = re.compile(
    r"\b(?:pan(?:s|ned|ning)?|orbit\w*|arc(?:s|ed|ing)?|circl\w+|revolv\w+|handheld|hand-held|shak\w+|sway\w*|jitter\w*|wobbl\w*|bob(?:s|bing)?)\b",
    re.I,
)
_CAM_FORWARD = re.compile(r"\bforward\b", re.I)
_CAM_BACKWARD = re.compile(r"\bback(?:ward|wards)?\b|\baway\b", re.I)

_WALK = re.compile(r"\bwalk\w*\b|\bsteps?\b", re.I)

_SIDE = {"left": "left", "right": "right"}


def _side(word: str | None) -> str | None:
    return _SIDE.get((word or "").lower()) or _SIDE.get(word or "")


def classify_interface(motion_text: str, camera_text: str) -> InterfaceOp | None:
    """Classify a paired walking motion and camera-follow request, or return None if either slot is
    missing or describes an untracked action. Camera text determines the viewer-frame screen
    direction."""

    motion = " ".join((motion_text or "").split())
    camera = " ".join((camera_text or "").split())
    if not camera:
        return None
    if _CAM_TILT_DOWN.search(camera):
        return "tilt_down"
    if _CAM_TILT_UP.search(camera):
        return "tilt_up"
    if _CAM_FARTHER.search(camera):
        return "cam_farther"
    if _CAM_CLOSER.search(camera):
        return "cam_closer"
    if _CAM_FREE_MOVE.search(camera) or not _WALK.search(motion):
        return None
    truck = _CAM_TRUCK.search(camera)
    side = _side(next((g for g in (truck.groups() if truck else ()) if g), None))
    if side:
        return "walk_left" if side == "left" else "walk_right"
    if _CAM_FORWARD.search(camera) or _CAM_BACKWARD.search(camera):
        return "walk_forward"
    return None


_FILLER = re.compile(
    r"[\W_]+|\b(?:please|you|your|now|just|then|and)\b", re.I
)


def classify_plan(plan: object) -> InterfaceOp | None:
    """Classify a validated shot plan into a canonical camera or walk operation if the utterance is a
    single plain move without selfie framing or reclined posture, returning `None` otherwise."""

    if getattr(plan, "selfie_view", False) or getattr(plan, "reclined_pose", False):
        return None
    if _FILLER.sub("", getattr(plan, "body_speech", "") or "").strip():
        return None
    camera_motion = getattr(plan, "camera_motion", "none")
    displacement = getattr(plan, "character_displacement", "none")
    moving = displacement in ("left", "right", "toward", "away")
    if moving and getattr(plan, "position_clauses", ()):
        mode = ""
        if camera_motion == "hold":
            mode = "fixed"
        elif (
            camera_motion == "adjust"
            and getattr(plan, "angle", "unchanged") == "higher"
            and getattr(plan, "distance", "unchanged") == "unchanged"
            and getattr(plan, "camera_path", "unchanged") == "unchanged"
            and getattr(plan, "composition", "unchanged") == "unchanged"
            and not getattr(plan, "translation_cm", 0.0)
            and not getattr(plan, "rotation_degrees", 0.0)
            and not getattr(plan, "body_action_clauses", ())
        ):
            mode = "high"
        if displacement == "away":
            clause = " ".join(getattr(plan, "position_clauses", ()))
            if re.search(r"back(?:ward)?s?\b|step\s+back", clause, re.I):
                return None
            mode = mode or "track"
        if mode and not getattr(plan, "character_action_blocked", False):
            own = getattr(plan, "displacement_reference", "screen") == "character"
            if own and displacement in ("left", "right"):
                displacement = "right" if displacement == "left" else "left"
            base = {
                "left": "walk_left",
                "right": "walk_right",
                "toward": "walk_forward",
                "away": "walk_away",
            }[displacement]
            return f"{base}:{mode}" if base != "walk_away" or mode != "track" else "walk_away"  # type: ignore[return-value]
    if camera_motion == "none":
        if (
            getattr(plan, "camera_clauses", ())
            or getattr(plan, "body_action_clauses", ())
            or getattr(plan, "character_action_blocked", False)
            or not getattr(plan, "position_clauses", ())
            or displacement not in ("left", "right", "toward")
        ):
            return None
        if displacement == "toward":
            return "walk_forward"
        if getattr(plan, "displacement_reference", "screen") == "character":
            displacement = "right" if displacement == "left" else "left"
        return "walk_left" if displacement == "left" else "walk_right"
    if camera_motion != "adjust":
        return None
    if (
        not getattr(plan, "camera_clauses", ())
        or getattr(plan, "has_character_track", False)
        or getattr(plan, "camera_path", "unchanged") != "unchanged"
        or getattr(plan, "composition", "unchanged") != "unchanged"
        or getattr(plan, "translation_cm", 0.0)
        or getattr(plan, "rotation_degrees", 0.0)
    ):
        return None
    distance, angle = getattr(plan, "distance", "unchanged"), getattr(plan, "angle", "unchanged")
    if angle == "unchanged":
        if distance in ("closer", "close-up"):
            return "cam_closer"
        if distance in ("wider", "full-body"):
            return "cam_farther"
        return None
    if distance != "unchanged":
        return None
    return {"higher": "tilt_up", "lower": "tilt_down", "left": "pan_left"}.get(angle)


@dataclass(frozen=True)
class InterfacePieces:
    summary: str
    camera: str
    action: str


_PRONOUNS = {
    "she": {"s": "she", "S": "She", "o": "her", "p": "her"},
    "he": {"s": "he", "S": "He", "o": "him", "p": "his"},
    "they": {"s": "they", "S": "They", "o": "them", "p": "their"},
}

GUARD = (
    "<Subject1> stays fully inside the frame and nothing visible at the start is cut by the "
    "left or right edge"
)
_POSITIVE_GUARD = (
    "<Subject1> stays fully inside the frame, and all body regions visible at the start "
    "remain inside the frame"
)
SAME = "in the same framing as at the start"


def _verb_form(P: dict[str, str], singular: str, plural: str) -> str:
    """Return the verb form matching the pronoun set's grammatical number."""

    return plural if P["s"] == "they" else singular


def pronoun_set(pronoun: str) -> dict[str, str]:
    """``pronoun`` is the composer's subject pronoun ("She", "He", anything else)."""
    key = pronoun.strip().lower()
    return _PRONOUNS.get(key, _PRONOUNS["they"])


def _stamp(duration: float, fraction: float) -> str:
    return f"{max(0.1, duration * fraction):.1f}"


def interface_pieces(
    op: str, pronoun: str = "she", duration: float = 5.0, *, positive: bool = False
) -> InterfacePieces | None:
    """The wording for ``op``, or ``None`` when no validated wording exists (sent verbatim)."""

    P = pronoun_set(pronoun)
    guard = _POSITIVE_GUARD if positive else GUARD
    base, _, camera_mode = op.partition(":")
    if camera_mode or base == "walk_away":
        direction = {
            "walk_left": "left",
            "walk_right": "right",
            "walk_forward": "toward",
            "walk_away": "away",
        }.get(base)
        return (
            tracked_move_pieces(direction, camera_mode or "track", P, duration, positive=positive)
            if direction
            else None
        )
    if op in ("walk_left", "walk_right"):
        screen = "left" if op == "walk_left" else "right"
        other = "right" if screen == "left" else "left"
        return InterfacePieces(
            summary=(
                f"In <Scene1>, <Subject1> walks five steps toward the {screen} of the screen while "
                f"the camera tracks alongside, keeping {P['o']} centered."
            ),
            camera=(
                f"the camera trucks {screen} at the same pace as <Subject1>, keeping {P['o']} "
                f"centered {SAME}, with eye level and focal length unchanged"
            ),
            action=(
                f"<Subject1> turns {P['p']} shoulders and gaze toward the {screen} side of the "
                f"screen, then takes five natural steps toward the {screen}, {P['p']} upper body "
                f"upright and arms swinging gently, torso rising and swaying with each step. The "
                f"tracking camera keeps pace so {P['s']} {_verb_form(P, 'holds', 'hold')} the same "
                "position and size in the "
                f"frame while <Scene1> slides continuously toward the {other} behind {P['o']}, new "
                f"background entering from the {screen} edge. {guard}. {P['S']} "
                f"{_verb_form(P, 'slows', 'slow')} to a stop and {_verb_form(P, 'turns', 'turn')} "
                f"back to face the camera. By the end of the segment {P['s']} "
                f"{_verb_form(P, 'is', 'are')} "
                f"centered {SAME}, facing the camera, with a different part of <Scene1> behind "
                f"{P['o']}."
            ),
        )
    if op == "walk_forward":
        return InterfacePieces(
            summary=(
                "In <Scene1>, <Subject1> walks straight toward the camera while the camera backs "
                f"away at the same pace, keeping {P['o']} the same size."
            ),
            camera=(
                "the camera backs away from <Subject1> at an even pace so the shot stays "
                f"{SAME}, with eye level and focal length unchanged"
            ),
            action=(
                "<Subject1> walks straight toward the camera with a natural stride, upright, "
                "looking at the lens, torso rising and swaying with each step. The camera backs "
                f"away at the same pace so {P['s']} {_verb_form(P, 'keeps', 'keep')} the same "
                "position and size in the frame "
                f"while <Scene1> streams backward behind {P['o']}, new background appearing "
                f"around {P['o']}. {guard}. By the end of the segment {P['s']} "
                f"{_verb_form(P, 'is', 'are')} centered "
                f"{SAME}, still facing the camera, with a different part of <Scene1> behind "
                f"{P['o']}."
            ),
        )
    return camera_pieces(op, P, duration, positive=positive)


def camera_pieces(
    op: str, P: dict[str, str], duration: float = 5.0, *, positive: bool = False
) -> InterfacePieces | None:
    """Format camera movements as timed sequences with explicit end states, pairing tilts with head
    pitch and pull-backs with backward steps."""

    still = _stamp(duration, 0.2)
    end = _stamp(duration, 0.8)
    guard = _POSITIVE_GUARD if positive else GUARD
    opening = "the opening image is reproduced exactly, with <Subject1> centered in <Scene1>"
    held = f"From 0.0 to {still} seconds <Subject1> stands still, looking at the camera."
    if op == "cam_closer":
        return InterfacePieces(
            summary=(
                f"In <Scene1>, the camera glides in toward <Subject1> until {P['p']} face and "
                "shoulders fill much more of the frame."
            ),
            camera=f"{opening}, and over the segment the camera glides straight in toward {P['o']} "
            "along its optical axis",
            action=(
                f"{held} From {still} to {end} seconds the camera moves steadily closer with a "
                f"smooth dolly-in, so {P['p']} face and shoulders grow larger in the frame and "
                f"<Scene1> behind {P['o']} magnifies, its outer edges leaving the frame. "
                f"<Subject1>'s face stays fully inside the frame. By {end} seconds the shot is a "
                f"tight close-up: {P['p']} face fills about half of the frame height, {P['p']} "
                f"chin sits near the bottom third of the frame and {P['p']} shoulders reach both "
                f"side edges, clearly much closer than the first image; {P['s']} "
                f"{_verb_form(P, 'is', 'are')} centered, "
                "looking at the camera, and "
                + (
                    f"{_verb_form(P, 'maintains', 'maintain')} the starting position."
                    if positive
                    else f"{_verb_form(P, 'has', 'have')} not moved."
                )
            ),
        )
    if op == "cam_farther":
        return InterfacePieces(
            summary=(
                f"In <Scene1>, the camera pulls back from <Subject1> as {P['s']} "
                f"{_verb_form(P, 'steps', 'step')} back, until {P['s']} "
                f"{_verb_form(P, 'stands', 'stand')} smaller in a wider shot."
            ),
            camera=f"{opening}, and over the segment the camera glides straight back away from "
            f"{P['o']} along its optical axis",
            action=(
                f"{held} From {still} to {end} seconds the camera moves steadily back while "
                f"{P['s']} {_verb_form(P, 'takes', 'take')} three small steps backward away from it, "
                f"still facing the lens, "
                f"so {P['s']} {_verb_form(P, 'becomes', 'become')} smaller in the frame and more of "
                f"<Scene1> appears around "
                f"{P['o']}. {guard}. By {end} seconds the shot is a wide shot: {P['s']} "
                f"{_verb_form(P, 'fills', 'fill')} only about a third of the frame height, with much "
                f"more of <Scene1> around {P['o']}; {P['s']} {_verb_form(P, 'is', 'are')} centered, "
                "looking at the camera."
            ),
        )
    if op in ("tilt_down", "tilt_up"):
        down = op == "tilt_down"
        word = "downward" if down else "upward"
        verb = "lowers" if down else "raises"
        return InterfacePieces(
            summary=(
                f"In <Scene1>, the camera tilts {word} and <Subject1> {verb} {P['p']} head and "
                "gaze with it."
            ),
            camera=f"{opening}, and over the segment the camera tilts {word} on a fixed position",
            action=(
                f"{held} From {still} to {end} seconds the camera tilts steadily {word} and "
                f"{P['s']} {_verb_form(P, verb, verb[:-1])} {P['p']} head and gaze with it, "
                f"{P['p']} chin "
                f"{'dropping' if down else 'lifting'} and {P['p']} eyes following the tilt, "
                f"{P['p']} body unchanged. {guard}. By {end} seconds the frame has settled "
                f"{word} from the start, {P['p']} head is {'bowed' if down else 'tilted back'} "
                f"and {P['s']} {_verb_form(P, 'is', 'are')} centered horizontally."
            ),
        )
    if op == "pan_left":
        return InterfacePieces(
            summary=(
                "In <Scene1>, the camera pans steadily to the left while <Subject1> stays in "
                "place and drifts toward the right side of the frame."
            ),
            camera=f"{opening}, and over the segment the camera pans steadily to the left on a "
            "fixed position",
            action=(
                f"{held} From {still} to {end} seconds the camera pans steadily to the left on a "
                f"fixed position, so <Scene1> slides to the right across the frame and "
                f"{P['s']} {_verb_form(P, 'drifts', 'drift')} toward the right side of it, staying "
                f"fully inside the frame. By "
                f"{end} seconds the camera has settled facing further left than it started and "
                f"{P['s']} {_verb_form(P, 'stands', 'stand')} near the right third of the frame."
            ),
        )
    return None


_SPLIT_CLAUSES = re.compile(r"[,;]+|\s+(?:and|then|while|with)\s+", re.I)
_OWN_SIDE = re.compile(r"her own|his own|your own|your", re.I)
_MOVE_LEFT = re.compile(
    r"\bwalk(?:s)?\s+(?:to\s+(?:the\s+)?)?left\b",
    re.I,
)  # noqa: E501
_MOVE_RIGHT = re.compile(
    r"\bwalk(?:s)?\s+(?:to\s+(?:the\s+)?)?right\b",
    re.I,
)  # noqa: E501
_MOVE_TOWARD = re.compile(
    r"walk(?:s)?\s+(?:toward|towards|to)\s+(?:me|the camera)|come\s+(?:here|closer)",
    re.I,
)
_MOVE_AWAY = re.compile(
    r"walk(?:s)?\s+away|go\s+away", re.I
)
_STEP_BACK = re.compile(r"back(?:ward)?s?\b|step\s+back", re.I)
_STEP_COUNT = re.compile(r"a\s+few\s+steps|\d+\s+steps?", re.I)
_CAM_HIGH = re.compile(
    r"high[- ]angle|from\s+(?:above|overhead)|overhead",
    re.I,
)  # noqa: E501
_CAM_HOLD = re.compile(
    r"\b(?:keep|hold)\s+the\s+camera\s+(?:still|fixed|steady)\b|camera\s+(?:stays|remains)\s+(?:still|fixed)",
    re.I,
)
_CAM_FOLLOW = re.compile(r"follow(?:s|ing)?", re.I)
_POLITE = re.compile(r"^(?:please|can you|could you)+", re.I)


def classify_spoken_move(text: object) -> InterfaceOp | None:
    """Classify a spoken utterance containing a single directional move and optional step count or
    camera request, returning None if extra actions, destinations, measured distances, or backward
    lens-facing steps are present."""

    raw = " ".join(command_text(text).split())
    if not raw or len(raw) > 60:
        return None
    clauses = [c.strip() for c in _SPLIT_CLAUSES.split(raw) if c and c.strip()]
    move_clause = None
    camera_clauses: list[str] = []
    for clause in clauses:
        if (
            _CAM_HIGH.search(clause)
            or _CAM_HOLD.search(clause)
            or (_CAM_FOLLOW.search(clause) and not re.search(r"walk", clause, re.I))
        ):
            camera_clauses.append(clause)
            continue
        if move_clause is not None:
            return None
        move_clause = clause
    if move_clause is None or _STEP_BACK.search(move_clause):
        return None
    leftover = _STEP_COUNT.sub("", _POLITE.sub("", move_clause))
    direction = None
    for name, pattern in (
        ("left", _MOVE_LEFT),
        ("right", _MOVE_RIGHT),
        ("toward", _MOVE_TOWARD),
        ("away", _MOVE_AWAY),
    ):
        match = pattern.search(move_clause)
        if match:
            if direction is not None:
                return None
            direction = name
            leftover = leftover.replace(match.group(0), "")
    if direction is None:
        return None
    if re.search(r"[0-9]+\s*(?:m\b|cm|km|seconds?|s\b)", move_clause, re.I):
        return None
    if len(re.sub(r"\s+", "", leftover)) > 3:
        return None
    if direction in ("left", "right") and _OWN_SIDE.search(move_clause):
        direction = (
            "right" if direction == "left" else "left"
        )
    camera_text = " ".join(camera_clauses)
    if _CAM_HIGH.search(camera_text) and _CAM_HOLD.search(camera_text):
        return None
    mode = (
        "high"
        if _CAM_HIGH.search(camera_text)
        else "fixed"
        if _CAM_HOLD.search(camera_text)
        else ""
    )
    if camera_clauses and not mode and not _CAM_FOLLOW.search(camera_text):
        return None
    base = {
        "left": "walk_left",
        "right": "walk_right",
        "toward": "walk_forward",
        "away": "walk_away",
    }[direction]
    if not mode:
        return base  # type: ignore[return-value]
    return f"{base}:{mode}"  # type: ignore[return-value]


MOVE_DIRECTIONS = ("left", "right", "toward", "away")
CAMERA_MODES = ("track", "fixed", "high")


def _opposite(side: str) -> str:
    return "right" if side == "left" else "left"


def tracked_move_pieces(
    direction: str,
    camera: str,
    P: dict[str, str],
    duration: float = 5.0,
    *,
    positive: bool = False,
) -> InterfacePieces | None:
    """Summary, opening-camera sentence and action paragraph for one move, or ``None``."""

    if direction not in MOVE_DIRECTIONS or camera not in CAMERA_MODES:
        return None
    guard = _POSITIVE_GUARD if positive else GUARD
    settle = _stamp(duration, 0.8)
    s, o, p = P["s"], P["o"], P["p"]
    lens = "looking toward the lens"
    sidewise = direction in ("left", "right")
    side = direction if sidewise else ""
    other = _opposite(side) if sidewise else ""

    if sidewise:
        prepare = (
            f"<Subject1> turns {p} shoulders and hips toward the {side} side of the screen, leans "
            f"slightly forward along the path and shifts {p} weight onto the supporting leg, then "
            f"the leading foot takes the first step. {s.capitalize()} "
            f"{_verb_form(P, 'takes', 'take')} five alternating steps "
            f"along one path, {p} weight passing from leg to leg and {p} arms swinging gently"
        )
        arrive = (
            f"On the fifth step {s} {_verb_form(P, 'shortens', 'shorten')} {p} stride and "
            f"{_verb_form(P, 'plants', 'plant')} {p} weight. By {settle} "
            f"seconds {s} {_verb_form(P, 'stands', 'stand')} still near the {side} side of the frame, "
            f"{lens}"
        )
    elif direction == "toward":
        prepare = (
            f"<Subject1> leans slightly forward, shifts {p} weight onto the supporting leg and "
            f"walks straight toward the camera, the leading foot taking the first step, in five "
            f"alternating steps with {p} arms swinging gently, {lens}"
        )
        arrive = (
            f"On the fifth step {s} {_verb_form(P, 'shortens', 'shorten')} {p} stride and "
            f"{_verb_form(P, 'plants', 'plant')} {p} weight. By {settle} "
            f"seconds {s} {_verb_form(P, 'stands', 'stand')} still much closer to the camera, {lens}"
        )
    else:
        prepare = (
            f"<Subject1> turns {p} shoulders and hips away from the camera, leans slightly forward "
            f"and shifts {p} weight onto the supporting leg, then the leading foot takes the "
            f"first step away from the lens. {s.capitalize()} "
            f"{_verb_form(P, 'takes', 'take')} five alternating steps along "
            f"one path, {p} back to the camera and {p} arms swinging gently"
        )
        arrive = (
            f"On the fifth step {s} {_verb_form(P, 'shortens', 'shorten')} {p} stride and "
            f"{_verb_form(P, 'plants', 'plant')} {p} weight. By {settle} "
            f"seconds {s} {_verb_form(P, 'stands', 'stand')} still farther from the camera and "
            f"{_verb_form(P, 'turns', 'turn')} {p} head back toward the lens"
        )

    if camera == "track":
        if sidewise:
            cam = (
                f"From the first lateral shift of {p} torso, the camera trucks screen-{side} "
                f"beside "
                f"{o} at matching speed, keeping the opening lens and viewing height. A nearby "
                f"fixed part of <Scene1> is already sliding screen-{other} behind {o} on the first "
                f"step; each following step brings more of the same setting in from the {side} "
                f"edge while the earlier view leaves through the {other} edge. The camera eases "
                f"to rest beside {o} as {s} {_verb_form(P, 'stops', 'stop')}"
            )
            opening = f"the camera trucks {side} beside <Subject1>, travelling with {o}"
            summary = (
                f"In <Scene1>, <Subject1> takes five steps toward the {side} of the screen while "
                f"the camera trucks {side} beside {o}; with each step more of <Scene1> comes into "
                f"view at the {side} edge."
            )
        elif direction == "toward":
            cam = (
                f"From the first step, the camera backs away from {o} along its viewing axis at "
                f"matching speed, keeping the opening lens and viewing height. A nearby fixed "
                f"part of <Scene1> streams backward past the edges of the frame behind {o}, and "
                "more of the same setting appears around the frame as the shot recedes. The "
                f"camera eases to rest as {s} {_verb_form(P, 'stops', 'stop')}"
            )
            opening = (
                "the camera backs away from <Subject1> at the pace "
                f"{s} {_verb_form(P, 'walks', 'walk')}"
            )
            summary = (
                "In <Scene1>, <Subject1> walks straight toward the camera while the camera backs "
                f"away at the same pace, and the scenery streams backward behind {o}."
            )
        else:
            cam = (
                f"From the first step, the camera follows behind {o} along the same path at "
                "matching speed, keeping the opening lens and viewing height. A nearby fixed part "
                f"of <Scene1> grows toward the camera and slides past the edges of the frame, and "
                f"the place ahead of {o} comes steadily into view. The camera eases to rest "
                f"behind {o} as {s} {_verb_form(P, 'stops', 'stop')}"
            )
            opening = (
                "the camera follows behind <Subject1> at the pace "
                f"{s} {_verb_form(P, 'walks', 'walk')}"
            )
            summary = (
                "In <Scene1>, <Subject1> walks away from the camera while the camera follows "
                "behind at the same pace, and more of the place ahead comes into view."
            )
    elif camera == "fixed":
        if sidewise:
            cam = (
                f"The camera stays on its fixed position with the opening lens and viewing "
                f"height, so {s} {_verb_form(P, 'crosses', 'cross')} the frame toward the {side} edge "
                f"while <Scene1> stays "
                "where it is"
            )
            summary = (
                f"In <Scene1>, <Subject1> takes five steps toward the {side} of the screen while "
                "the camera stays on its fixed position."
            )
        elif direction == "toward":
            cam = (
                "The camera stays on its fixed position with the opening lens and viewing height, "
                f"so {s} {_verb_form(P, 'grows', 'grow')} larger in the frame as {s} "
                f"{_verb_form(P, 'approaches', 'approach')} while <Scene1> stays where "
                "it is"
            )
            summary = (
                "In <Scene1>, <Subject1> walks straight toward the fixed camera and grows larger "
                "in the frame."
            )
        else:
            cam = (
                "The camera stays on its fixed position with the opening lens and viewing height, "
                f"so {s} {_verb_form(P, 'grows', 'grow')} smaller in the frame as {s} "
                f"{_verb_form(P, 'walks', 'walk')} away while <Scene1> stays where "
                "it is"
            )
            summary = (
                "In <Scene1>, <Subject1> walks away from the fixed camera and grows smaller in "
                "the frame."
            )
        opening = "the camera stays on a fixed position"
    else:
        if sidewise:
            cam = (
                f"The camera rises to a high vantage above {o}, looks down at {o} at a steep "
                f"downward angle, and from the first lateral shift of {p} torso trucks "
                f"screen-{side} above and beside {o} at matching speed. The ground and the "
                f"nearby fixed parts of <Scene1> slide screen-{other} beneath {o}, and more of "
                f"the same setting enters from the {side} edge with each step. {s.capitalize()} "
                f"{_verb_form(P, 'tilts', 'tilt')} {p} head up to keep looking at the lens. The "
                "camera eases to rest above "
                f"{o} as {s} {_verb_form(P, 'stops', 'stop')}"
            )
            direction_words = f"toward the {side} of the screen"
        elif direction == "toward":
            cam = (
                f"The camera rises to a high vantage above {o}, looks down at {o} at a steep "
                f"downward angle, and from the first step backs away along the path at matching "
                f"speed. The ground and the nearby fixed parts of <Scene1> stream backward "
                f"beneath {o}. {s.capitalize()} {_verb_form(P, 'tilts', 'tilt')} {p} head up to keep "
                "looking at the lens. "
                f"The camera eases to rest as {s} {_verb_form(P, 'stops', 'stop')}"
            )
            direction_words = "toward the camera"
        else:
            cam = (
                f"The camera rises to a high vantage above {o}, looks down at {o} at a steep "
                f"downward angle, and from the first step follows behind {o} along the same path "
                f"at matching speed. The ground and the nearby fixed parts of <Scene1> slide "
                f"toward the camera beneath {o}, and the place ahead comes into view. The camera "
                f"eases to rest as {s} {_verb_form(P, 'stops', 'stop')}"
            )
            direction_words = "away from the camera"
        opening = "the camera looks down on <Subject1> from a high vantage"
        summary = (
            f"In <Scene1>, <Subject1> walks {direction_words} while the camera follows from a "
            f"high vantage looking down on {o}."
        )

    if camera != "fixed":
        cam += (
            ". Anything newly visible is an inanimate part of the same place, such as a structure, "
            "piece of furniture, plant, light or set piece, and no other person enters the frame"
        )
    hold = (
        f"From {settle} seconds to the end {s} {_verb_form(P, 'holds', 'hold')} the reached pose "
        "and the camera holds the "
        "reached view, with the newly reached part of <Scene1> steady around "
        f"{o}."
    )
    action = f"{prepare}. {cam}. {arrive}. {guard}. {hold}"
    return InterfacePieces(
        summary=summary,
        camera=opening,
        action=action,
    )


__all__ = [
    "GUARD",
    "INTERFACE_OPS",
    "INTERFACE_OP_KEY",
    "InterfaceOp",
    "InterfacePieces",
    "classify_interface",
    "classify_plan",
    "classify_spoken_move",
    "interface_pieces",
    "pronoun_set",
]
