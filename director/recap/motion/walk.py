# ruff: noqa: E501
"""Recognize complete, simple spoken walk or stop commands while leaving questions, quotations,
negations, compound actions, anatomical sides, and fixed-camera requests to the general planner."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass

from .motion_plan import MotionPlan
from ..language import command_text

DEFAULT_WALK_SECONDS = 8.0
_MIN_WALK_SECONDS = 3.0
_MAX_WALK_SECONDS = 60.0

_EN_DIR = (
    r"(?:to the\s+)?(?:(?P<dir>forward|forwards|back|backward|backwards|left|right)"
    r"|(?:screen[ -])(?P<dir2>left|right))"
)
_EN = re.compile(
    r"(?:please\s+)?(?:(?P<endless>keep|continue)\s+walking|walk)(?:\s+(?:a few|a couple of|\d+|one|two|three|four|five)\s+steps?)?(?:\s+"
    + _EN_DIR
    + r")?"
    r"(?:\s*(?:,|and)?\s*(?:then\s+)?stop)?(?:\s+for\s+a\s+while)?",
    re.I,
)
_EN_STOP = re.compile(r"(?:please\s+)?(?:stop(?:\s+walking)?|stand still|hold still)", re.I)
_FEW_STEPS = re.compile(r"\b(?:one|1)\s+steps?\b|\ba step\b", re.I)
_ASKING = re.compile(r"[?]|\b(?:why|how|what|who)\b", re.I)
_NEGATED = re.compile(r"don't walk|do not walk|stop walking", re.I)


@dataclass(frozen=True)
class WalkIntent:
    direction: str = ""
    stop: bool = False
    endless: bool = False
    seconds: float = DEFAULT_WALK_SECONDS
    stages: tuple[str, ...] = ()

    def marker(self) -> str:
        return json.dumps(
            {
                "direction": self.direction,
                "stop": self.stop,
                "endless": self.endless,
                "seconds": self.seconds,
                "stages": list(self.stages),
            },
            ensure_ascii=False,
        )

    @classmethod
    def from_marker(cls, value: object) -> WalkIntent | None:
        try:
            data = json.loads(str(value or ""))
            return cls(
                direction=str(data.get("direction") or ""),
                stop=bool(data.get("stop")),
                endless=bool(data.get("endless")),
                seconds=float(data.get("seconds") or DEFAULT_WALK_SECONDS),
                stages=tuple(str(x) for x in (data.get("stages") or ()) if str(x).strip()),
            )
        except (ValueError, TypeError, AttributeError):
            return None


def _clean(text: str) -> str:
    return str(text or "").strip().rstrip(".!~ ").strip()


def classify_walk_request(text: str) -> WalkIntent | None:
    """The walk the whole utterance asks for, or ``None``."""

    from .action_plan import extract_hold_seconds

    command = _clean(command_text(text))
    if not command or len(command) > 40:
        return None
    if _ASKING.search(command) is not None:
        return None
    if _FEW_STEPS.search(command):
        return None
    seconds = extract_hold_seconds(command)
    bare = re.sub(r",?(?:for\s+)?\s*[0-9]+\s*(?:s\b|seconds?)", "", command, flags=re.I)
    bare = _clean(bare)
    walk_seconds = (
        min(_MAX_WALK_SECONDS, max(_MIN_WALK_SECONDS, seconds))
        if seconds
        else DEFAULT_WALK_SECONDS
    )
    if _EN_STOP.fullmatch(bare):
        return WalkIntent(stop=True)
    if _NEGATED.search(bare):
        return None
    match = _EN.fullmatch(bare)
    if match and (match["dir"] or match["dir2"] or match["endless"]):
        word = (match["dir"] or match["dir2"] or "forward").lower()
        direction = {
            "forward": "forward",
            "forwards": "forward",
            "back": "back",
            "backward": "back",
            "backwards": "back",
        }.get(word, word)
        return WalkIntent(direction=direction, endless=bool(match["endless"]), seconds=walk_seconds)
    return None


# Simple lateral-walk recognition and its deterministic tracking-shot plan.
HOLD_SECONDS = 2.0
STEP_COUNT = 5

_EN_STEPS = r"(?:a few|a couple of|one|two|three|four|five|six|seven|eight|nine|ten|\d+)\s+(?:steps?|strides?)"
_EN_DIRECTION = (
    r"(?:(?:to|towards?)\s+(?:the\s+)?)?(?:screen[ -])?(?P<direction>left|right)"
    r"(?:\s+(?:of\s+the\s+(?:screen|frame)|in\s+the\s+frame))?"
)
_EN_WALKS = (
    re.compile(
        r"(?:please\s+)?(?:walk(?:\s+"
        + _EN_STEPS
        + r")?|take\s+"
        + _EN_STEPS
        + r")\s+"
        + _EN_DIRECTION,
        re.I,
    ),
    re.compile(r"(?:please\s+)?walk\s+" + _EN_DIRECTION + r"\s+(?:for\s+)?" + _EN_STEPS, re.I),
)
_TRACK_MODIFIER = re.compile(
    r"(?:(?:with|as|while) (?:the )?camera (?:tracking|tracks|follows|following)(?: (?:alongside|the subject|at the same speed))?)",
    re.I,
)


def resolve_walk_direction(command: str) -> str | None:
    """``"left"`` / ``"right"`` (screen side) for one complete simple lateral walk, else ``None``."""

    text = command_text(command).strip().rstrip(".!").strip()
    if _FEW_STEPS.search(text):
        return None
    clauses = [
        part.strip()
        for part in re.split(r"[,;]|\s+(?=(?:with|as|while) (?:the )?camera\b)", text, flags=re.I)
        if part.strip()
    ]
    movement = [part for part in clauses if not _TRACK_MODIFIER.fullmatch(part)]
    if len(movement) != 1:
        return None
    for pattern in _EN_WALKS:
        match = pattern.fullmatch(movement[0])
        if match:
            return match["direction"].lower()
    return None


def tracking_walk_plan(
    command: str, *, walk_seconds: float | None = None, steps: int = STEP_COUNT
) -> MotionPlan | None:
    """The deterministic plan for a simple lateral walk, or ``None`` when the command is not one."""

    side = resolve_walk_direction(command)
    if side is None:
        return None
    back = "right" if side == "left" else "left"
    motion = float(walk_seconds) if walk_seconds else DEFAULT_WALK_SECONDS
    camera = (
        f"From the first lateral shift of <Subject1>'s torso, the camera travels screen-{side} beside "
        f"<Subject1> at matching speed. A nearby stationary part of <Scene1> is already moving "
        f"screen-{back} behind <Subject1> on the first step. The camera slows with the last step and "
        f"comes to rest alongside <Subject1>. The first step reveals a little of the same setting that "
        f"was just beyond the {side} edge. Each following step reveals more from that edge. The newly "
        f"visible scenery moves steadily screen-{back} behind <Subject1> as the earlier view leaves "
        f"through the {back} edge. When the last step settles, the camera stops with <Subject1> and the "
        "newly revealed area stays in view."
    )
    count = {3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight"}.get(steps, "five")
    subject = (
        f"<Subject1> turns the shoulders and hips toward screen-{side}, leans slightly forward and "
        f"transfers weight before the leading foot takes the first step, then takes {count} successive "
        "alternating steps along one path, with natural arm motion and the rhythm of the head and "
        "shoulders. On the last weight transfer <Subject1> shortens the stride, plants their weight and "
        "looks back toward the lens."
    )
    return MotionPlan(
        summary=(
            f"In <Scene1>, <Subject1> walks {count} steps screen-{side} while the camera tracks alongside. "
            f"With each step, more of <Scene1> gradually comes into view at the {side} edge."
        ),
        camera=camera,
        subject=subject,
        scene=(
            f"One stationary inanimate fixture of <Scene1>, such as a structure, piece of furniture, "
            f"plant, light or set piece, that was outside the opening view "
            f"enters from the screen-{side} edge: its nearest part appears on the first step, more of "
            f"that same fixture comes into view with each following step, and it stays in the reached "
            f"view when the camera stops. Earlier scenery leaves through the screen-{back} edge. "
            "No other person enters the frame."
        ),
        terminal_pose=(
            "<Subject1> stands facing the camera at the reached spot, with the newly reached part "
            "of <Scene1> and the fixture that entered from the leading edge steady behind"
        ),
        motion_seconds=motion,
        duration=motion + HOLD_SECONDS,
        after_camera=(
            "Locked-off shot at the viewpoint reached by the walk, at the same eye-level framing "
            "and shot size, with the fixture that entered from the leading edge still in view, "
            "static with no cuts."
        ),
    )


__all__ = [
    "DEFAULT_WALK_SECONDS",
    "HOLD_SECONDS",
    "STEP_COUNT",
    "WalkIntent",
    "classify_walk_request",
    "resolve_walk_direction",
    "tracking_walk_plan",
]
