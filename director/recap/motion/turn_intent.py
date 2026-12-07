"""Turn-intent classification separating long-horizon tasks and bounded eight-second scene walks from
immediate downstream actions via deterministic rules (`resolve_turn`) or model fallback
(`resolve_turn_model`)."""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout
from dataclasses import dataclass

from ..language import command_text
from .camera import resolve_camera_intent
from .interface_motion import classify_spoken_move
from .motion_plan import is_camera_command
from .walk import classify_walk_request

INSTANT = "instant"
WEAR = "wear"
POSE = "pose"
CAMERA_MOVE = "camera_move"
SPEECH = "speech"

_LABELS = {
    INSTANT: "instant gesture",
    WEAR: "wear or remove an accessory",
    POSE: "posture change",
    CAMERA_MOVE: "camera or position move",
    SPEECH: "speech",
}

_SPLIT = re.compile(r"\s*(?:and then|\bthen\b)\s*", re.I)
# The same boundaries ``command_text`` splits a Chinese utterance on.
_CLAUSE_SPLIT = re.compile(r"\s*(?:[，,。.；;！!？?、]|然后|之后|接着|随后|接下来)\s*")
_WEAR_ITEM = (
    r"(?:glasses|sunglasses|mask|hat|cap|watch|necklace|earring|gloves|ring|shoes|"
    r"coat|jacket|shirt|dress|clothes|scarf|apron)"
)
_WEAR = re.compile(
    rf"\b(?:put on|take off|remove)\b.{{0,32}}{_WEAR_ITEM}",
    re.I,
)
_POSE = re.compile(
    r"\b(?:sit down|stand up|lie down|kneel(?:\s+down)?|squat)\b",
    re.I,
)
# The router contract counts head and body turns as instant actions.
_INSTANT = re.compile(
    r"\b(?:wave|nod|clap|bow|jump|shake\s+(?:your|her|his|their|the)\s+head|spin(?:\s+around)?|"
    r"turn\s+(?:around|left|right|back|(?:your|her|his|their|the)\s+(?:head|body)))\b",
    re.I,
)


def _join_in_order(texts: list[str]) -> str:
    """Join ordered step texts with a sequential connector in the user's language."""

    return " then ".join(texts)


@dataclass(frozen=True)
class TurnTask:
    kind: str
    text: str
    hold_seconds: float | None = None
    # The part of the user's own utterance this task renders, kept for name binding only.
    original: str = ""

    @property
    def label(self) -> str:
        return _LABELS.get(self.kind, self.kind)


@dataclass(frozen=True)
class TurnRoute:
    """The tasks a turn already belongs to, split in execution order."""

    tasks: tuple[TurnTask, ...]
    permitted_text: str
    source: str = "rules"
    # The user's own words when the task texts are their rendered control commands.
    original_text: str = ""

    @property
    def action_tasks(self) -> tuple[TurnTask, ...]:
        return tuple(task for task in self.tasks if task.kind != SPEECH)

    @property
    def camera_text(self) -> str | None:
        for task in self.tasks:
            if task.kind == CAMERA_MOVE:
                return task.text
        return None

    def as_dict(self) -> dict[str, object]:
        return {
            "tasks": [
                {"kind": task.kind, "label": task.label, "text": task.text} for task in self.tasks
            ],
            "permitted_text": self.permitted_text,
            "camera_text": self.camera_text,
            "source": self.source,
            **({"original_text": self.original_text} if self.original_text else {}),
        }


def _camera(clause: str) -> bool:
    return bool(
        is_camera_command(clause)
        or resolve_camera_intent(clause) is not None
        or classify_walk_request(clause) is not None
        or classify_spoken_move(clause) is not None
    )


def _kind(clause: str) -> str:
    if _camera(clause):
        return CAMERA_MOVE
    if _WEAR.search(clause):
        return WEAR
    if _POSE.search(clause):
        return POSE
    if _INSTANT.search(clause):
        return INSTANT
    return SPEECH


def _rendered(text: str) -> list[str]:
    return [part.strip() for part in _SPLIT.split(command_text(text)) if part.strip()]


def _piece_sources(piece: str) -> list[str]:
    """The user's words for each command one clause piece renders."""

    rendered = _rendered(piece)
    if len(rendered) == 1:
        return [piece]
    # 先A再B renders two commands; keep each half bound to its own step.
    for index, char in enumerate(piece):
        if char != "再" or index == 0 or index == len(piece) - 1:
            continue
        left, right = piece[:index].strip(), piece[index + 1 :].strip()
        if _rendered(left) + _rendered(right) == rendered:
            return [left, right]
    return [""] * len(rendered)


def _step_originals(original: str, clauses: list[str]) -> list[str]:
    """Map each rendered clause back to the user's words when the boundaries line up."""

    pieces = [part.strip(" ，,。.；;！!？?、\t") for part in _CLAUSE_SPLIT.split(original)]
    sources: list[str] = []
    for piece in pieces:
        if piece:
            sources.extend(_piece_sources(piece))
    if len(sources) != len(clauses):
        return [""] * len(clauses)
    return [
        source if source and command_text(source) == clause else ""
        for source, clause in zip(sources, clauses)
    ]


def resolve_turn(text: str) -> TurnRoute:
    """Split one utterance into ordered tasks with the local rules."""

    raw = " ".join(str(text or "").split()).strip()
    if not raw:
        return TurnRoute(tasks=(), permitted_text="")
    control = command_text(raw)
    original = raw if control != raw else ""
    if classify_walk_request(control) is not None:
        return TurnRoute((TurnTask(CAMERA_MOVE, control),), control, original_text=original)
    clauses = [part.strip() for part in _SPLIT.split(control) if part and part.strip()] or [control]
    if original:
        # A Chinese sequence separator (，然后) leaves its comma on the step text.
        clauses = [clause.strip(" \t,;，；") for clause in clauses]
        clauses = [clause for clause in clauses if clause] or [control]
    sources = _step_originals(raw, clauses) if original else [""] * len(clauses)
    tasks = [
        TurnTask(_kind(clause), clause, original=source)
        for clause, source in zip(clauses, sources)
    ]
    permitted = _join_in_order([task.text for task in tasks]) or control
    return TurnRoute(tuple(tasks), permitted, original_text=original)


_ROUTER = ThreadPoolExecutor(max_workers=4)
_ROUTER_PROMPT = """You are the pre-router for a user turn. Plan ordered tasks for downstream execution.

Order `tasks` sequentially, one action per step. `kind` must be one of:
- camera_move: walking, stopping, camera pan/tilt/zoom/dolly, or position change. A walk and its stop are a single `camera_move`—do not split them (e.g., "walk right and stop" is one `camera_move` using the full clause as `text`).
- wear: putting on or taking off accessories, or putting clothes on.
- pose: sitting down, standing up, lying down, kneeling, or squatting.
- instant: waving, nodding, clapping, bowing, turning the head or body, and other single-shot body actions.
- speech: speaking, asking questions, or chitchat with no physical action to execute.

Multi-step splitting: split multiple actions joined by sequential connectors ("then", "after that", "next", "finally") in order. Keep simultaneous actions ("while...", "at the same time") in the same step. Extract `text` verbatim in the user's original language without translating or expanding. Set `hold_seconds` (seconds) only when the user explicitly states a duration; otherwise null. Maximum 5 steps.

Output JSON only:
{"tasks":[{"kind":"instant","text":"...","hold_seconds":null}]}"""


def _hold(value: object) -> float | None:
    if value in (None, "", "null"):
        return None
    try:
        hold = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    if not 0 < hold <= 120:
        return None
    return hold


def _parse_router(content: str, original: str = "") -> TurnRoute | None:
    text = str(content or "").strip()
    text = re.sub(r"^```(?:json)?|```$", "", text, flags=re.MULTILINE).strip()
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        data = json.loads(text[start : end + 1])
    except ValueError:
        return None
    if not isinstance(data, dict):
        return None
    raw_tasks = data.get("tasks") or []
    if not isinstance(raw_tasks, list):
        return None
    tasks: list[TurnTask] = []
    renamed = False
    for item in raw_tasks[:5]:
        if isinstance(item, str):
            item = {"text": item, "kind": SPEECH}
        if not isinstance(item, dict):
            return None
        verbatim = str(item.get("text") or "").strip()
        if not verbatim:
            continue
        # The router keeps each step in the user's words; control reads the rendered command.
        body = command_text(verbatim)
        renamed = renamed or body != verbatim
        kind = str(item.get("kind") or SPEECH).strip()
        if kind not in _LABELS:
            kind = SPEECH
        source = verbatim if body != verbatim else ""
        tasks.append(TurnTask(kind, body, _hold(item.get("hold_seconds")), source))
    if not tasks:
        return None
    permitted = _join_in_order([task.text for task in tasks])
    return TurnRoute(tuple(tasks), permitted, "model", original if renamed else "")


def resolve_turn_model(
    text: str,
    chat_client: Callable[..., tuple[str, dict, str | None]],
    *,
    timeout_seconds: float = 6.0,
) -> TurnRoute:
    """One chat-model call. An unreadable or timed-out reply uses the rules."""

    raw = " ".join(str(text or "").split()).strip()
    if not raw:
        return TurnRoute(tasks=(), permitted_text="")
    messages = [
        {"role": "system", "content": _ROUTER_PROMPT},
        {"role": "user", "content": raw},
    ]

    def call() -> str:
        content, _usage, _request_id = chat_client(messages, max_tokens=500)
        return content

    try:
        content = _ROUTER.submit(call).result(timeout=timeout_seconds)
    except (FutureTimeout, Exception):  # noqa: BLE001
        content = ""
    parsed = _parse_router(content, raw)
    if parsed is not None:
        return parsed
    rules = resolve_turn(raw)
    return TurnRoute(rules.tasks, rules.permitted_text, "rules-fallback", rules.original_text)
