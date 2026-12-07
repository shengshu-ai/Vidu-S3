# ruff: noqa: E501
"""Split compound spoken requests into ordered action steps via deterministic regex (`split_regex`) or
a gated LLM call (`split_llm`), leaving single or parallel actions, questions, chat turns, and
cancellations unsplit."""

from __future__ import annotations

import json
import re
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout
from dataclasses import dataclass

from ..language import command_text

ACTION_STEPS_KEY = "_action_steps"
ACTION_HOLD_KEY = "_hold_seconds"
MAX_STEPS = 5
MAX_HOLD_SECONDS = 60.0

_EXECUTOR = ThreadPoolExecutor(max_workers=4, thread_name_prefix="action-plan")


@dataclass(frozen=True)
class ActionStep:
    text: str
    hold_seconds: float | None = None
    # The user's own words this step renders, kept for reference-name binding only.
    original: str = ""


@dataclass(frozen=True)
class ActionPlan:
    steps: tuple[ActionStep, ...]
    source: str
    elapsed_seconds: float = 0.0
    status: str = "completed"

    @property
    def split(self) -> bool:
        return len(self.steps) > 1


_GATE = re.compile(
    r"[0-9]+\s*(?:[sS](?![A-Za-z]))|\bthen\b|\bafter that\b|\bfinally\b|\bnext\b|\bfor \d+ seconds?\b",
    re.IGNORECASE,
)


def might_be_compound(text: str) -> bool:
    return bool(_GATE.search(command_text(text)))


def _duration_number(token: str) -> float | None:
    token = str(token or "").strip()
    return float(token) if re.fullmatch(r"\d+(?:\.\d+)?", token) else None


_DURATION = re.compile(
    r"\s*((?:\d+(?:\.\d+)?))\s*([sS](?![A-Za-z]))"
)


def extract_hold_seconds(text: str) -> float | None:
    """Return the explicit hold duration in seconds if specified by the user (e.g., "hold for 3 s", "dance 30s")."""

    m = _DURATION.search(command_text(text))
    if not m:
        return None
    value = _duration_number(m.group(1))
    if value is None:
        return None
    seconds = value
    return min(seconds, MAX_HOLD_SECONDS) if seconds > 0 else None


_QUOTED_TEXT = re.compile(
    r""""[^"]*"|“[^”]*”|‘[^’]*’|「[^」]*」|『[^』]*』|`[^`]*`|(?<!\w)'[^']*'(?!\w)"""
)
_DANCE_CLAUSE = re.compile(r"[，,。!?！？；;\n]+|\.(?!\d)")
_NON_CURRENT_DANCE = re.compile(
    r"\b(?:no|not|don't|never|stop|cancel|yesterday|earlier|previously|tomorrow|later|future|"
    r"if|suppose|example|read|repeat|recite|quote|following)\b",
    re.IGNORECASE,
)
_EN_DANCE_DURATION = re.compile(
    r"^(?:(?:please|can you|could you|would you|then|now|and|also)\s+)*"
    r"(?:(?:do|perform)\s+(?:a\s+)?)?"
    r"(?P<number>\d+(?:\.\d+)?)\s*[- ]\s*second(?:s)?\s+"
    r"(?:hand[- ]gesture\s+|gesture\s+)?dance(?:\s+please)?$",
    re.IGNORECASE,
)
_EN_DANCE_FOR_DURATION = re.compile(
    r"^(?:(?:please|can you|could you|would you|then|now|and|also)\s+)*"
    r"dance\s+for\s+(?P<number>\d+(?:\.\d+)?)\s*(?:seconds?|s)(?:\s+please)?$",
    re.IGNORECASE,
)
_RENDERED_DANCE = re.compile(r"\b(?:dance|dances|dancing)\b", re.IGNORECASE)
_NEGATED_DANCE = re.compile(
    r"\b(?:no|not|never|without|rather than|instead of|stop|stops|stopped)\b[^.!?]{0,40}\b(?:dance|dances|dancing)\b",
    re.IGNORECASE,
)


def explicit_dance_hold_seconds(user_text: str, performance: str) -> float | None:
    """Return the bounded minimum hold duration in seconds for a rendered unsplit dance request."""

    performance = str(performance or "")
    if not _RENDERED_DANCE.search(performance) or _NEGATED_DANCE.search(performance):
        return None
    source = _QUOTED_TEXT.sub(" [quoted] ", str(user_text or ""))
    if _NON_CURRENT_DANCE.search(source) or re.search(
        r"""["“”‘’「」『』`]|(?<!\w)'|'(?!\w)""", source
    ):
        return None
    durations = []
    for clause in _DANCE_CLAUSE.split(source):
        clause = clause.strip()
        match = _EN_DANCE_DURATION.fullmatch(clause) or _EN_DANCE_FOR_DURATION.fullmatch(clause)
        if not match:
            continue
        number = _duration_number(match.group("number"))
        multiplier = 1.0
        if number is not None and 0 < number * multiplier <= MAX_HOLD_SECONDS:
            durations.append(number * multiplier)
    return max(durations) if durations else None


_PARALLEL = re.compile(r"while |at the same time", re.IGNORECASE)


def _strip(text: str) -> str:
    return re.sub(r"^[\s,;.]+|[\s,;]+$", "", text)


def split_regex(text: str) -> ActionPlan:
    """Offline fallback: treat the utterance as a single step and extract any explicit hold duration."""

    started = time.monotonic()
    source = command_text(text).strip()
    if not source:
        return ActionPlan((), "regex")
    step = ActionStep(_strip(source), extract_hold_seconds(source))
    return ActionPlan((step,), "regex", time.monotonic() - started)


_PLANNER_PROMPT = """You are an action sequencer for avatar video prompts. Given a user utterance to the avatar, decide whether it contains multiple physical actions that must run sequentially, and split them if so. Do not reply to the user or alter the action meaning.

Do NOT split (`split=false`, keep the original utterance as a single step) if ANY of the following holds:
1. Only one action, or one action with modifiers ("step left while facing the camera").
2. Actions are simultaneous/parallel ("while...", "at the same time", "wave while speaking").
3. Questions, chitchat, introductions, reading aloud, explanations, or speech requests with no sequential physical actions.
4. Cancel/pause/resume commands ("stop everything", "pause").
5. One-off visual edits (changing background, outfit, hairstyle, or held items), even if multiple edits appear in one sentence. However, if a physical action follows the edit ("after changing, spin around"), the edit is step 1 and the action is step 2.

When splitting:
- Order steps sequentially as stated (maximum 5 steps). Strip temporal connectors ("then", "after", "finally") from step text.
- Write each step in the user's original language (do not translate) as a standalone imperative preserving left/right, counts, angles, directions, and durations.
- Copy sentence-wide constraints ("keep facing the camera") into every step.
- Restore omitted objects in later steps (e.g., "tie up your loose curly hair, hold for 20s, then let it down" -> step 2 text is "Let your hair down"; "put it down" after raising right hand -> "Put down your right hand").
- Keep simultaneous action and speech in the same step. Pure speech/reading/introduction is never a separate step ("after changing, say 'We are in the garden'" stays in the edit step; "After speaking, ..." only marks the start of the next physical step).
- Two groups of parallel actions joined by "then/after that/next" become two steps.
- Set `hold_seconds` (numeric seconds) only when the user explicitly states a duration ("hold for 3 seconds" -> 3, "dance for 30s" -> 30); otherwise `null`. Never invent durations.

Output JSON only, no explanation:
{"split": true|false, "steps": [{"text": "...", "hold_seconds": null}]}

Examples:
Input: Raise your right hand, hold for 3 seconds, put it down, then raise your left hand and wave three times
{"split": true, "steps": [{"text": "Raise and hold your right hand", "hold_seconds": 3}, {"text": "Put down your right hand", "hold_seconds": null}, {"text": "Raise your left hand and wave three times", "hold_seconds": null}]}
Input: Wave your right hand while saying 'Welcome to the stream'.
{"split": false, "steps": [{"text": "Wave your right hand while saying 'Welcome to the stream'.", "hold_seconds": null}]}"""


def _parse_llm(content: str, original: str) -> ActionPlan | None:
    text = str(content or "").strip()
    text = re.sub(r"^```(?:json)?|```$", "", text, flags=re.MULTILINE).strip()
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        data = json.loads(text[start : end + 1])
    except ValueError:
        return None
    raw = data.get("steps")
    if not isinstance(raw, list) or not raw:
        return None
    steps: list[ActionStep] = []
    for item in raw[:MAX_STEPS]:
        if isinstance(item, str):
            item = {"text": item}
        if not isinstance(item, dict):
            return None
        body = str(item.get("text") or "").strip()
        if not body:
            return None
        hold = item.get("hold_seconds")
        try:
            hold = float(hold) if hold not in (None, "", "null") else None
        except (TypeError, ValueError):
            hold = None
        if hold is not None and not 0 < hold <= MAX_HOLD_SECONDS:
            hold = None
        steps.append(ActionStep(body, hold))
    if not data.get("split", len(steps) > 1):
        hold = next((s.hold_seconds for s in steps if s.hold_seconds), None)
        return ActionPlan((ActionStep(original.strip(), hold),), "llm")
    return ActionPlan(tuple(steps), "llm")


def split_llm(
    text: str,
    chat_client: Callable[..., tuple[str, dict, str | None]],
    *,
    timeout_seconds: float = 3.0,
) -> ActionPlan | None:
    """One bounded qwen call. ``None`` means "could not decide": the caller keeps one step."""

    started = time.monotonic()
    messages = [
        {"role": "system", "content": _PLANNER_PROMPT},
        {"role": "user", "content": f"Input: {text.strip()}"},
    ]

    def call():
        content, _usage, _rid = chat_client(messages, max_tokens=400)
        return content

    try:
        future = _EXECUTOR.submit(call)
        content = future.result(timeout=timeout_seconds)
    except (FutureTimeout, Exception):  # noqa: BLE001
        return None
    plan = _parse_llm(content, text)
    if plan is None:
        return None
    return ActionPlan(plan.steps, "llm", time.monotonic() - started)


def plan_action_steps(
    text: str,
    *,
    mode: str,
    chat_client: Callable[..., tuple[str, dict, str | None]] | None,
    timeout_seconds: float = 3.0,
) -> ActionPlan | None:
    """The plan the engine acts on, or ``None`` for "treat it as one request, as before"."""

    if mode in ("", "off", None) or not might_be_compound(text):
        return None
    if mode == "regex":
        plan = split_regex(text)
        if _PARALLEL.search(text):
            return None
        return plan if plan.split or plan.steps and plan.steps[0].hold_seconds else None
    if mode == "llm" and chat_client is not None:
        plan = split_llm(text, chat_client, timeout_seconds=timeout_seconds)
        if plan is None:
            if _PARALLEL.search(text):
                return None
            fallback = split_regex(text)
            if fallback.split or fallback.steps and fallback.steps[0].hold_seconds:
                return ActionPlan(fallback.steps, "regex-fallback", fallback.elapsed_seconds)
            return None
        return plan if plan.split or plan.steps[0].hold_seconds else None
    return None


def encode_steps(steps: Sequence[dict]) -> str:
    return json.dumps(list(steps), ensure_ascii=False, separators=(",", ":"))


def step_record(prompt, hold, *, item=None, accessory=None, posture=None) -> dict:
    """One later step as plain JSON: its prompt, hold and the state it commits when it plays."""

    record: dict = {"prompt": {str(k): str(v) for k, v in prompt.items() if isinstance(v, str)}}
    if hold:
        record["hold"] = float(hold)
    if item is not None and (item.holding_subject or item.item):
        record["item"] = {
            "holding_subject": item.holding_subject,
            "item": item.item,
            "reference_id": item.reference_id,
        }
    if accessory is not None and (accessory.states or accessory.phrases):
        record["accessory"] = {
            "states": [list(x) for x in accessory.states],
            "phrases": [list(x) for x in accessory.phrases],
        }
    posture_name = getattr(posture, "posture", None)
    if posture_name:
        record["posture"] = posture_name
    return record


def step_feedback(record: dict):
    """(item_feedback, accessory_feedback, posture_state) of a decoded step; ``None`` when absent."""

    from ..state.accessories import AccessoryFeedback
    from ..state.posture import BodyPostureState
    from ..engine import ItemFeedback

    item = record.get("item")
    accessory = record.get("accessory")
    posture = record.get("posture")
    return (
        ItemFeedback(**item) if isinstance(item, dict) else None,
        AccessoryFeedback(
            states=tuple((str(k), bool(v)) for k, v in accessory.get("states", ())),
            phrases=tuple((str(k), str(v)) for k, v in accessory.get("phrases", ())),
        )
        if isinstance(accessory, dict)
        else None,
        BodyPostureState(posture) if isinstance(posture, str) else None,
    )


def decode_steps(raw: str) -> list[dict]:
    try:
        data = json.loads(raw)
    except (TypeError, ValueError):
        return []
    return (
        [s for s in data if isinstance(s, dict) and isinstance(s.get("prompt"), dict)]
        if isinstance(data, list)
        else []
    )


__all__ = [
    "ACTION_HOLD_KEY",
    "ACTION_STEPS_KEY",
    "ActionPlan",
    "ActionStep",
    "decode_steps",
    "encode_steps",
    "extract_hold_seconds",
    "might_be_compound",
    "plan_action_steps",
    "step_feedback",
    "step_record",
    "split_llm",
    "split_regex",
]
