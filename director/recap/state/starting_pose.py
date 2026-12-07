"""Preserve baseline limb and starting posture sentences in video prompts as the initial pose for the
turn's action."""

from __future__ import annotations

import re
from collections.abc import Mapping

_SENTENCE = re.compile(r"(?<=[.!?。！？])\s+")
_MARKERS = re.compile(r"(?:\(\d+\)\s*)?\([SDMH]\)\s*")
_POSTURE = re.compile(
    r"\b(?:stands?|standing|sits?|sitting|seated|kneels?|kneeling|lies|lying|"
    r"reclines?|crouches?|crouching|faces|facing)\b",
    re.I,
)
_LIMB = re.compile(
    r"\b(?:hands?|arms?|forearms?|elbows?|legs?|feet|foot|knees?|shoulders?|paws?)\b",
    re.I,
)
_TRANSIENT = re.compile(
    r"\b(?:waves?|walks?|steps?|raises?|lifts?|reaches?|nods?|turns?|sits?\s+down|"
    r"stands?\s+up)\b",
    re.I,
)
_EXPRESSION = re.compile(r"\bexpression\b", re.I)
_REFERENCE_CONTRACT = re.compile(
    r"\bexact Image\d+\s+subject\b|\breferenced target\b|\bpixels alone supply\b",
    re.I,
)
_CROSSED_LEGS = re.compile(
    r"\bcross-legged\b|\bcrossed\s+(?:legs|ankles)\b|"
    r"\b(?:legs?|ankles|feet)\b[^.]{0,40}\bcrossed\b",
    re.I,
)
_STANDING_HOLD = re.compile(
    r"\b(?:is|stays|remains)\s+standing\b|\bholds a (?:steady )?standing pose\b|"
    r"\bsteady standing pose\b",
    re.I,
)


def _sentences(subject: str) -> list[str]:
    plain = _MARKERS.sub("", str(subject or "")).strip()
    return [part.strip() for part in _SENTENCE.split(plain) if part.strip()]


def limb_pose_sentences(subject: str) -> tuple[str, ...]:
    """Static posture and limb sentences. Gestures and expressions stay out."""

    kept: list[str] = []
    for sentence in _sentences(subject):
        body = sentence.rstrip()
        if _EXPRESSION.search(body) or _TRANSIENT.search(body):
            continue
        if not (_POSTURE.search(body) or _LIMB.search(body)):
            continue
        if not body.endswith((".", "。", "!", "！")):
            body += "."
        if body not in kept:
            kept.append(body)
    return tuple(kept)


def with_starting_pose(subject: str, baseline_subject: str) -> str:
    """Prefix limb and posture sentences the turn subject no longer contains."""

    body = str(subject or "").strip()
    missing = [
        sentence
        for sentence in limb_pose_sentences(baseline_subject)
        if sentence.casefold().rstrip(".。") not in body.casefold()
    ]
    if not missing or body.casefold().startswith("starting pose:"):
        return body
    lead = "Starting pose: " + " ".join(missing)
    return f"{lead} {body}".strip() if body else lead


_HEAD_ACTION = re.compile(
    r"\b(?:nods?|nodding|tilts?|tilting|bows?|bowing)\b"
    r"|\bshakes?\b[^.]{0,40}\bhead\b"
    r"|\bhead\b[^.]{0,40}\b(?:shake|turn|tilt|nod|lean|roll)",
    re.I,
)
_HEAD_LOCK = re.compile(
    r"without tilting|does not tilt|not tilting|stays upright|remains upright|"
    r"stays centered|remains centered|head stays|head remains|"
    r"\b(?:is|stays|remains)\s+upright\b|\bupright and centered\b",
    re.I,
)
_HEAD_POSE = re.compile(
    r"\b(?:head|neck)\b[^.]{0,60}\b(?:upright|level|centered|tilt(?:ed|ing)?|straight)\b"
    r"|\b(?:upright|level|centered)\b[^.]{0,40}\b(?:head|neck)\b"
    r"|without tilting",
    re.I,
)
_BOTH_HANDS_ACTION = re.compile(
    r"\b(?:both|two)\s+(?:hands?|arms?|forearms?)\b"
    r"|\bpalms?\s+together\b"
    r"|\barms?\b[^.]{0,40}\b(?:outward|wide|spread)\b"
    r"|\bhands?\b[^.]{0,30}\b(?:meet|together)\b"
    r"|\b(?:her|his|their)\s+hands\b[^.]{0,100}\b(?:fold(?:s|ed|ing)?|together|"
    r"in front|behind|rais(?:e|es|ed|ing)|lift(?:s|ed|ing)?|cover(?:s|ed|ing)?)\b"
    r"|\b(?:fold(?:s|ed|ing)?|rais(?:e|es|ed|ing)|lift(?:s|ed|ing)?|brings?|"
    r"plac(?:e|es|ed|ing)|puts?|cover(?:s|ed|ing)?)\b[^.]{0,60}"
    r"\b(?:her|his|their|both|two)\s+hands\b"
    r"|\bboth\s+palms\b"
    r"|\bpalms\b[^.]{0,40}\b(?:under|beneath|in front)\b",
    re.I,
)
_NEW_HAND_PLACE = re.compile(
    r"\b(?:hands?|arms?|forearms?)\b[^.]{0,90}\b(?:folded|together|in front of|behind|"
    r"to (?:the |her |his |their )?(?:back of (?:her |his |their )?)?"
    r"(?:head|face|chest|mouth|ears?)|"
    r"over (?:her |his |their )?(?:head|face|chest|mouth))\b"
    r"|\b(?:folded|in front of (?:her |his |their )?(?:chest|face|mouth)|"
    r"behind (?:her |his |their )?head)\b"
    r"|\bcovers?\b[^.]{0,40}\b(?:mouth|face|ears?)\b"
    r"|\bpalms\b[^.]{0,40}\b(?:under|beneath|in front of)\b",
    re.I,
)
_LEAVES_SURFACE = re.compile(
    r"\b(?:stands?\s+up|rises?|rising|rose|gets?\s+up|stands?\s+fully|"
    r"gets?\s+to (?:her|his|their) feet)\b",
    re.I,
)
_SURFACE_HAND = re.compile(
    r"\b(?:hands?|arms?|forearms?)\b[^.]{0,80}\b(?:table|desk|counter(?:top)?)\b"
    r"|\b(?:table|desk|counter(?:top)?)\b[^.]{0,40}\b(?:hands?|arms?|forearms?)\b",
    re.I,
)
_LASTING_HAND = re.compile(
    r"\b((?:rests?|folds?|folded|places?|puts?|covers?)\s+"
    r"(?:(?:her|his|their|both|two)\s+)?hands?\b[^.]{0,100})",
    re.I,
)
_ONE_HAND_ACTION = re.compile(
    r"\b(?P<side>left|right)\b[^.]{0,40}\b(?:hand|arm|forearm)\b"
    r"|\b(?:hand|arm|forearm)\b[^.]{0,20}\b(?P<side2>left|right)\b",
    re.I,
)
_HAND_STILL = re.compile(r"\b(?:still|motionless)\b", re.I)
_HAND_WORD = re.compile(r"\b(?:hands?|arms?|forearms?|palms?|fingers?)\b", re.I)
_HAND_REST = re.compile(
    r"\b(?:hands?|arms?|forearms?)\b[^.]{0,80}\b(?:still|motionless|rest(?:s|ing)?|stay(?:s|ing)?|"
    r"grips?|holds?|holding|supports?|supporting|hangs?|hanging)\b"
    r"|\b(?:still|motionless|rest(?:s|ing)?|grips?|holds?|supports?)\b[^.]{0,40}"
    r"\b(?:hands?|arms?|forearms?)\b",
    re.I,
)
_STARTING_PREFIX = re.compile(r"^starting pose:\s*", re.I)
_IDENTITY_SENTENCE = re.compile(r"^(?:a|an)\b", re.I)
_APPEARANCE_NOUN = re.compile(
    r"\b(?:wears?|hair|skin|eyes?|shirt|dress|jacket|sweater|coat|vest)\b",
    re.I,
)


def _pose_candidates(subject: str) -> list[str]:
    kept: list[str] = []
    for sentence in _sentences(subject):
        body = _STARTING_PREFIX.sub("", sentence).strip()
        if _EXPRESSION.search(body) or _TRANSIENT.search(body):
            continue
        if _REFERENCE_CONTRACT.search(body):
            continue
        if _IDENTITY_SENTENCE.match(body) and _APPEARANCE_NOUN.search(body):
            continue
        if not (_POSTURE.search(body) or _LIMB.search(body) or _HEAD_POSE.search(body)):
            continue
        if not body.endswith((".", "。", "!", "！")):
            body += "."
        if body not in kept:
            kept.append(body)
    return kept


def _moved_hands(action: str) -> set[str]:
    if _BOTH_HANDS_ACTION.search(action):
        return {"left", "right"}
    sides: set[str] = set()
    for match in _ONE_HAND_ACTION.finditer(action):
        side = (match.group("side") or match.group("side2") or "").lower()
        if side:
            sides.add(side)
    return sides


def _hand_sides(sentence: str) -> set[str]:
    return {match.group(1).lower() for match in re.finditer(r"\b(left|right)\b", sentence)}


def _hand_conflict(sentence: str, action: str) -> str:
    """Classify how an action affects a static hand-pose sentence as `'drop'`, `'leave'`,
    `'transient'`, or `''` (unchanged)."""

    moved = _moved_hands(action)
    resting = bool(
        _HAND_REST.search(sentence)
        or (_HAND_STILL.search(sentence) and _HAND_WORD.search(sentence))
    )
    if moved and resting:
        sides = _hand_sides(sentence)
        if not sides or sides & moved:
            return "drop" if _NEW_HAND_PLACE.search(action) else "transient"
    if _LEAVES_SURFACE.search(action) and _SURFACE_HAND.search(sentence):
        return "leave"
    return ""


def _lasting_hand_sentence(action: str) -> str:
    """The resting hand pose an action settles into, when it states one."""

    for sentence in _sentences(action):
        if not _NEW_HAND_PLACE.search(sentence):
            continue
        match = _LASTING_HAND.search(sentence)
        if match is None:
            continue
        text = " ".join(match.group(1).split())
        text = text[0].upper() + text[1:]
        return text if text.endswith((".", "。")) else f"{text}."
    return ""


def remembered_pose(subject: str, action: str) -> str:
    """Return the limb pose inherited by subsequent turns after updating sentences contradicted by
    settled hand placements or seat departures."""

    action_text = " ".join(str(action or "").split())
    if not action_text:
        return str(subject or "").strip()
    kept: list[str] = []
    changed = False
    for sentence in _sentences(subject):
        kind = _hand_conflict(sentence, action_text)
        if kind in {"drop", "leave"}:
            changed = True
            continue
        kept.append(sentence)
    if not changed:
        return str(subject or "").strip()
    settled = _lasting_hand_sentence(action_text)
    if settled and settled.casefold() not in " ".join(kept).casefold():
        kept.append(settled)
    return " ".join(kept).strip()


def _name_subject(sentence: str) -> str:
    sentence = re.sub(r"^(?:She|He|They|It)\b", "<Subject1>", sentence)
    sentence = re.sub(r"^(?:Her|His|Their|Its)\b", "<Subject1>'s", sentence)
    sentence = re.sub(
        r"(?<=At the start, )(?:she|he|they|it)\b", "<Subject1>", sentence, count=1, flags=re.I
    )
    sentence = re.sub(
        r"(?<=At the start, )(?:her|his|their|its)\b",
        "<Subject1>'s",
        sentence,
        count=1,
        flags=re.I,
    )
    return sentence


def description_pose(subject: str, action: str = "") -> tuple[str, tuple[str, ...]]:
    """Build starting pose lines for Dynamic Description and identify contradicted posture locks to
    remove from Subject."""

    action_text = str(action or "")
    head = bool(_HEAD_ACTION.search(action_text))
    standing_hold = bool(_STANDING_HOLD.search(action_text) or _STANDING_HOLD.search(subject))
    lines: list[str] = []
    locks: list[str] = []
    for sentence in _pose_candidates(subject):
        if sentence.casefold().rstrip(".。") in action_text.casefold():
            continue
        if standing_hold and _CROSSED_LEGS.search(sentence):
            locks.append(sentence)
            continue
        if head and _HEAD_POSE.search(sentence) and _HEAD_LOCK.search(sentence):
            lines.append("At the start, <Subject1>'s head is upright.")
            locks.append(sentence)
            continue
        conflict = _hand_conflict(sentence, action_text)
        if conflict:
            locks.append(sentence)
            if conflict == "drop":
                continue
            text = re.sub(r"\s+still\b", "", sentence, flags=re.I)
            text = re.sub(r"\s{2,}", " ", text).strip()
            if text and text[-1] not in ".。":
                text += "."
            lines.append(_name_subject(f"At the start, {text[0].lower()}{text[1:]}"))
            continue
        lines.append(_name_subject(sentence))
    unique: list[str] = []
    for line in lines:
        if line not in unique:
            unique.append(line)
    return " ".join(unique), tuple(locks)


def without_pose_locks(text: str, locks: tuple[str, ...]) -> str:
    """Drop pose locks that Dynamic Description already restates as a start."""

    if not text or not locks:
        return text
    banned = {
        re.sub(r"\s+", " ", _STARTING_PREFIX.sub("", lock).strip()).casefold().rstrip(".。")
        for lock in locks
    }
    kept = [
        sentence
        for sentence in _sentences(text)
        if re.sub(r"\s+", " ", _STARTING_PREFIX.sub("", sentence).strip()).casefold().rstrip(".。")
        not in banned
    ]
    return " ".join(kept).strip()


def retain_prompt_pose(prompt: Mapping[str, object], baseline_subject: str) -> dict[str, object]:
    """Copy the starting pose onto a video prompt and onto each later step."""

    from ..motion.action_plan import ACTION_STEPS_KEY, decode_steps, encode_steps

    updated = dict(prompt)
    updated["Subject"] = with_starting_pose(str(prompt.get("Subject") or ""), baseline_subject)
    raw_steps = updated.get(ACTION_STEPS_KEY)
    if isinstance(raw_steps, str) and raw_steps:
        steps = decode_steps(raw_steps)
        for step in steps:
            step_prompt = step.get("prompt")
            if isinstance(step_prompt, dict):
                step_prompt["Subject"] = with_starting_pose(
                    str(step_prompt.get("Subject") or ""), baseline_subject
                )
        updated[ACTION_STEPS_KEY] = encode_steps(steps)
    return updated
