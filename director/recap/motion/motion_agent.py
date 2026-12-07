"""Plan whole-body actions from the current baseline text and committed posture, prepending a stand-up
sentence before dances, turns, walks, or moves when the character is seated, kneeling, crouching, or
lying."""

from __future__ import annotations

import re
from dataclasses import dataclass

from ..state.posture import BodyPostureState, _without_posture_state_constraint

_SEATED = re.compile(r"seated|\bsitting\b|\bsits?\b", re.IGNORECASE)
_LYING = re.compile(r"\b(?:lies|lying|reclines?|reclining)\b", re.IGNORECASE)
_CROUCH = re.compile(r"\bcrouch|\bsquat", re.IGNORECASE)
_KNEEL = re.compile(r"\bkneel", re.IGNORECASE)
_STANDING = re.compile(r"\bstanding\b|\bstands?\b", re.IGNORECASE)
_NEEDS_STANDING = re.compile(
    r"\b(?:dance|dancing|spin|twirl|walk|run|jump|relocate|turn\s+around)\b",
    re.IGNORECASE,
)
_LOCAL_ROTATION = re.compile(
    r"(?:wrist|hand|arm|finger|neck|head|eyes?|shoulder)s?[^，,。.!?；;]{0,12}(?:\b(?:spin|twirl|rotate)\b)",
    re.IGNORECASE,
)
_HOLDING = re.compile(r"\b(?:holds?|holding)\b", re.IGNORECASE)
_SEATED_OR_LYING_SENTENCE = re.compile(
    r"\b(?:sits?|sitting|seated|lies|lying|reclines?|reclining)\b",
    re.IGNORECASE,
)
_STAYS_DOWN = re.compile(
    r"The character stays (?:seated|kneeling|crouching|lying)\b[^.]*\.",
    re.IGNORECASE,
)
_SUPPORTS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("sofa", re.compile(r"\bcouch\b|\bsofa\b", re.IGNORECASE)),
    ("chair", re.compile(r"\bchair\b|\bstool\b", re.IGNORECASE)),
    ("bed", re.compile(r"\bbed\b", re.IGNORECASE)),
)
_OBJECTS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("sofa", _SUPPORTS[0][1]),
    ("chair", _SUPPORTS[1][1]),
    ("bed", _SUPPORTS[2][1]),
    ("table", re.compile(r"\btable\b|\bdesk\b", re.IGNORECASE)),
    ("cup", re.compile(r"\bcup\b|\bmug\b", re.IGNORECASE)),
)
_LEAVING = frozenset({"sit", "lie", "lie_supine", "lie_prone", "lie_on_side", "crouch", "kneel"})


@dataclass(frozen=True)
class SceneObservation:
    """The pose and nearby objects recap can actually see on this turn."""

    posture: str | None
    support: str | None
    objects: tuple[str, ...]
    holding: bool
    frame_seen: bool
    source: str

    def as_dict(self) -> dict[str, object]:
        return {
            "posture": self.posture,
            "support": self.support,
            "objects": list(self.objects),
            "holding": self.holding,
            "frame_seen": self.frame_seen,
            "source": self.source,
        }


@dataclass(frozen=True)
class MotionPlan:
    """How this utterance starts from the observed pose. Empty when no change."""

    steps: tuple[str, ...]
    user_note: str
    performance_prefix: str
    leaves_support: bool
    observation: SceneObservation

    def as_dict(self) -> dict[str, object]:
        return {
            "steps": list(self.steps),
            "user_note": self.user_note,
            "performance_prefix": self.performance_prefix,
            "leaves_support": self.leaves_support,
            "observation": self.observation.as_dict(),
        }


_CHARACTER_SUBJECT = re.compile(
    r"^\s*(?:she|he|they|the\s+(?:character|subject|person|woman|man|girl|boy|presenter)"
    r"|(?:a|an)\s+(?:young\s+)?(?:woman|man|girl|boy|person))\b",
    re.IGNORECASE,
)


def _character_sentences(text: str) -> str:
    """Only the sentences of ``text`` that are about the character, not about an object."""

    parts = re.split(r"(?<=[.!?])\s+", text.strip())
    return " ".join(part for part in parts if _CHARACTER_SUBJECT.match(part))


def observe_scene(
    subject: str,
    environment: str = "",
    posture: BodyPostureState | None = None,
    holding_subject: str = "",
    *,
    frame_seen: bool = False,
) -> SceneObservation:
    """Read pose and objects from committed state and the current prompt text."""

    text = f"{subject or ''}\n{environment or ''}"
    if posture is not None and posture.active:
        named = posture.posture
        source = "committed"
    else:
        named = _posture_in_text(str(subject or "")) or _posture_in_text(
            _character_sentences(str(environment or ""))
        )
        source = "baseline" if named else "unknown"
    support = next((name for name, pattern in _SUPPORTS if pattern.search(text)), None)
    objects = tuple(name for name, pattern in _OBJECTS if pattern.search(text))
    holding = (
        bool(str(holding_subject or "").strip()) or _HOLDING.search(str(subject or "")) is not None
    )
    return SceneObservation(
        posture=named,
        support=support,
        objects=objects,
        holding=holding,
        frame_seen=bool(frame_seen),
        source=source,
    )


def plan_stateful_motion(user_text: str, observation: SceneObservation) -> MotionPlan:
    """Stand up before a whole-body action when the current pose cannot start it."""

    text = str(user_text or "")
    already = _already_in_requested_posture(text, observation)
    if already:
        return MotionPlan((), already, "", False, observation)
    if observation.posture not in _LEAVING or _NEEDS_STANDING.search(text) is None:
        return MotionPlan((), "", "", False, observation)
    if _LOCAL_ROTATION.search(text):
        return MotionPlan((), "", "", False, observation)
    place = (
        f" from the {observation.support}"
        if observation.support
        else (" from the seat" if observation.posture == "sit" else "")
    )
    if str(observation.posture).startswith("lie"):
        first = f"sit up and stand up{place}"
        verb = f"sits up and stands up{place}"
    else:
        first = f"stand up{place}"
        verb = f"stands up{place}"
    held = ", still holding what is already in hand" if observation.holding else ""
    prefix = f"The character first {verb}{held}, then"
    pose = _pose_phrase(observation)
    others = [name for name in observation.objects if name != observation.support]
    extra = f" Also in view: {', '.join(others)}." if others else ""
    keep = " Keep holding what is already in hand." if observation.holding else ""
    note = (
        f"Current scene: the character is {pose}.{extra} "
        f"First {first}, then do what the user asked. "
        f"Do not begin that action while the previous posture is still held.{keep}"
    )
    return MotionPlan((first, "then the requested action"), note, prefix, True, observation)


_PLAIN_SIT = re.compile(
    r"^(?:sit\s+down|take\s+a\s+seat)[\s,，。.!！]*$",
    re.IGNORECASE,
)
_PLAIN_STAND = re.compile(
    r"^(?:stand\s+up|get\s+up)[\s,，。.!！]*$",
    re.IGNORECASE,
)


def _already_in_requested_posture(text: str, observation: SceneObservation) -> str:
    """Return True if the character is already in the posture requested by the user so redundant
    transition actions are omitted."""

    text = text.strip()
    if observation.posture == "sit" and _PLAIN_SIT.match(text):
        place = f" on the {observation.support}" if observation.support else ""
        return (
            f"Current scene: the character is already seated{place}. The user asked her to sit "
            "down; she already is. Write no body action for this request: keep her seated as "
            "she is and output exactly (none) for the action."
        )
    if observation.posture in {"stand", "baseline_stand"} and _PLAIN_STAND.match(text):
        return (
            "Current scene: the character is already standing. The user asked her to stand up; "
            "she already is. Write no body action for this request: keep her standing as she is "
            "and output exactly (none) for the action."
        )
    return ""


def apply_motion_to_prompt(prompt: dict[str, object], plan: MotionPlan) -> dict[str, object]:
    """Put the standing-up sentence into the prompt and drop the seated hold."""

    if not plan.leaves_support:
        return dict(prompt)
    result = dict(prompt)
    result["Subject"] = _release_support_subject(str(result.get("Subject") or ""))
    performance = _without_stay_down(str(result.get("Performance") or ""))
    result["Performance"] = _prefix_performance(performance, plan.performance_prefix)
    additional = _without_posture_state_constraint(str(result.get("Additional Information") or ""))
    result["Additional Information"] = additional
    return result


def _posture_in_text(text: str) -> str | None:
    if _LYING.search(text):
        return "lie"
    if _SEATED.search(text):
        return "sit"
    if _CROUCH.search(text):
        return "crouch"
    if _KNEEL.search(text):
        return "kneel"
    if _STANDING.search(text):
        return "stand"
    return None


def _pose_phrase(observation: SceneObservation) -> str:
    support = f" on a {observation.support}" if observation.support else ""
    posture = observation.posture or ""
    if posture.startswith("lie"):
        return f"lying{support or ' down'}"
    if posture == "sit":
        return f"sitting{support}"
    if posture == "crouch":
        return "crouching"
    if posture == "kneel":
        return "kneeling"
    return posture or "in the current pose"


def _release_support_subject(subject: str) -> str:
    kept: list[str] = []
    for sentence in re.split(r"(?<=[.!?。！？])\s+", subject.strip()):
        sentence = sentence.strip()
        if not sentence or _SEATED_OR_LYING_SENTENCE.search(sentence):
            continue
        kept.append(sentence)
    cleaned = " ".join(kept).strip()
    if not cleaned:
        return "The character is standing."
    if _STANDING.search(cleaned) is None:
        separator = "" if cleaned.endswith((".", "!", "?")) else "."
        cleaned = f"{cleaned}{separator} The character is standing."
    return cleaned


def _without_stay_down(performance: str) -> str:
    return _STAYS_DOWN.sub("", performance).strip()


def _prefix_performance(performance: str, prefix: str) -> str:
    text = performance.strip()
    lead = prefix.strip()
    if text.lower().startswith(lead.lower()):
        return text
    if re.search(r"\bstands up\b", text[:96], re.IGNORECASE):
        return text
    if _ALREADY_RISES.search(text[:400]):
        return text
    return f"{lead} {text}".strip()


_ALREADY_RISES = re.compile(
    r"\b(?:rises?|stands? up|gets? up|pushes? (?:up|through)|"
    r"straighten(?:s|ing)? (?:her|his) legs)\b",
    re.IGNORECASE,
)
