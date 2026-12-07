"""Manage caller-specified facial expression directives independently of dialogue or other fields.
Supports `"replace"` mode (always overrides `Emotion` while keeping per-turn annotator text in
`Additional Information`) and `"fallback"` mode (fills `Emotion` only when the annotator produces
nothing)."""

from __future__ import annotations

from typing import TYPE_CHECKING

from .timing import TimingWindow

if TYPE_CHECKING:
    pass

import re
from collections.abc import Mapping
from typing import Literal

MAX_EXPRESSION_CHARS = 300
FacialExpressionMode = Literal["replace", "fallback"]

_EXPRESSION_MARKER = "Standing facial expression directive:"

_FACIAL_STATE_RES = (
    re.compile(
        r"\b(?:expression|smile|smiling|grin|frown|smirk|scowl|grimac)\w*\b|\b(?:eyes?|eyebrows?|mouth|lips|face|cheeks?|brow)\b[^.]{0,48}?\b(?:smil\w*|frown\w*|relax\w*|soft|warm|neutral|serene|calm|expressionless|curved|parted|pursed|furrowed|raised|lowered|narrow\w*|wide)\b",
        re.IGNORECASE,
    ),
)

_FACIAL_APPEARANCE_RE = re.compile(
    r"\b(?:hazel|green|blue|brown|grey|gray|dark|light|amber)\b[^.]{0,24}"
    r"\beyes?\b|\beyes?\b[^.]{0,16}\b(?:large|small|almond|round|deep-set)\b",
    re.IGNORECASE,
)


def _is_facial_appearance(sentence: str) -> bool:
    if not _FACIAL_APPEARANCE_RE.search(sentence):
        return False
    return not re.search(
        r"\b(?:smil\w*|frown\w*|narrow\w*|wid\w*|squint\w*|furrow\w*|parted|pursed)\b",
        sentence,
        re.IGNORECASE,
    )


class FacialExpressionState:
    """Session facial-expression directive state specifying ``text`` (or ``None`` when inactive),
    ``mode`` against annotator output, and ``timing`` turn bounds."""

    __slots__ = ("text", "mode", "timing")

    def __init__(
        self,
        text: str | None = None,
        mode: FacialExpressionMode = "fallback",
        timing: TimingWindow | None = None,
    ) -> None:
        if mode not in ("replace", "fallback"):
            raise ValueError(
                f"facial expression mode must be 'replace' or 'fallback', not {mode!r}"
            )
        if text is not None:
            if not isinstance(text, str):
                raise TypeError("facial expression text must be text or None")
            text = " ".join(text.split())
            if not text:
                raise ValueError("facial expression text cannot be blank")
            if len(text) > MAX_EXPRESSION_CHARS:
                raise ValueError(
                    f"facial expression text exceeds {MAX_EXPRESSION_CHARS} characters"
                )
        if timing is not None and not isinstance(timing, TimingWindow):
            raise TypeError("timing must be a TimingWindow or None")
        object.__setattr__(self, "text", text)
        object.__setattr__(self, "mode", mode)
        object.__setattr__(self, "timing", timing or TimingWindow())

    def __setattr__(self, name: str, value: object) -> None:
        raise AttributeError("FacialExpressionState is immutable")

    def __eq__(self, other: object) -> bool:
        return (
            isinstance(other, FacialExpressionState)
            and other.text == self.text
            and other.mode == self.mode
            and other.timing == self.timing
        )

    def __hash__(self) -> int:
        return hash((self.text, self.mode, self.timing))

    def __repr__(self) -> str:
        return (
            f"FacialExpressionState(text={self.text!r}, mode={self.mode!r}, timing={self.timing!r})"
        )

    @property
    def active(self) -> bool:
        return self.text is not None

    def as_dict(self) -> dict[str, object]:
        return {"text": self.text, "mode": self.mode, "timing": self.timing.as_dict()}


def apply_facial_expression(
    prompt: Mapping[str, object],
    state: FacialExpressionState | None,
) -> dict[str, object]:
    """Apply the active facial-expression directive to ``prompt`` in ``"replace"`` or ``"fallback"``
    mode, returning ``prompt`` unchanged when no directive is active."""

    result: dict[str, object] = dict(prompt)
    if state is None or not state.active:
        return result

    directive = str(state.text)
    existing_emotion = str(result.get("Emotion") or "").strip()

    if state.mode == "replace":
        result["Emotion"] = directive
        if existing_emotion and existing_emotion.casefold() != directive.casefold():
            guard = (
                f"{_EXPRESSION_MARKER} {directive}. "
                "This overrides any other expression described for this segment."
            )
            existing_info = _without_expression_constraint(
                str(result.get("Additional Information") or "")
            )
            result["Additional Information"] = (
                f"{existing_info.rstrip('.')}. {guard}"
                if existing_info and existing_info.casefold() != "none"
                else guard
            )
    else:
        if not existing_emotion:
            result["Emotion"] = directive

    return result


def expression_for_pose(state: FacialExpressionState | None) -> str:
    """Return the active directive's compact expression sentence for the persona-compiler pose block,
    or an empty string when inactive."""

    if state is None or not state.active:
        return ""
    return _as_expression_sentence(state.text)


_EXPRESSION_SUBJECT_START = re.compile(
    r"^(?:her|his|its|their|she|he|they|it|the character's)\b",
    re.IGNORECASE,
)


def _as_expression_sentence(text: str) -> str:
    """One sentence stating the face, whichever spelling the directive used."""

    body = " ".join(str(text or "").split()).rstrip(".。")
    if not body:
        return ""
    if _EXPRESSION_SUBJECT_START.match(body):
        return f"{body[0].upper()}{body[1:]}."
    if re.match(r"^(?:A\s|[A-Z][a-z])", body):
        body = body[0].lower() + body[1:]
    return f"Her expression is {body}."


def apply_facial_expression_to_subject(
    subject: str,
    state: FacialExpressionState | None,
) -> str:
    """Replace or insert the active facial-expression directive into the static region of ``subject``
    so it persists across silent turns."""

    if state is None or not state.active:
        return str(subject or "").strip()
    sentence = expression_for_pose(state)
    if not sentence:
        return str(subject or "").strip()

    parts = _split_keeping_markers(str(subject or ""))
    replaced = False
    out: list[str] = []
    for prefix, body in parts:
        if not replaced and _is_facial_state_sentence(body):
            out.append(f"{prefix}{sentence}")
            replaced = True
            continue
        out.append(f"{prefix}{body}")
    if not replaced:
        out = _insert_into_static_region(out, parts, sentence)
    return re.sub(r"\s{2,}", " ", " ".join(out)).strip()


_MARKED_KIND = re.compile(r"^\(\d+\)\s*\(([SDMH])\)")
_NUMBERED = re.compile(r"^\((\d+)\)")


def _insert_into_static_region(
    out: list[str],
    parts: list[tuple[str, str]],
    sentence: str,
) -> list[str]:
    """Insert an expression sentence into the static region of ``subject``, using an ``(N)(S)`` marker
    when numbered or placing it after the first sentence when unmarked."""

    numbered = [
        int(match.group(1)) for prefix, _ in parts if (match := _NUMBERED.match(prefix)) is not None
    ]
    marked = any(_MARKED_KIND.match(prefix) for prefix, _ in parts)
    if marked:
        next_number = (max(numbered) + 1) if numbered else 1
        out.append(f"({next_number})(S) {sentence}")
        return out
    if len(out) >= 2:
        out.insert(1, f"{sentence} ")
        return out
    out.append(f" {sentence}")
    return out


_MARKER_PREFIX = re.compile(r"^(?:\(\d+\)\s*)?(?:\([SDMH]\)\s*)?")
_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])(?=\s|$)|(?<=[。！？])")


def _split_keeping_markers(text: str) -> list[tuple[str, str]]:
    """Split a Subject into ``(marker_prefix, sentence)`` pairs."""

    result: list[tuple[str, str]] = []
    for chunk in _SENTENCE_SPLIT.split(text):
        chunk = chunk.strip()
        if not chunk:
            continue
        match = _MARKER_PREFIX.match(chunk)
        prefix = match.group(0) if match else ""
        result.append((prefix, chunk[len(prefix) :].strip()))
    return result


def _is_facial_state_sentence(sentence: str) -> bool:
    """Whether one bare sentence is a claim about the current face."""

    if not sentence:
        return False
    if not any(pattern.search(sentence) for pattern in _FACIAL_STATE_RES):
        return False
    return not _is_facial_appearance(sentence)


def without_facial_state_sentences(subject: str) -> str:
    """Return ``subject`` sentences that do not describe current facial state, with sentence markers
    removed."""

    return " ".join(
        sentence
        for _prefix, sentence in _split_keeping_markers(str(subject or ""))
        if sentence and not _is_facial_state_sentence(sentence)
    )


def resolve_facial_subject(subject: str, state: FacialExpressionState | None) -> str:
    """Remove baseline dynamic facial-state sentences that conflict with an active directive while
    preserving structural appearance and non-facial sentences."""

    resolved = str(subject or "").strip()
    if not resolved or state is None or not state.active:
        return resolved
    sentences = [s.strip() for s in re.split(r"(?<=[.!?。！？])\s+", resolved) if s.strip()]
    kept = [
        sentence
        for sentence in sentences
        if not (
            any(pattern.search(sentence) for pattern in _FACIAL_STATE_RES)
            and not _is_facial_appearance(sentence)
        )
    ]
    return re.sub(r"\s{2,}", " ", " ".join(kept)).strip()


def update_facial_expression(
    previous: FacialExpressionState | None,
    directive: object,
    mode: FacialExpressionMode = "fallback",
) -> FacialExpressionState:
    """Update the session facial-expression directive from a control input, clearing on ``None``,
    wrapping a string, or preserving a ``FacialExpressionState``."""

    if directive is None:
        return FacialExpressionState()
    if isinstance(directive, FacialExpressionState):
        return directive
    if isinstance(directive, str):
        text = directive.strip()
        return FacialExpressionState(text, mode=mode) if text else FacialExpressionState()
    raise TypeError("facial expression directive must be text, FacialExpressionState, or None")


_EXPRESSION_OVERRIDE_TAIL = "This overrides any other expression described for this segment."


def _without_expression_constraint(value: str) -> str:
    if _EXPRESSION_MARKER not in value:
        return value
    parts = [part.strip() for part in value.split(". ")]
    kept = []
    dropping = False
    for part in parts:
        if _EXPRESSION_MARKER in part:
            dropping = True
            continue
        if dropping and _EXPRESSION_OVERRIDE_TAIL.rstrip(".") in part:
            dropping = False
            continue
        if not dropping:
            kept.append(part)
    return ". ".join(part for part in kept if part).strip()


__all__ = [
    "MAX_EXPRESSION_CHARS",
    "FacialExpressionMode",
    "FacialExpressionState",
    "apply_facial_expression",
    "apply_facial_expression_to_subject",
    "expression_for_pose",
    "resolve_facial_subject",
    "update_facial_expression",
    "without_facial_state_sentences",
]
