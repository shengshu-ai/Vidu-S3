"""Package-owned composition of model-facing business prompt text."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

BehaviorPromptTarget = Literal["omni", "recap"]
_HISTORY_HEADER = (
    "Recent conversation context (do not repeat completed actions unless requested again):\n"
)
_CURRENT_REQUEST_HEADER = "\n\nCurrent user request:\n"


@dataclass(frozen=True)
class BehaviorPromptSpec:
    id: str
    description: str
    trigger_examples: tuple[str, ...] = ()
    omni_instruction: str | None = None
    recap_instruction: str | None = None
    default_duration_ms: int | None = None


@dataclass(frozen=True)
class RecapConversationTurn:
    user_text: str
    assistant_text: str


def render_behavior_prompt_block(
    behaviors: Sequence[BehaviorPromptSpec],
    *,
    target: BehaviorPromptTarget,
) -> str:
    """Render customer behavior definitions into one model-facing block."""

    attribute = {"omni": "omni_instruction", "recap": "recap_instruction"}[target]
    rows = []
    for behavior in behaviors:
        instruction = getattr(behavior, attribute)
        if not instruction:
            continue
        examples = (
            f" Trigger examples: {'; '.join(behavior.trigger_examples)}."
            if behavior.trigger_examples
            else ""
        )
        duration = (
            f" Suggested duration: {behavior.default_duration_ms} ms."
            if behavior.default_duration_ms is not None
            else ""
        )
        rows.append(
            f"- [{behavior.id}] {behavior.description}.{examples}{duration} "
            f"Instruction: {instruction}"
        )
    if not rows:
        return ""
    return "## Customer Behavior Library\n" + "\n".join(rows)


def format_recap_user_input(
    user_text: str,
    conversation_history: Sequence[RecapConversationTurn] = (),
) -> str:
    """Compose current Recap input without replaying completed prior actions."""

    if not conversation_history:
        return str(user_text)
    history = "\n".join(
        f"Previous user: {turn.user_text}\nPrevious assistant: {turn.assistant_text}"
        for turn in conversation_history
    )
    return f"{_HISTORY_HEADER}{history}{_CURRENT_REQUEST_HEADER}{user_text}"


def current_recap_request(text: str) -> str:
    """Read current intent without treating the packaged history as a command."""
    if text.startswith(_HISTORY_HEADER) and _CURRENT_REQUEST_HEADER in text:
        return text.rsplit(_CURRENT_REQUEST_HEADER, 1)[1]
    return text


__all__ = [
    "BehaviorPromptSpec",
    "BehaviorPromptTarget",
    "RecapConversationTurn",
    "format_recap_user_input",
    "render_behavior_prompt_block",
]
