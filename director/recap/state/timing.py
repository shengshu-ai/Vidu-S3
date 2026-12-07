"""Turn-based timing window evaluation (`total_turns`, `interval_turns`, `active_turns`) for standing
expression and default-action directives."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class TimingWindow:
    """When a standing directive applies, expressed in session turns."""

    total_turns: int | None = None
    interval_turns: int = 1
    active_turns: int = 1

    def __post_init__(self) -> None:
        total = self.total_turns
        if total is not None:
            if not isinstance(total, int) or isinstance(total, bool):
                raise TypeError("total_turns must be an int or None")
            if total < 1 or total > 10_000:
                raise ValueError("total_turns must be between 1 and 10000")
        for name in ("interval_turns", "active_turns"):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool):
                raise TypeError(f"{name} must be an int")
            if value < 1 or value > 100:
                raise ValueError(f"{name} must be between 1 and 100")

    @property
    def unlimited(self) -> bool:
        return self.total_turns is None

    def applies_on(self, turn: int) -> bool:
        """Whether the directive applies on the zero-based ``turn`` of the session."""
        if turn < 0:
            raise ValueError("turn must be non-negative")
        if self.total_turns is not None and turn >= self.total_turns:
            return False
        return (turn % self.interval_turns) < self.active_turns

    def as_dict(self) -> dict[str, int | None]:
        return {
            "total_turns": self.total_turns,
            "interval_turns": self.interval_turns,
            "active_turns": self.active_turns,
        }


__all__ = ["TimingWindow"]
