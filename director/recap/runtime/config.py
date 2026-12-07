from dataclasses import dataclass


@dataclass(frozen=True)
class RecapRuntimeConfig:
    """Prompt-anchored timer configuration for the static closed baseline."""

    idle_seconds: float = 10.0
    repeat_idle: bool = True

    def __post_init__(self) -> None:
        if self.idle_seconds <= 0:
            raise ValueError("idle_seconds must be positive")


def live_session_runtime_config(*, idle_seconds: float = 10.0) -> RecapRuntimeConfig:
    """Resolve package policy for a continuously streamed live session."""

    return RecapRuntimeConfig(
        idle_seconds=float(idle_seconds),
        repeat_idle=False,
    )
