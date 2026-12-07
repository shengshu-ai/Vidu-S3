"""Provide an asyncio runtime for scheduling concurrent Recap turns around a synchronous Recap engine."""

from importlib import import_module as _import_module
from typing import Any as _Any

_EXPORTS: dict[str, str] = {
    "Clock": "scheduling",
    "IdleBaseline": "events",
    "RecapEngineProtocol": "runtime",
    "RecapError": "events",
    "RecapEvent": "events",
    "RecapPrompt": "events",
    "RecapRuntime": "runtime",
    "RecapRuntimeConfig": "config",
    "SpeakingBaseline": "events",
    "SystemClock": "scheduling",
    "TurnSequencer": "scheduling",
    "live_session_runtime_config": "config",
}

__all__ = [
    "Clock",
    "IdleBaseline",
    "RecapEngineProtocol",
    "RecapError",
    "RecapEvent",
    "RecapPrompt",
    "RecapRuntime",
    "RecapRuntimeConfig",
    "SpeakingBaseline",
    "SystemClock",
    "TurnSequencer",
    "live_session_runtime_config",
]


def __getattr__(name: str) -> _Any:
    """Import the defining submodule on first use (keeps package import order-independent)."""
    submodule = _EXPORTS.get(name)
    if submodule is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(_import_module(f"{__name__}.{submodule}"), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted({*globals(), *_EXPORTS})
