"""Configure OpenAI-compatible text and vision clients from `<SLOT>_*` environment variables, borrowing
credentials and request options only across identical target URLs while keeping session-configured
endpoints isolated."""

from __future__ import annotations

import json
import os
from collections.abc import Iterable, Mapping
from urllib.parse import urlsplit

from director.recap.clients.chat import HttpChatClient

from .external_services import ResolvedModelEndpoint

DEFAULT_RECAP_ENDPOINT = "https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions"
DEFAULT_RECAP_MODEL = "qwen3.8-flash"
DEFAULT_GEMINI_BASELINE_MODEL = "gemini-3.5-flash"
DASHSCOPE_OPTIONS = {"enable_thinking": False}

RECAP = "DIRECTOR_RECAP"
VISION = "DIRECTOR_R2V_VLM"
PLACEMENT = "DIRECTOR_PLACEMENT"
TURN_ROUTER = "DIRECTOR_TURN_ROUTER"


def _environ(environ: Mapping[str, str] | None) -> Mapping[str, str]:
    return os.environ if environ is None else environ


def _slot(values: Mapping[str, str], slot: str, field: str, default: str) -> str:
    return values.get(f"{slot}_{field}", "").strip() or default


def _is_dashscope(endpoint: str) -> bool:
    host = (urlsplit(endpoint).hostname or "").lower()
    return host.startswith("dashscope") and host.endswith(".aliyuncs.com")


def _same_endpoint(
    endpoint: str, lenders: Iterable[HttpChatClient | None]
) -> HttpChatClient | None:
    for lender in lenders:
        if lender is not None and lender.endpoint == endpoint:
            return lender
    return None


def _extra_body(
    values: Mapping[str, str], slot: str, endpoint: str, lender: HttpChatClient | None
) -> dict[str, object]:
    raw = values.get(f"{slot}_EXTRA_BODY", "").strip()
    if raw:
        parsed = json.loads(raw)
        if not isinstance(parsed, dict):
            raise ValueError(f"{slot}_EXTRA_BODY must be a JSON object")
        return parsed
    if lender is not None:
        return dict(lender.extra_body)
    return dict(DASHSCOPE_OPTIONS) if _is_dashscope(endpoint) else {}


def _client(
    values: Mapping[str, str],
    slot: str,
    *,
    endpoint: str,
    model: str,
    timeout: float,
    lenders: Iterable[HttpChatClient | None] = (),
) -> HttpChatClient:
    lender = _same_endpoint(endpoint, lenders)
    key_name = f"{slot}_API_KEY"
    api_key: str | None = None
    headers: dict[str, str] | None = None
    if key_name in values:
        api_key = values[key_name].strip() or None
    elif lender is not None:
        headers = {k: v for k, v in lender.headers.items() if k != "Content-Type"}
    return HttpChatClient(
        endpoint=endpoint,
        model=model,
        api_key=api_key,
        headers=headers,
        extra_body=_extra_body(values, slot, endpoint, lender),
        timeout=timeout,
    )


def resolve_baseline_model(
    provider: str,
    *,
    model: str | None = None,
    environ: Mapping[str, str] | None = None,
) -> str:
    """Resolve the baseline model the same way for live and stateless construction."""

    values = _environ(environ)
    return (
        (model or "").strip()
        or values.get("DIRECTOR_BASELINE_MODEL", "").strip()
        or (DEFAULT_GEMINI_BASELINE_MODEL if provider == "gemini" else "")
        or _slot(values, RECAP, "MODEL", DEFAULT_RECAP_MODEL)
    )


def recap_chat_client(
    *,
    external: ResolvedModelEndpoint | None = None,
    model: str | None = None,
    timeout: float = 60.0,
    environ: Mapping[str, str] | None = None,
) -> HttpChatClient:
    """The Recap text client: a per-session endpoint, or the managed slot."""

    if external is not None:
        return HttpChatClient(
            endpoint=external.endpoint,
            model=model or external.model,
            headers=external.headers,
            timeout=external.timeout_seconds,
        )
    values = _environ(environ)
    return _client(
        values,
        RECAP,
        endpoint=_slot(values, RECAP, "ENDPOINT", DEFAULT_RECAP_ENDPOINT),
        model=model or _slot(values, RECAP, "MODEL", DEFAULT_RECAP_MODEL),
        timeout=timeout,
    )


def vision_chat_client(
    *,
    lenders: Iterable[HttpChatClient | None] | None = None,
    environ: Mapping[str, str] | None = None,
) -> HttpChatClient:
    """The image-capable client used to analyze reference images."""

    values = _environ(environ)
    if lenders is None:
        lenders = (recap_chat_client(environ=values),)
    return _client(
        values,
        VISION,
        endpoint=_slot(values, VISION, "ENDPOINT", DEFAULT_RECAP_ENDPOINT),
        model=_slot(values, VISION, "MODEL", DEFAULT_RECAP_MODEL),
        timeout=float(_slot(values, VISION, "TIMEOUT_S", "15")),
        lenders=lenders,
    )


def auxiliary_chat_client(
    slot: str,
    *,
    follow: HttpChatClient,
    timeout: float,
    lenders: Iterable[HttpChatClient | None] = (),
    environ: Mapping[str, str] | None = None,
) -> HttpChatClient:
    """A small text client that follows ``follow`` unless its slot overrides it."""

    values = _environ(environ)
    return _client(
        values,
        slot,
        endpoint=_slot(values, slot, "ENDPOINT", follow.endpoint),
        model=_slot(values, slot, "MODEL", follow.model),
        timeout=float(_slot(values, slot, "TIMEOUT_S", str(timeout))),
        lenders=(*lenders, follow),
    )
