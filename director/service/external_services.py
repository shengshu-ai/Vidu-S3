"""App-layer wiring for package-owned external-service security policy."""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass

from director.recap import (
    authorization_headers,
    endpoint_policy_from_env,
    parse_secret_reference_map,
    resolve_external_credential,
    validate_outbound_endpoint,
)

from .api_contract import ExternalModelEndpoint, ExternalViduEndpoint


@dataclass(frozen=True)
class ResolvedModelEndpoint:
    protocol: str
    endpoint: str
    model: str
    headers: dict[str, str]
    api_key: str | None
    timeout_seconds: float


@dataclass(frozen=True)
class ResolvedViduEndpoint:
    endpoint: str
    headers: dict[str, str]
    connect_timeout_seconds: float
    reference_controls: str


def inline_external_credentials_enabled(
    environ: Mapping[str, str] | None = None,
) -> bool:
    values = os.environ if environ is None else environ
    return str(values.get("DIRECTOR_ALLOW_INLINE_MODEL_CREDENTIALS") or "").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }


def resolve_model_endpoint(
    service: ExternalModelEndpoint,
    *,
    environ: Mapping[str, str] | None = None,
) -> ResolvedModelEndpoint:
    values = os.environ if environ is None else environ
    endpoint = validate_outbound_endpoint(
        service.endpoint,
        policy=endpoint_policy_from_env(values),
    )
    credential = _resolve_credential(service, values)
    if service.auth_type == "gemini-query":
        headers = {}
        api_key = credential
    else:
        headers = authorization_headers(credential, service.auth_type)
        api_key = None
    return ResolvedModelEndpoint(
        protocol=service.protocol,
        endpoint=endpoint,
        model=service.model,
        headers=headers,
        api_key=api_key,
        timeout_seconds=service.timeout_seconds,
    )


def resolve_vidu_endpoint(
    service: ExternalViduEndpoint,
    *,
    environ: Mapping[str, str] | None = None,
) -> ResolvedViduEndpoint:
    values = os.environ if environ is None else environ
    endpoint = validate_outbound_endpoint(
        service.endpoint,
        websocket=True,
        policy=endpoint_policy_from_env(values),
    )
    credential = _resolve_credential(service, values)
    return ResolvedViduEndpoint(
        endpoint=endpoint,
        headers=authorization_headers(credential, service.auth_type),
        connect_timeout_seconds=service.connect_timeout_seconds,
        reference_controls=service.reference_controls,
    )


def resolve_vidu_url(
    endpoint: str,
    *,
    environ: Mapping[str, str] | None = None,
) -> str:
    values = os.environ if environ is None else environ
    return validate_outbound_endpoint(
        endpoint,
        websocket=True,
        policy=endpoint_policy_from_env(values),
    )


def _resolve_credential(
    service: ExternalModelEndpoint | ExternalViduEndpoint,
    environ: Mapping[str, str],
) -> str | None:
    inline = service.api_key.get_secret_value() if service.api_key is not None else None
    references = parse_secret_reference_map(environ.get("DIRECTOR_EXTERNAL_SECRET_REFS"))
    return resolve_external_credential(
        api_key=inline,
        secret_ref=service.secret_ref,
        allow_inline=inline_external_credentials_enabled(environ),
        reference_map=references,
        environ=environ,
    )


__all__ = [
    "ResolvedModelEndpoint",
    "ResolvedViduEndpoint",
    "inline_external_credentials_enabled",
    "resolve_vidu_url",
    "resolve_model_endpoint",
    "resolve_vidu_endpoint",
]
