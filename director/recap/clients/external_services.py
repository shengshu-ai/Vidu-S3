"""Security primitives for customer-owned model and media services."""

from __future__ import annotations

import ipaddress
import json
import os
import socket
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any
from urllib.parse import parse_qsl, urlsplit, urlunsplit
from urllib.request import HTTPRedirectHandler


class ExternalServiceConfigurationError(ValueError):
    """An external endpoint or credential violates the outbound policy."""


class RejectRedirectHandler(HTTPRedirectHandler):
    """Turn redirects into HTTP errors so credentials never cross hosts."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


@dataclass(frozen=True)
class OutboundEndpointPolicy:
    """Server-owned policy for customer-supplied outbound endpoints."""

    allow_public: bool = True
    allowed_hosts: tuple[str, ...] = ()
    allow_insecure_http: bool = False


def parse_allowed_hosts(value: str | None) -> tuple[str, ...]:
    if not value:
        return ()
    hosts = tuple(item.strip().lower().rstrip(".") for item in value.split(",") if item.strip())
    for host in hosts:
        candidate = host[2:] if host.startswith("*.") else host
        if not candidate or "/" in candidate or "://" in candidate:
            raise ExternalServiceConfigurationError(
                "external endpoint allowlist entries must be hostnames or '*.domain' suffixes"
            )
    return hosts


def endpoint_policy_from_env(environ: Mapping[str, str] | None = None) -> OutboundEndpointPolicy:
    values = os.environ if environ is None else environ
    return OutboundEndpointPolicy(
        allow_public=_as_bool(values.get("DIRECTOR_EXTERNAL_ENDPOINT_ALLOW_PUBLIC"), default=True),
        allowed_hosts=parse_allowed_hosts(values.get("DIRECTOR_EXTERNAL_ENDPOINT_ALLOWLIST")),
        allow_insecure_http=_as_bool(
            values.get("DIRECTOR_EXTERNAL_ENDPOINT_ALLOW_INSECURE"),
            default=False,
        ),
    )


def validate_outbound_endpoint(
    value: str,
    *,
    websocket: bool = False,
    policy: OutboundEndpointPolicy | None = None,
    resolver: Callable[..., Sequence[tuple[Any, ...]]] = socket.getaddrinfo,
) -> str:
    """Validate and normalize an HTTP(S) or WS(S) URL, requiring an explicit hostname allowlist match
    for non-public or metadata destinations."""

    endpoint = str(value or "").strip()
    if not endpoint:
        raise ExternalServiceConfigurationError("external endpoint cannot be empty")
    parsed = urlsplit(endpoint)
    secure_scheme = "wss" if websocket else "https"
    insecure_scheme = "ws" if websocket else "http"
    policy = policy or OutboundEndpointPolicy()
    allowed_schemes = {secure_scheme}
    if policy.allow_insecure_http:
        allowed_schemes.add(insecure_scheme)
    if parsed.scheme.lower() not in allowed_schemes:
        expected = secure_scheme
        if policy.allow_insecure_http:
            expected += f" (or {insecure_scheme} in explicitly enabled development mode)"
        raise ExternalServiceConfigurationError(f"external endpoint must use {expected}")
    if not parsed.hostname:
        raise ExternalServiceConfigurationError("external endpoint must include a hostname")
    if parsed.username or parsed.password:
        raise ExternalServiceConfigurationError(
            "external endpoint cannot embed credentials in the URL"
        )
    if parsed.fragment:
        raise ExternalServiceConfigurationError("external endpoint cannot include a fragment")
    sensitive_query_names = {
        "access_token",
        "api-key",
        "api_key",
        "key",
        "signature",
        "token",
    }
    if any(
        name.lower() in sensitive_query_names
        for name, _value in parse_qsl(parsed.query, keep_blank_values=True)
    ):
        raise ExternalServiceConfigurationError(
            "external endpoint cannot embed credentials in query parameters"
        )

    hostname = parsed.hostname.lower().rstrip(".")
    try:
        port = parsed.port
    except ValueError as exc:
        raise ExternalServiceConfigurationError("external endpoint has an invalid port") from exc
    if hostname in {
        "metadata.google.internal",
        "metadata.google.internal.",
    }:
        raise ExternalServiceConfigurationError("cloud metadata endpoints are never allowed")
    try:
        literal_address = ipaddress.ip_address(hostname)
    except ValueError:
        literal_address = None
    if literal_address is not None and _is_metadata_address(literal_address):
        raise ExternalServiceConfigurationError("cloud metadata endpoints are never allowed")
    allowlisted = _host_matches_allowlist(hostname, policy.allowed_hosts)
    if not allowlisted:
        if not policy.allow_public:
            raise ExternalServiceConfigurationError(
                f"external endpoint host is not allowlisted: {hostname}"
            )
        addresses = _resolve_addresses(hostname, port, resolver)
        if any(not _is_public_address(address) for address in addresses):
            raise ExternalServiceConfigurationError(
                f"external endpoint resolves to a non-public address: {hostname}"
            )

    normalized_netloc = hostname
    if ":" in hostname and not hostname.startswith("["):
        normalized_netloc = f"[{hostname}]"
    if port is not None:
        normalized_netloc = f"{normalized_netloc}:{port}"
    return urlunsplit(
        (
            parsed.scheme.lower(),
            normalized_netloc,
            parsed.path or "/",
            parsed.query,
            "",
        )
    )


def parse_secret_reference_map(value: str | None) -> dict[str, str]:
    """Parse a server-owned ``reference -> environment variable`` mapping."""

    if not value:
        return {}
    try:
        decoded = json.loads(value)
    except json.JSONDecodeError as exc:
        raise ExternalServiceConfigurationError(
            "DIRECTOR_EXTERNAL_SECRET_REFS must be a JSON object"
        ) from exc
    if not isinstance(decoded, dict):
        raise ExternalServiceConfigurationError("DIRECTOR_EXTERNAL_SECRET_REFS must be a JSON object")
    result: dict[str, str] = {}
    for reference, environment_name in decoded.items():
        if not isinstance(reference, str) or not reference.strip():
            raise ExternalServiceConfigurationError("secret references must be non-empty strings")
        if not isinstance(environment_name, str) or not environment_name.strip():
            raise ExternalServiceConfigurationError(
                "secret reference targets must be environment variable names"
            )
        result[reference.strip()] = environment_name.strip()
    return result


def resolve_external_credential(
    *,
    api_key: str | None,
    secret_ref: str | None,
    allow_inline: bool,
    reference_map: Mapping[str, str] | None = None,
    environ: Mapping[str, str] | None = None,
) -> str | None:
    """Resolve one ephemeral credential without exposing arbitrary server env."""

    inline = (api_key or "").strip()
    reference = (secret_ref or "").strip()
    if inline and reference:
        raise ExternalServiceConfigurationError(
            "external service accepts either api_key or secret_ref, not both"
        )
    if inline:
        if not allow_inline:
            raise ExternalServiceConfigurationError(
                "inline external API keys are disabled on this deployment"
            )
        return inline
    if not reference:
        return None
    references = reference_map or {}
    environment_name = references.get(reference)
    if not environment_name:
        raise ExternalServiceConfigurationError(f"unknown external secret_ref: {reference}")
    values = os.environ if environ is None else environ
    credential = str(values.get(environment_name) or "").strip()
    if not credential:
        raise ExternalServiceConfigurationError(
            f"external secret_ref is configured but unavailable: {reference}"
        )
    return credential


def authorization_headers(api_key: str | None, auth_type: str) -> dict[str, str]:
    if not api_key:
        return {}
    if auth_type == "bearer":
        return {"Authorization": f"Bearer {api_key}"}
    if auth_type == "x-api-key":
        return {"X-API-Key": api_key}
    if auth_type == "none":
        return {}
    raise ExternalServiceConfigurationError(f"unsupported external auth_type: {auth_type}")


def redact_secrets(value: Any) -> Any:
    """Recursively redact API-key-shaped values before logs or responses."""

    if isinstance(value, Mapping):
        return {
            str(key): (
                "[REDACTED]"
                if str(key).lower() in {"api_key", "authorization", "x-api-key"}
                and item is not None
                and item != ""
                else redact_secrets(item)
            )
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [redact_secrets(item) for item in value]
    if isinstance(value, tuple):
        return tuple(redact_secrets(item) for item in value)
    get_secret_value = getattr(value, "get_secret_value", None)
    if callable(get_secret_value):
        return "[REDACTED]" if get_secret_value() else ""
    return value


def _as_bool(value: str | None, *, default: bool) -> bool:
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _host_matches_allowlist(hostname: str, allowed_hosts: tuple[str, ...]) -> bool:
    for item in allowed_hosts:
        if item.startswith("*."):
            suffix = item[1:]
            if hostname.endswith(suffix) and hostname != suffix[1:]:
                return True
        elif hostname == item:
            return True
    return False


def _resolve_addresses(
    hostname: str,
    port: int | None,
    resolver: Callable[..., Sequence[tuple[Any, ...]]],
) -> tuple[ipaddress.IPv4Address | ipaddress.IPv6Address, ...]:
    try:
        literal = ipaddress.ip_address(hostname)
    except ValueError:
        try:
            records = resolver(hostname, port or 443, type=socket.SOCK_STREAM)
        except OSError as exc:
            raise ExternalServiceConfigurationError(
                f"external endpoint hostname cannot be resolved: {hostname}"
            ) from exc
    else:
        return (literal,)
    addresses = {
        ipaddress.ip_address(str(record[4][0]))
        for record in records
        if len(record) >= 5 and record[4]
    }
    if not addresses:
        raise ExternalServiceConfigurationError(
            f"external endpoint hostname resolved to no addresses: {hostname}"
        )
    return tuple(sorted(addresses, key=str))


def _is_public_address(address: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    return address.is_global and not _is_metadata_address(address)


def _is_metadata_address(address: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    metadata = {
        ipaddress.ip_address("169.254.169.254"),
        ipaddress.ip_address("100.100.100.200"),
    }
    return address in metadata


__all__ = [
    "ExternalServiceConfigurationError",
    "OutboundEndpointPolicy",
    "RejectRedirectHandler",
    "authorization_headers",
    "endpoint_policy_from_env",
    "parse_allowed_hosts",
    "parse_secret_reference_map",
    "redact_secrets",
    "resolve_external_credential",
    "validate_outbound_endpoint",
]
