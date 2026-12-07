"""Translate YAML configuration into unset service environment variables, expanding `${NAME}` and
`${NAME:-fallback}` while treating empty expansions as unset."""

from __future__ import annotations

import os
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import yaml

DASHSCOPE_HOSTS = ("dashscope.aliyuncs.com", "dashscope-intl.aliyuncs.com")
MODES = ("omni",)
OMNI_PROVIDERS = ("qwen",)
QWEN_REGIONS = ("cn", "intl")
BASELINE_PROVIDERS = ("qwen", "gemini")
VAD_TYPES = ("auto", "server_vad", "semantic_vad")
VIDEO_INPUT_MODES = ("live", "burst")
VIDEO_REFERENCE_CONTROLS = ("none", "append-pop-batch-v1")

_TOP_LEVEL = {
    "mode",
    "keys",
    "recap",
    "vlm",
    "baseline",
    "omni",
    "asr",
    "video",
    "persona",
    "server",
    "env",
}
_VAR = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}")


class ConfigError(ValueError):
    """The config file is unreadable or holds an unknown or invalid value."""


def _expand(value: Any, environ: Mapping[str, str]) -> Any:
    if isinstance(value, str):
        return _VAR.sub(lambda m: environ.get(m.group(1)) or m.group(2) or "", value)
    if isinstance(value, dict):
        return {key: _expand(item, environ) for key, item in value.items()}
    if isinstance(value, list):
        return [_expand(item, environ) for item in value]
    return value


def _section(config: Mapping[str, Any], name: str, allowed: set[str]) -> dict[str, Any]:
    raw = config.get(name) or {}
    if not isinstance(raw, dict):
        raise ConfigError(f"{name}: expected a mapping")
    unknown = sorted(set(raw) - allowed)
    if unknown:
        raise ConfigError(f"{name}: unknown field(s) {unknown}; allowed: {sorted(allowed)}")
    return raw


def _text(value: Any) -> str:
    return "" if value is None else str(value).strip()


def _is_dashscope(endpoint: str) -> bool:
    try:
        return urlsplit(endpoint).hostname in DASHSCOPE_HOSTS
    except ValueError:
        return False


def load_config(path: str | os.PathLike[str], environ: Mapping[str, str] | None = None) -> dict:
    """Parse the YAML file and expand ``${ENV}`` references."""

    environ = os.environ if environ is None else environ
    try:
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    except OSError as exc:
        raise ConfigError(f"cannot read {path}: {exc}") from exc
    except yaml.YAMLError as exc:
        raise ConfigError(f"{path} is not valid YAML: {exc}") from exc
    if not isinstance(raw, dict):
        raise ConfigError(f"{path}: the top level must be a mapping")
    unknown = sorted(set(raw) - _TOP_LEVEL)
    if unknown:
        raise ConfigError(f"unknown top-level field(s) {unknown}; allowed: {sorted(_TOP_LEVEL)}")
    return _expand(raw, environ)


def env_from_config(config: Mapping[str, Any]) -> dict[str, str]:
    """Translate a loaded config into environment variables (empty values dropped)."""

    out: dict[str, str] = {}

    def put(name: str, value: Any) -> None:
        text = _text(value)
        if text:
            out[name] = text

    mode = _text(config.get("mode")) or "omni"
    if mode not in MODES:
        raise ConfigError(f"mode must be one of {list(MODES)}, got {mode!r}")

    keys = _section(config, "keys", {"dashscope", "gemini"})
    dashscope = _text(keys.get("dashscope"))
    put("DASHSCOPE_API_KEY", dashscope)
    put("GEMINI_API_KEY", keys.get("gemini"))

    def key_for(section: Mapping[str, Any], endpoint: str) -> str:
        """An explicit section key wins; a DashScope endpoint inherits keys.dashscope."""

        explicit = _text(section.get("api_key"))
        if explicit:
            return explicit
        return dashscope if (not endpoint or _is_dashscope(endpoint)) else ""

    recap = _section(
        config,
        "recap",
        {
            "endpoint",
            "model",
            "api_key",
            "stage_timeout_s",
        },
    )
    recap_endpoint = _text(recap.get("endpoint"))
    put("DIRECTOR_RECAP_ENDPOINT", recap_endpoint)
    put("DIRECTOR_RECAP_MODEL", recap.get("model"))
    put("DIRECTOR_RECAP_API_KEY", key_for(recap, recap_endpoint))
    timeout = _text(recap.get("stage_timeout_s"))
    if timeout:
        for stage in ("SUBJECT", "ITEM", "PERFORMANCE", "EMOTION"):
            out[f"DIRECTOR_RECAP_{stage}_TIMEOUT_S"] = timeout

    vlm = _section(config, "vlm", {"endpoint", "model", "api_key"})
    vlm_endpoint = _text(vlm.get("endpoint"))
    put("DIRECTOR_R2V_VLM_ENDPOINT", vlm_endpoint)
    put("DIRECTOR_R2V_VLM_MODEL", vlm.get("model"))
    put("DIRECTOR_R2V_VLM_API_KEY", key_for(vlm, vlm_endpoint))

    baseline = _section(config, "baseline", {"provider", "model", "proxy"})
    provider = _text(baseline.get("provider")) or "qwen"
    if provider not in BASELINE_PROVIDERS:
        raise ConfigError(f"baseline.provider must be one of {list(BASELINE_PROVIDERS)}")
    out["DIRECTOR_BASELINE_PROVIDER"] = "gemini" if provider == "gemini" else "recap"
    put("DIRECTOR_BASELINE_MODEL", baseline.get("model"))
    put("DIRECTOR_BASELINE_PROXY", baseline.get("proxy"))

    omni = _section(config, "omni", {"provider", "model", "voice", "api_key", "region", "endpoint"})
    omni_provider = _text(omni.get("provider")) or "qwen"
    if omni_provider not in OMNI_PROVIDERS:
        raise ConfigError(f"omni.provider must be one of {list(OMNI_PROVIDERS)}")
    out["DIRECTOR_OMNI_PROVIDER"] = omni_provider
    put("DIRECTOR_QWEN_MODEL", omni.get("model"))
    put("DIRECTOR_QWEN_VOICE", omni.get("voice"))
    region = _text(omni.get("region"))
    if region and region not in QWEN_REGIONS:
        raise ConfigError(f"omni.region must be one of {list(QWEN_REGIONS)}")
    put("DIRECTOR_QWEN_REGION", region)
    put("DIRECTOR_QWEN_ENDPOINT", omni.get("endpoint"))
    put("DASHSCOPE_API_KEY", omni.get("api_key"))

    asr = _section(config, "asr", {"model", "language", "vad_type", "vad_silence_ms"})
    vad_type = _text(asr.get("vad_type"))
    if vad_type and vad_type not in VAD_TYPES:
        raise ConfigError(f"asr.vad_type must be one of {list(VAD_TYPES)}")
    silence = _text(asr.get("vad_silence_ms"))
    if silence and not silence.isdigit():
        raise ConfigError("asr.vad_silence_ms must be a non-negative integer")
    put("DIRECTOR_QWEN_ASR_MODEL", asr.get("model"))
    put("DIRECTOR_ASR_LANGUAGE", asr.get("language"))
    put("DIRECTOR_QWEN_ASR_LANGUAGE", asr.get("language"))
    put("DIRECTOR_QWEN_VAD_TYPE", vad_type)
    put("DIRECTOR_QWEN_VAD_SILENCE_MS", silence)

    video = _section(
        config,
        "video",
        {"enabled", "url", "reference_image", "input_mode", "reference_controls", "media_path"},
    )
    for field, allowed in (
        ("input_mode", VIDEO_INPUT_MODES),
        ("reference_controls", VIDEO_REFERENCE_CONTROLS),
    ):
        if _text(video.get(field)) and _text(video.get(field)) not in allowed:
            raise ConfigError(f"video.{field} must be one of {list(allowed)}")
    put("DIRECTOR_VIDU_INPUT_MODE", video.get("input_mode"))
    put("DIRECTOR_VIDU_REFERENCE_CONTROLS", video.get("reference_controls"))
    if video.get("enabled") is not None:
        out["DIRECTOR_VIDU_ENABLED"] = "true" if video["enabled"] else "false"
    put("DIRECTOR_VIDU_REALTIME_URL", video.get("url"))
    put("DIRECTOR_VIDEO_MEDIA_PATH", video.get("media_path"))
    put("DIRECTOR_REF_IMAGE_PATH", video.get("reference_image"))

    persona = _section(config, "persona", {"profile", "baseline_path"})
    put("DIRECTOR_DEFAULT_PERSONA_PROFILE", persona.get("profile"))
    put("DIRECTOR_VISUAL_BASELINE_PATH", persona.get("baseline_path"))

    server = _section(config, "server", {"host", "port", "log_level"})
    put("DIRECTOR_HOST", server.get("host"))
    put("DIRECTOR_PORT", server.get("port"))
    put("DIRECTOR_LOG_LEVEL", server.get("log_level"))

    extra = config.get("env") or {}
    if not isinstance(extra, dict):
        raise ConfigError("env: expected a mapping of NAME: value")
    for name, value in extra.items():
        put(str(name), value)
    return out


def problems(config: Mapping[str, Any], resolved: Mapping[str, str]) -> list[str]:
    """Human-readable problems that would make the first session fail."""

    found: list[str] = []
    if not resolved.get("DASHSCOPE_API_KEY"):
        found.append(
            "keys.dashscope is empty: Qwen listening and the Omni voice model need a DashScope key"
        )
    if resolved.get("DIRECTOR_BASELINE_PROVIDER") == "gemini" and not resolved.get("GEMINI_API_KEY"):
        found.append("baseline.provider is gemini but keys.gemini is empty")
    roles = [
        ("DIRECTOR_RECAP_ENDPOINT", "DIRECTOR_RECAP_API_KEY", "recap", "recap.api_key"),
        ("DIRECTOR_R2V_VLM_ENDPOINT", "DIRECTOR_R2V_VLM_API_KEY", "vlm", "vlm.api_key"),
    ]
    for endpoint_name, key_name, label, key_path in roles:
        endpoint = resolved.get(endpoint_name, "")
        if resolved.get(key_name) or not endpoint:
            continue
        if _is_dashscope(endpoint):
            found.append(f"{label}.endpoint is DashScope but no key is set (keys.dashscope)")
        else:
            found.append(
                f"{label}.endpoint is not DashScope and {key_path} is empty: "
                "requests go out without a key (fine for a keyless self-hosted server)"
            )
    return found


def apply_config_file(
    path: str | os.PathLike[str], environ: dict[str, str] | None = None
) -> tuple[dict[str, str], list[str]]:
    """Load the YAML configuration at `path`, populate any unset environment variables, and return the
    applied variables and validation problems."""

    target = os.environ if environ is None else environ
    config = load_config(path, target)
    resolved = env_from_config(config)
    applied = {name: value for name, value in resolved.items() if name not in target}
    target.update(applied)
    effective = {**resolved, **{name: target[name] for name in target if name in resolved}}
    return applied, problems(config, effective)
