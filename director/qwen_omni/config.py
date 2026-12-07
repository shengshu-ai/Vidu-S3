from __future__ import annotations

from dataclasses import dataclass
from typing import Literal
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit


Region = Literal["cn", "intl"]
VadType = Literal["auto", "server_vad", "semantic_vad"]

DEFAULT_MODEL = "qwen3.8-omni-flash-realtime"

REGION_URLS: dict[str, str] = {
    "cn": "wss://dashscope.aliyuncs.com/api-ws/v1/realtime",
    "intl": "wss://dashscope-intl.aliyuncs.com/api-ws/v1/realtime",
}

VOICE_SUBSTITUTIONS: dict[str, dict[str, str]] = {
    "qwen3.8-omni-flash-realtime": {
        "Harvey": "Theo Calm",
        "Ethan": "Raymond",
        "Sunnybobi": "Serena",
    },
}


def resolve_voice(model: str, voice: str) -> str:
    """The voice to send for this model, substituting any it cannot synthesise."""

    return VOICE_SUBSTITUTIONS.get(model, {}).get(voice, voice)


LANGUAGE_NAMES: dict[str, str] = {
    "zh": "Chinese",
    "en": "English",
    "ja": "Japanese",
    "ko": "Korean",
    "yue": "Cantonese",
    "de": "German",
    "fr": "French",
    "ru": "Russian",
    "it": "Italian",
    "es": "Spanish",
}


@dataclass(frozen=True)
class QwenOmniConfig:
    api_key: str
    model: str = DEFAULT_MODEL
    region: Region = "cn"
    voice: str = "Tina"
    asr_language: str = "auto"
    response_language: str = "auto"
    instructions: str = ""
    policy_text: str = ""
    vad_silence_ms: int = 800
    vad_type: VadType = "auto"
    disable_data_inspection: bool = True
    response_context_mode: Literal["response-instructions", "conversation-item"] = (
        "response-instructions"
    )
    asr_model: str = "qwen3-asr-flash-realtime"
    endpoint: str = ""

    def __post_init__(self) -> None:
        if not self.api_key.strip():
            raise ValueError("api_key cannot be empty")
        if not self.model.strip():
            raise ValueError("model cannot be empty")
        if self.region not in REGION_URLS:
            raise ValueError(f"unsupported region: {self.region!r}")
        if not self.voice.strip():
            raise ValueError("voice cannot be empty")
        if not self.asr_model.strip():
            raise ValueError("asr_model cannot be empty")
        if self.vad_silence_ms < 0:
            raise ValueError("vad_silence_ms cannot be negative")
        if self.vad_type not in {"auto", "server_vad", "semantic_vad"}:
            raise ValueError(f"unsupported vad_type: {self.vad_type!r}")
        if self.response_context_mode not in {"response-instructions", "conversation-item"}:
            raise ValueError(f"unsupported response_context_mode: {self.response_context_mode!r}")
        if self.endpoint.strip() and urlsplit(self.endpoint).scheme not in {"ws", "wss"}:
            raise ValueError("endpoint must be a ws:// or wss:// URL")

    @property
    def websocket_url(self) -> str:
        base = self.endpoint.strip() or REGION_URLS[self.region]
        parts = urlsplit(base)
        query = [
            (key, value)
            for key, value in parse_qsl(parts.query, keep_blank_values=True)
            if key != "model"
        ]
        query.append(("model", self.model))
        return urlunsplit(
            (parts.scheme, parts.netloc, parts.path, urlencode(query), parts.fragment)
        )
