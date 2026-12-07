from __future__ import annotations

import asyncio
import hashlib
import hmac
import json
import logging
import secrets
import sqlite3
import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from string import Formatter
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

import httpx
import yaml

log = logging.getLogger(__name__)
METHODS = {"MD5": "md5", "SHA1": "sha1", "SHA256": "sha256"}


def signature(params: dict[str, str], secret_key: str, method: str = "MD5") -> str:
    content = "".join(key + str(params[key]) for key in sorted(params) if key != "signature")
    return hashlib.new(METHODS[method], (content + secret_key).encode("utf-8")).hexdigest()


def _origin(value: str, name: str) -> str:
    parts = urlsplit(value)
    schemes = ("http", "https", "rtmp", "rtmps") if name == "public_base_url" else ("http", "https")
    if parts.scheme not in schemes or not parts.hostname or parts.username or parts.password or parts.query or parts.fragment:
        raise ValueError(f"{name} must be a supported URL without credentials, query or fragment")
    if parts.scheme in ("rtmp", "rtmps") and parts.path.rstrip("/") not in ("", "/live"):
        raise ValueError("public_base_url RTMP application must be /live")
    return value.rstrip("/")


def _cdn_base(value: str, name: str) -> str:
    if "://" not in value:
        value = "rtmp://" + value
    parts = urlsplit(value)
    schemes = ("rtmp", "rtmps") if name == "rtmp_push_url" else ("rtmp", "rtmps", "http", "https")
    if parts.scheme not in schemes or not parts.hostname or parts.username or parts.password or parts.fragment:
        raise ValueError(f"{name} must be a supported CDN endpoint")
    if len(parts.path.strip("/").split("/")) > 1:
        raise ValueError(f"{name} must contain only the host and optional application path")
    return value.rstrip("/")


@dataclass(frozen=True)
class YidunSettings:
    secret_id: str = field(default="", repr=False)
    secret_key: str = field(default="", repr=False)
    public_base_url: str = ""
    public_video_prefix: str = "/video"
    callback_path: str = "/moderation/yidun/callback"
    callback_url: str = ""
    api_base_url: str = "https://as.dun.163.com"
    signature_method: str = "MD5"
    detect_type: int = 0
    sc_frequency: float = 1.0
    request_timeout_s: float = 3.0
    stop_on_reject: bool = True
    stop_on_suspect: bool = True
    state_path: str = "outputs/yidun/state.sqlite3"
    rtmp_push_url: str = field(default="", repr=False)
    rtmp_push_key: str = field(default="", repr=False)
    rtmp_pull_url: str = field(default="", repr=False)
    rtmp_pull_key: str = field(default="", repr=False)
    rtmp_app: str = "live"
    rtmp_auth_scheme: str = ""
    rtmp_auth_template: str = field(default="", repr=False)
    rtmp_auth_time_basis: str = "expires"
    rtmp_auth_time_format: str = "hex"
    rtmp_auth_time_param: str = ""
    rtmp_auth_sign_param: str = ""
    rtmp_auth_ttl_s: int = 86400

    @property
    def enabled(self) -> bool:
        return bool(self.secret_id and self.secret_key)

    @property
    def remote_enabled(self) -> bool:
        return self.enabled and bool(self.public_base_url or self.rtmp_pull_url)

    @property
    def cdn_enabled(self) -> bool:
        return bool(self.rtmp_push_url and self.rtmp_pull_url)

    def cdn_url(self, base: str, key: str, stream_id: str, *, now: int | None = None) -> str:
        parts = urlsplit(base)
        path = (parts.path.rstrip("/") or "/" + self.rtmp_app) + "/" + stream_id
        if parts.scheme in ("http", "https"):
            path += ".flv"
        query = dict(parse_qsl(parts.query, keep_blank_values=True))
        if key and self.rtmp_auth_scheme != "none":
            if self.rtmp_auth_scheme != "custom":
                raise ValueError("CDN keys require rtmp_auth_scheme=custom and the CDN signing rules")
            if not all((self.rtmp_auth_template, self.rtmp_auth_time_param, self.rtmp_auth_sign_param)):
                raise ValueError("Set rtmp_auth_template, rtmp_auth_time_param and rtmp_auth_sign_param for CDN signing")
            fields = Formatter().parse(self.rtmp_auth_template)
            if any(name not in {"key", "path", "time", "stream_id", "app"} or spec or conversion
                   for _, name, spec, conversion in fields if name is not None):
                raise ValueError("unsupported CDN signing template field")
            seconds = int(time.time()) if now is None else now
            if self.rtmp_auth_time_basis == "expires":
                seconds += self.rtmp_auth_ttl_s
            time_format = {"hex": "x", "hex_upper": "X", "decimal": "d"}[self.rtmp_auth_time_format]
            timestamp = format(seconds, time_format)
            content = self.rtmp_auth_template.format(
                key=key, path=path, time=timestamp, stream_id=stream_id, app=path.split("/")[1],
            )
            query[self.rtmp_auth_time_param] = timestamp
            query[self.rtmp_auth_sign_param] = hashlib.md5(content.encode()).hexdigest()
        return urlunsplit((parts.scheme, parts.netloc, path, urlencode(query), ""))

    def cdn_push_url(self, stream_id: str) -> str:
        return self.cdn_url(self.rtmp_push_url, self.rtmp_push_key, stream_id)

    @property
    def rtmp_public(self) -> bool:
        return urlsplit(self.public_base_url).scheme in ("rtmp", "rtmps")

    def stream_url(self, stream_id: str, token: str) -> str:
        if self.cdn_enabled:
            return self.cdn_url(self.rtmp_pull_url, self.rtmp_pull_key, stream_id)
        if self.rtmp_public:
            base = self.public_base_url
            if not urlsplit(base).path.strip("/"):
                base += "/live"
            return f"{base}/{stream_id}?token={token}"
        return self.public_url(f"/moderation/streams/{stream_id}.flv?token={token}")

    def public_url(self, path: str) -> str:
        if not self.public_base_url:
            raise ValueError("YiDun moderation needs public_base_url: set the public address of this deployment")
        return self.public_base_url + self.public_video_prefix + path

    @property
    def result_url(self) -> str:
        if self.callback_url:
            return self.callback_url
        return "" if self.cdn_enabled or self.rtmp_public or not self.public_base_url else self.public_url(self.callback_path)

    @classmethod
    def load(cls, path: Path) -> YidunSettings:
        if not path.exists():
            return cls()
        raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        if not isinstance(raw, dict):
            raise ValueError("YiDun configuration must be a mapping")
        enabled = raw.pop("enabled", True)
        if not isinstance(enabled, bool):
            raise ValueError("YiDun enabled must be true or false")
        if not enabled:
            return cls()
        unknown = raw.keys() - cls.__dataclass_fields__.keys()
        if unknown:
            raise ValueError("unknown YiDun configuration fields: " + ", ".join(sorted(unknown)))
        for name in ("secret_id", "secret_key", "rtmp_push_key", "rtmp_pull_key"):
            value = raw.get(name, "")
            if value is None:
                value = ""
            if not isinstance(value, str):
                raise ValueError(f"{name} must be a string")
            raw[name] = value.strip()
        # A missing or empty credential disables moderation without requiring other settings.
        if not raw["secret_id"] or not raw["secret_key"]:
            return cls()
        settings = cls(**raw)
        if bool(settings.rtmp_push_url) != bool(settings.rtmp_pull_url):
            raise ValueError("rtmp_push_url and rtmp_pull_url must be configured together")
        for name in ("rtmp_push_url", "rtmp_pull_url"):
            if getattr(settings, name):
                settings = replace(settings, **{name: _cdn_base(getattr(settings, name), name)})
        if settings.rtmp_auth_scheme not in ("", "none", "custom"):
            raise ValueError("rtmp_auth_scheme must be empty, none or custom")
        if settings.rtmp_auth_time_basis not in ("expires", "current"):
            raise ValueError("rtmp_auth_time_basis must be expires or current")
        if settings.rtmp_auth_time_format not in ("hex", "hex_upper", "decimal"):
            raise ValueError("rtmp_auth_time_format must be hex, hex_upper or decimal")
        if not isinstance(settings.rtmp_auth_ttl_s, int) or not 60 <= settings.rtmp_auth_ttl_s <= 604800:
            raise ValueError("rtmp_auth_ttl_s must be between 60 and 604800 seconds")
        if not settings.rtmp_app or "/" in settings.rtmp_app or "?" in settings.rtmp_app:
            raise ValueError("rtmp_app must be an application name")
        if settings.signature_method not in METHODS:
            raise ValueError("signature_method must be MD5, SHA1 or SHA256")
        if settings.detect_type not in (0, 1, 2):
            raise ValueError("detect_type must be 0, 1 or 2")
        if not 0.5 <= float(settings.sc_frequency) <= 600:
            raise ValueError("sc_frequency must be between 0.5 and 600 seconds")
        if not 0 < float(settings.request_timeout_s) <= 30:
            raise ValueError("request_timeout_s must be between 0 and 30 seconds")
        for name in ("stop_on_reject", "stop_on_suspect"):
            if not isinstance(getattr(settings, name), bool):
                raise ValueError(f"{name} must be true or false")
        for name in ("api_base_url", "public_base_url", "callback_url"):
            value = getattr(settings, name)
            if value:
                settings = replace(settings, **{name: _origin(value, name)})
        if settings.callback_path != "/moderation/yidun/callback":
            raise ValueError("callback_path must be /moderation/yidun/callback")
        if settings.public_video_prefix not in ("", "/video"):
            raise ValueError("public_video_prefix must be empty or /video")
        if settings.cdn_enabled:
            try:
                settings.cdn_push_url("config-check")
                settings.stream_url("config-check", "")
            except ValueError as exc:
                raise ValueError(f"{path}: {exc}") from None
        return settings


class YidunError(RuntimeError):
    pass


class YidunClient:
    def __init__(self, settings: YidunSettings, *, transport=None) -> None:
        self.settings = settings
        self.http = httpx.AsyncClient(timeout=settings.request_timeout_s, transport=transport)

    async def post(self, path: str, fields: dict[str, str]) -> dict:
        params = {key: str(value) for key, value in fields.items()}
        params.update(secretId=self.settings.secret_id, timestamp=str(int(time.time() * 1000)),
                      nonce=str(secrets.randbelow(2**31)), signatureMethod=self.settings.signature_method)
        params["signature"] = signature(params, self.settings.secret_key, self.settings.signature_method)
        try:
            response = await self.http.post(self.settings.api_base_url.rstrip("/") + path, data=params)
            response.raise_for_status()
            data = response.json()
        except (httpx.HTTPError, ValueError):
            # Exceptions can contain complete URLs or request data; keep them out of logs/UI.
            raise YidunError("YiDun request failed") from None
        if not isinstance(data, dict):
            raise YidunError("YiDun returned an invalid response")
        return data

    async def submit(self, stream_id: str, url: str) -> str:
        fields = {
            "version": "v3.1", "url": url, "dataId": stream_id, "uniqueKey": stream_id,
            "callback": stream_id,
            "detectType": str(self.settings.detect_type),
            "scFrequency": str(self.settings.sc_frequency),
        }
        if self.settings.result_url:
            fields["callbackUrl"] = self.settings.result_url
        for attempt in range(3):
            try:
                data = await self.post("/v3/livewallsolution/check", fields)
            except YidunError:
                if attempt == 2:
                    raise
                await asyncio.sleep(0.5 * (attempt + 1))
                continue
            result = data.get("result") or {}
            if data.get("code") == 200 and isinstance(result, dict) and result.get("status") is True and result.get("taskId"):
                return str(result["taskId"])
            # The documented duplicate response puts the original task ID in msg.
            duplicate = str(data.get("msg", ""))
            if data.get("code") == 417 and len(duplicate) == 32 and duplicate.isalnum():
                return duplicate
            code = data.get("code")
            raise YidunError(f"YiDun rejected the moderation task (code={code if isinstance(code, int) else 'unknown'})")
        raise YidunError("YiDun submission failed")

    async def stop(self, task_id: str) -> None:
        data = await self.post("/v1/livewallsolution/feedback", {
            "version": "v1", "realTimeInfoList": json.dumps([{"taskId": task_id, "status": 100}], separators=(",", ":")),
        })
        result = data.get("result")
        if data.get("code") != 200 or not isinstance(result, list) or not any(
            item.get("taskId") == task_id and item.get("result") in (0, 2) for item in result if isinstance(item, dict)
        ):
            raise YidunError("YiDun stop request failed")

    async def results(self) -> list[dict]:
        data = await self.post("/v3/livewallsolution/callback/results", {"version": "v3.1"})
        if data.get("code") != 200 or not isinstance(data.get("result"), list):
            raise YidunError("YiDun result query failed")
        if any(not isinstance(item, dict) or not isinstance(item.get("antispam"), dict) for item in data["result"]):
            raise YidunError("YiDun result query returned invalid data")
        return data["result"]

    def verify_callback(self, params: dict[str, str]) -> dict:
        if params.get("secretId") != self.settings.secret_id:
            raise ValueError("invalid callback identity")
        methods = [params["signatureMethod"]] if params.get("signatureMethod") else ["MD5", self.settings.signature_method]
        if not any(method in METHODS and hmac.compare_digest(
            params.get("signature", ""), signature(params, self.settings.secret_key, method),
        ) for method in methods):
            raise ValueError("invalid callback signature")
        try:
            data = json.loads(params["callbackData"])
        except (KeyError, ValueError):
            raise ValueError("invalid callback data") from None
        if not isinstance(data, dict) or not isinstance(data.get("antispam"), dict):
            raise ValueError("invalid callback data")
        return data

    async def close(self) -> None:
        await self.http.aclose()


class ModerationStore:
    """Persist receipts before acknowledging callbacks and retry unfinished stop requests."""

    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path)
        path.chmod(0o600)
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS tasks (task_id TEXT PRIMARY KEY, stream_id TEXT, stopped INTEGER DEFAULT 0);
            CREATE TABLE IF NOT EXISTS results (digest TEXT PRIMARY KEY, received REAL, data TEXT);
            CREATE INDEX IF NOT EXISTS results_age ON results(received);
            DELETE FROM results WHERE received < strftime('%s','now') - 604800;
        """)
        self.db.commit()

    def task(self, task_id: str, stream_id: str) -> None:
        self.db.execute("INSERT OR IGNORE INTO tasks(task_id,stream_id) VALUES (?,?)", (task_id, stream_id))
        self.db.commit()

    def pending(self) -> list[str]:
        return [row[0] for row in self.db.execute("SELECT task_id FROM tasks WHERE stopped=0")]

    def stopped(self, task_id: str) -> None:
        self.db.execute("UPDATE tasks SET stopped=1 WHERE task_id=?", (task_id,))
        self.db.commit()

    def receipt(self, data: dict) -> bool:
        raw = json.dumps(data, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        cursor = self.db.execute("INSERT OR IGNORE INTO results VALUES (?,?,?)", (hashlib.sha256(raw.encode()).hexdigest(), time.time(), raw))
        inserted = cursor.rowcount > 0
        self.db.execute("DELETE FROM results WHERE received < ?", (time.time() - 604800,))
        self.db.execute("DELETE FROM tasks WHERE stopped=1")
        self.db.commit()
        return inserted

    def close(self) -> None:
        self.db.close()


def should_block(data: dict, settings: YidunSettings) -> str | None:
    antispam = data["antispam"]
    if antispam.get("status") == 3:
        return "moderation_failed"
    review = antispam.get("reviewEvidences") or {}
    if review.get("action") == 3:
        return "moderation_rejected"
    evidence = antispam.get("evidences") or {}
    audio = evidence.get("audio") or {}
    video = (evidence.get("video") or {}).get("evidence") or {}
    suggestions = [audio.get("suggestion"), video.get("suggestion")]
    suggestions.extend(segment.get("suggestion") for segment in audio.get("segments", []) if isinstance(segment, dict))
    if 2 in suggestions and settings.stop_on_reject:
        return "moderation_rejected"
    if 1 in suggestions and settings.stop_on_suspect:
        return "moderation_suspected"
    return None
