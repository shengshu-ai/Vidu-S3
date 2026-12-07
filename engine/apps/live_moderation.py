"""Share the live YiDun moderation lifecycle across Avatar and Editing."""

from __future__ import annotations

import asyncio
import hmac
import json
import logging
import os
import secrets
import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass, field, replace
from pathlib import Path
from urllib.parse import parse_qsl

from fastapi import HTTPException, Request
from fastapi.responses import StreamingResponse

from ..runtime.cdn_relay import CdnRelay
from ..runtime.flv import FlvStream
from ..runtime.moderation import ModerationStore, YidunClient, YidunSettings, should_block
from ..runtime.rtmp import RtmpServer

ROOT = Path(__file__).resolve().parents[2]
log = logging.getLogger(__name__)


@dataclass(kw_only=True)
class ModeratedStream:
    stop: asyncio.Event = field(default_factory=asyncio.Event)
    task_poll: asyncio.Task | None = None
    closed: bool = False
    stream_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    stream_token: str = field(default_factory=lambda: secrets.token_urlsafe(32), repr=False)
    flv: FlvStream | None = None
    moderation_task_id: str | None = None
    blocked_reason: str | None = None
    cdn_relay: CdnRelay | None = None


class LiveModeration:
    session: ModeratedStream | None

    def _configure_moderation(self, *, has_audio: bool, rtmp_default: bool, yidun_client=None) -> None:
        moderation_path = Path(os.environ.get("ENGINE_MODERATION_CONFIG") or self.cfg.get("moderation", {}).get(
            "config", "configs/engine/yidun.example.yaml",
        ))
        self.yidun = YidunSettings.load(moderation_path if moderation_path.is_absolute() else ROOT / moderation_path)
        if not has_audio:
            self.yidun = replace(self.yidun, detect_type=1)
        self.has_audio = has_audio
        rtmp = self.cfg.get("rtmp", {})
        self.rtmp_enabled = bool(rtmp.get("enabled", rtmp_default)) or self.yidun.rtmp_public
        self.rtmp_server = RtmpServer(self._rtmp_stream, host=rtmp.get("host", "0.0.0.0"), port=int(rtmp.get("port", 1935))) if self.rtmp_enabled else None
        self.flv_enabled = self.rtmp_enabled or self.yidun.enabled or bool(self.cfg.get("http_flv", {}).get("enabled", False))
        if self.flv_enabled:
            for name, expected in (("video_codec", "h264"), ("audio_codec", "aac"), ("audio_sample_rate", 48000)):
                if self.cfg.get("http_flv", {}).get(name, expected) != expected:
                    raise ValueError(f"http_flv.{name} must be {expected}")
        if self.cfg.get("http_flv", {}).get("path_prefix", "/moderation/streams") != "/moderation/streams":
            raise ValueError("http_flv.path_prefix must be /moderation/streams")
        self.yidun_client = yidun_client or (YidunClient(self.yidun) if self.yidun.enabled else None)
        state_path = Path(self.yidun.state_path)
        self.stream_info_path = (state_path if state_path.is_absolute() else ROOT / state_path).with_name("current-stream.json")
        self.moderation_store = ModerationStore(state_path if state_path.is_absolute() else ROOT / state_path) if self.yidun.enabled else None
        self.background_tasks: set[asyncio.Task] = set()
        self.retry_task: asyncio.Task | None = None

    def _add_moderation_routes(self) -> None:
        self.app.add_api_route("/moderation/streams/{stream_id}.flv", self.http_flv, methods=["GET"])
        self.app.add_api_route("/moderation/yidun/callback", self.yidun_callback, methods=["POST"])

    def moderation_status(self) -> dict:
        mode = "remote" if self.yidun.remote_enabled else "local_only" if self.flv_enabled else "disabled"
        return {"moderation_enabled": self.yidun.remote_enabled, "moderation_mode": mode}

    def _open_moderated_stream(self, session: ModeratedStream) -> None:
        if self.flv_enabled:
            session.flv = FlvStream(has_audio=self.has_audio)
        if self.rtmp_server is not None:
            self.stream_info_path.parent.mkdir(parents=True, exist_ok=True)
            local_url = f"rtmp://127.0.0.1:{self.rtmp_server.port}/live/{session.stream_id}?token={session.stream_token}"
            pending = self.stream_info_path.with_suffix(".tmp")
            pending.write_text(json.dumps({"rtmp_url": local_url, "remote_moderation": self.yidun.remote_enabled}))
            pending.chmod(0o600)
            pending.replace(self.stream_info_path)
        if self.yidun.remote_enabled:
            self._spawn(self._submit_moderation(session))

    async def _close_moderated_stream(self, session: ModeratedStream) -> None:
        session.closed = True
        session.stop.set()
        if session.flv is not None:
            session.flv.close()
        if session.cdn_relay is not None:
            await session.cdn_relay.close()
        if session.task_poll is not None:
            session.task_poll.cancel()
            await asyncio.gather(session.task_poll, return_exceptions=True)
        if self.rtmp_server is not None and self.stream_info_path.exists():
            try:
                if session.stream_id in self.stream_info_path.read_text():
                    self.stream_info_path.unlink()
            except OSError:
                pass
        if session.moderation_task_id is not None:
            self._spawn(self._stop_task(session.moderation_task_id))

    @asynccontextmanager
    async def moderation_lifespan(self, _app):
        try:
            if self.rtmp_server is not None:
                await self.rtmp_server.start()
            if self.yidun.enabled:
                self.retry_task = asyncio.create_task(self._retry_stops())
            yield
        finally:
            if self.retry_task is not None:
                self.retry_task.cancel()
                await asyncio.gather(self.retry_task, return_exceptions=True)
            if self.rtmp_server is not None:
                await self.rtmp_server.close()
            while self.background_tasks:
                await asyncio.gather(*tuple(self.background_tasks), return_exceptions=True)
            if self.yidun_client is not None:
                await self.yidun_client.close()
            if self.moderation_store is not None:
                self.moderation_store.close()

    def _spawn(self, coroutine) -> asyncio.Task:
        task = asyncio.create_task(coroutine)
        self.background_tasks.add(task)
        def done(completed):
            self.background_tasks.discard(completed)
            if not completed.cancelled() and completed.exception() is not None:
                log.error("moderation background operation failed")
        task.add_done_callback(done)
        return task

    def _rtmp_stream(self, app: str, name: str):
        stream_id, _, query = name.partition("?")
        pairs = parse_qsl(query, keep_blank_values=True, max_num_fields=20)
        token = dict(pairs).get("token", "")
        active = self.session
        if app != "live" or active is None or active.closed or active.blocked_reason or active.stream_id != stream_id:
            return None
        if len(dict(pairs)) != len(pairs) or not hmac.compare_digest(token.encode(), active.stream_token.encode()):
            return None
        return active.flv

    async def _stop_task(self, task_id: str) -> None:
        try:
            await self.yidun_client.stop(task_id)
            self.moderation_store.stopped(task_id)
        except Exception:
            log.warning("YiDun task stop pending; it will be retried")

    async def _retry_stops(self) -> None:
        while True:
            for task_id in self.moderation_store.pending():
                active = self.session
                if active is not None and not active.closed and active.moderation_task_id == task_id:
                    continue
                await self._stop_task(task_id)
            await asyncio.sleep(3)

    async def http_flv(self, request: Request, stream_id: str):
        session = self.session
        token = request.query_params.get("token", "")
        if session is None or session.stream_id != stream_id or not hmac.compare_digest(token.encode(), session.stream_token.encode()):
            raise HTTPException(404, "stream unavailable")
        if session.closed or session.blocked_reason or session.flv is None:
            raise HTTPException(410, "stream ended")
        try:
            subscriber = session.flv.subscribe()
        except OverflowError:
            raise HTTPException(429, "too many stream readers") from None
        except ValueError:
            raise HTTPException(503, "stream not ready", headers={"Retry-After": "1"}) from None
        return StreamingResponse(session.flv.chunks(subscriber), media_type="video/x-flv", headers={
            "Cache-Control": "no-store", "X-Accel-Buffering": "no", "Referrer-Policy": "no-referrer",
        })

    async def yidun_callback(self, request: Request):
        if not self.yidun.remote_enabled:
            raise HTTPException(404, "moderation disabled")
        if request.headers.get("content-type", "").split(";", 1)[0] != "application/x-www-form-urlencoded":
            raise HTTPException(415, "expected form data")
        body = bytearray()
        async for chunk in request.stream():
            body.extend(chunk)
            if len(body) > 1024 * 1024:
                raise HTTPException(413, "callback too large")
        try:
            pairs = parse_qsl(body.decode("utf-8"), keep_blank_values=True, strict_parsing=True, max_num_fields=20)
            params = dict(pairs)
            if len(params) != len(pairs):
                raise ValueError("duplicate fields")
            data = self.yidun_client.verify_callback(params)
            should_block(data, self.yidun)
        except (UnicodeError, ValueError, TypeError, AttributeError):
            raise HTTPException(400, "invalid moderation callback") from None
        self._receive_result(data)
        return {"code": 200, "msg": "ok"}

    def _receive_result(self, data: dict) -> None:
        reason = should_block(data, self.yidun)
        # Commit before acknowledging. Replays can still enforce an unfinished cutoff.
        self.moderation_store.receipt(data)
        active = self.session
        antispam = data["antispam"]
        if active is not None and not active.closed:
            task_match = active.moderation_task_id is not None and antispam.get("taskId") == active.moderation_task_id
            early_match = active.moderation_task_id is None and antispam.get("dataId") == active.stream_id and antispam.get("callback") == active.stream_id
            if task_match or early_match:
                if early_match and antispam.get("taskId"):
                    active.moderation_task_id = str(antispam["taskId"])
                    self.moderation_store.task(active.moderation_task_id, active.stream_id)
                if reason:
                    self._request_block(active, reason)

    async def _poll_results(self, session: ModeratedStream) -> None:
        failures = 0
        while not session.stop.is_set():
            try:
                for result in await self.yidun_client.results():
                    self._receive_result(result)
                failures = 0
            except Exception:
                failures += 1
                if failures >= 3:
                    self._request_block(session, "moderation_failed")
                    return
            await asyncio.sleep(1)

    def _request_block(self, session: ModeratedStream, reason: str) -> bool:
        if session.blocked_reason or session.closed:
            return False
        session.blocked_reason = reason
        session.stop.set()
        if session.flv is not None:
            session.flv.close()
        return True

    async def _submit_moderation(self, session: ModeratedStream) -> None:
        stage = "waiting for the media stream"
        try:
            await asyncio.wait_for(session.flv.ready.wait(), 10)
            if session.closed or session.blocked_reason:
                return
            if self.yidun.cdn_enabled:
                stage = "building CDN URLs (check the application and signing settings)"
                push_url = self.yidun.cdn_push_url(session.stream_id)
            pull_url = self.yidun.stream_url(session.stream_id, session.stream_token)
            if self.yidun.cdn_enabled:
                stage = "starting the CDN publisher"
                session.cdn_relay = CdnRelay(session.flv, push_url)
                await session.cdn_relay.start()
                self._spawn(self._watch_cdn(session))
                await session.cdn_relay.wait_started()
                if session.closed or session.blocked_reason:
                    return
            stage = "submitting the pull URL to YiDun"
            task_id = await self.yidun_client.submit(session.stream_id, pull_url)
            self.moderation_store.task(task_id, session.stream_id)
            if session.moderation_task_id not in (None, task_id):
                self._request_block(session, "moderation_failed")
                await self._stop_task(task_id)
                return
            session.moderation_task_id = task_id
            if session.closed or session.blocked_reason:
                await self._stop_task(task_id)
            elif not self.yidun.result_url:
                session.task_poll = self._spawn(self._poll_results(session))
        except Exception:
            if not session.closed and not session.blocked_reason:
                log.warning("Live moderation startup failed while %s", stage)
            self._request_block(session, "moderation_failed")

    async def _watch_cdn(self, session: ModeratedStream) -> None:
        try:
            await session.cdn_relay.wait()
        except Exception:
            log.warning("CDN publishing stopped during live moderation")
            self._request_block(session, "moderation_failed")
