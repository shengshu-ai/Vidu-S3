"""Editing video ingress and inference session lifecycle."""

from __future__ import annotations

import asyncio
import base64
import binascii
import json
import logging
import os
import queue
import socket
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, suppress
from pathlib import Path

import yaml
from fastapi import FastAPI, WebSocket, WebSocketDisconnect

from ..runtime.contracts import model_resolution
from ..runtime.editing_media import MAX_PRESET, EditingMedia
from ..runtime.editing_packets import unpack_h264
from ..runtime.editing_pipeline import EditingPipeline
from ..runtime.encoder import H264Encoder
from ..runtime.ipc import recv_msg, send_msg
from ..runtime.references import IMAGE_FORMATS, reference_pixels
from ..runtime.worker_lifecycle import GPU_LOAD_GATE, same_shared_config, stop_workers, wait_for_gpu_load
from .live_moderation import LiveModeration, ModeratedStream

ROOT = Path(__file__).resolve().parents[2]
LOG = logging.getLogger("uvicorn.error").getChild("editing")
FPS = 24
MAX_REFERENCE_BYTES = 5 * 1024 * 1024


class EditingSupervisor:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.config = yaml.safe_load(path.read_text(encoding="utf-8"))
        self.preset = int(self.config.get("resolution", {}).get("backbone", 512))
        if self.config.get("task") != "editing" or not 128 <= self.preset <= MAX_PRESET:
            raise ValueError("Editing requires an Editing runtime config and resolution.backbone from 128 to 512")
        self.transport = self.config.get("ipc_transport", "shared_memory")
        if self.transport not in ("shared_memory", "socket"):
            raise ValueError("Editing ipc_transport must be shared_memory or socket")
        self.media = None
        self.variant = self.config["transformer"].get("variant", "pro")
        self.workers: dict[str, subprocess.Popen] = {}
        self.channels: dict[str, socket.socket] = {}
        self.channel_locks = {role: threading.Lock() for role in ("front", "backbone")}
        self.text_lock = threading.Lock()

    def start(self, timeout_s: float = 900, *, gpu_gate: Path | None = None) -> None:
        gpu_groups = self.config["groups"]
        if any(len(gpu_groups[group]) != 4 for group in ("refiner", "backbone")) or len(
            set(gpu_groups["refiner"]) | set(gpu_groups["backbone"])
        ) != 8:
            raise ValueError("Editing needs two disjoint groups of four GPUs")
        deadline = time.monotonic() + timeout_s
        with ExitStack() as startup:
            directory = startup.enter_context(tempfile.TemporaryDirectory(prefix="vidu_editing_"))
            media_args = []
            if self.transport == "shared_memory":
                try:
                    media_dir = startup.enter_context(tempfile.TemporaryDirectory(prefix="vidu_editing_", dir="/dev/shm"))
                    media_path = Path(media_dir) / "media"
                    self.media = EditingMedia(media_path, create=True)
                    media_args = ["--media-buffer", str(media_path)]
                except OSError as exc:
                    LOG.warning("Editing shared buffer unavailable, using socket IPC (%s)", exc)
            listeners = {}
            env = dict(os.environ, PYTHONPATH=str(ROOT))
            if gpu_gate is not None:
                env[GPU_LOAD_GATE] = str(gpu_gate)
            for role, group in (("front", "refiner"), ("backbone", "backbone")):
                server = startup.enter_context(socket.socket(socket.AF_UNIX, socket.SOCK_STREAM))
                path = str(Path(directory) / f"{role}.sock")
                server.bind(path)
                server.listen(1)
                server.settimeout(0.5)
                listeners[role] = server
                self.workers[role] = subprocess.Popen(
                    [sys.executable, "-m", "torch.distributed.run", "--nproc_per_node", "4", "--standalone",
                     "-m", "engine.runtime.editing", "--config", str(self.path),
                     "--role", role, "--socket", path, *media_args],
                    env={**env, "CUDA_VISIBLE_DEVICES": ",".join(map(str, gpu_groups[group]))},
                )
            pool = startup.enter_context(ThreadPoolExecutor(max_workers=1))
            text = pool.submit(self._load_text_encoder, gpu_gate)
            for role, server in listeners.items():
                while time.monotonic() < deadline:
                    for worker_role, worker in self.workers.items():
                        if (status := worker.poll()) is not None:
                            raise RuntimeError(f"Editing {worker_role} exited during startup (exit status {status})")
                    try:
                        channel, _ = server.accept()
                    except TimeoutError:
                        continue
                    self.channels[role] = channel
                    channel.settimeout(max(0.1, deadline - time.monotonic()))
                    if recv_msg(channel) != {"kind": "ready"}:
                        raise RuntimeError(f"Editing {role} did not report ready")
                    channel.settimeout(120)
                    break
                else:
                    raise RuntimeError(f"Editing {role} did not start before the deadline")
            self.text_encoder = text.result()
        LOG.info("editing.ipc transport=%s", "shared_memory" if self.media is not None else "socket")

    def _load_text_encoder(self, gpu_gate: Path | None = None):
        started = time.perf_counter()
        from ..text_encoder import T5GemmaTextEncoder

        text_config = dict(self.config["text_encoder"])
        if text_config.get("pipeline_parallel"):
            wait_for_gpu_load(gpu_gate)
            devices = self.config["groups"]["refiner"]
            if visible_devices := os.environ.get("CUDA_VISIBLE_DEVICES"):
                visible = [item.strip() for item in visible_devices.split(",")]
                try:
                    devices = [visible.index(str(device)) for device in devices]
                except ValueError as exc:
                    raise ValueError("Editing PP4 requires the refiner GPUs to be visible to the engine") from exc
            text_config["device"] = devices
        text_threads = self.config.get("text_cpu_threads")
        if text_threads is not None and text_config.get("device") == "cpu":
            import torch

            torch.set_num_threads(int(text_threads))
        encoder = T5GemmaTextEncoder.from_config(text_config)
        mode = "PP4" if text_config.get("pipeline_parallel") else str(encoder.device)
        LOG.info("Editing T5Gemma loaded in %.3fs (%s)", time.perf_counter() - started, mode)
        return encoder

    def healthy(self) -> bool:
        return len(self.workers) == 2 and len(self.channels) == 2 and all(
            process.poll() is None for process in self.workers.values()
        )

    def reload_backbone(self, path: Path) -> bool:
        cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
        if not self.healthy() or not same_shared_config(self.config, cfg):
            return False
        if self._request("backbone", "backbone.reload", timeout_s=900, transformer=cfg["transformer"]) != {"kind": "backbone.ready"}:
            raise RuntimeError("Editing Backbone reload did not complete")
        self.config, self.path = cfg, path
        self.variant = cfg["transformer"]["variant"]
        return True

    def _request(self, role: str, kind: str, *, timeout_s: float | None = None, **fields) -> dict:
        queued = time.perf_counter()
        with self.channel_locks[role]:
            acquired = time.perf_counter()
            channel = self.channels.get(role)
            if channel is None:
                raise RuntimeError(f"Editing {role} is unavailable")
            try:
                if timeout_s is not None:
                    timeout = channel.gettimeout()
                    channel.settimeout(timeout_s)
                send_msg(channel, {"kind": kind, **fields})
                reply = recv_msg(channel)
                if reply is None:
                    raise RuntimeError(f"Editing {role} disconnected")
                if timeout_s is not None:
                    channel.settimeout(timeout)
                if kind in {"encode", "generate", "refine"}:
                    reply["role_wait_ms"] = round((acquired - queued) * 1000, 3)
                    reply["role_service_ms"] = round((time.perf_counter() - acquired) * 1000, 3)
                return reply
            except (RuntimeError, OSError):
                # Discard timed-out channels so a late reply cannot be read by another request.
                channel.close()
                del self.channels[role]
                self.workers[role].terminate()
                raise

    def encode_caption(self, caption: str) -> tuple:
        with self.text_lock:
            hidden, mask = self.text_encoder.encode(caption, return_attention_mask=True)
            return hidden.cpu(), mask.cpu()

    def encode_reference(self, width: int, height: int, pixels: bytes):
        return self._request("front", "reference", width=width, height=height, pixels=pixels)["latent"]

    def start_session(self, width: int, height: int, condition: tuple, warmup: bool) -> None:
        options = {"width": width, "height": height, "warmup": warmup}
        with ThreadPoolExecutor(max_workers=1) as pool:
            front = pool.submit(self._request, "front", "start", **options)
            self._request("backbone", "start", condition=condition, **options)
            front.result()

    def encode(self, source, slot: int) -> dict:
        if self.media is not None:
            return self._request("front", "encode", slot=slot, source_size=source)
        return self._request("front", "encode", pixels=source)

    def generate(self, latent, slot: int) -> dict:
        return self._request("backbone", "generate", latent=latent, slot=slot)

    def refine(self, latent, slot: int) -> dict:
        return self._request("front", "refine", latent=latent, slot=slot)

    def finish(self) -> None:
        for role in ("front", "backbone"):
            self._request(role, "finish")

    def close(self) -> None:
        for role, lock in self.channel_locks.items():
            with lock:
                channel = self.channels.pop(role, None)
                if channel is not None:
                    with suppress(OSError):
                        send_msg(channel, {"kind": "shutdown"})
                    channel.close()
        stop_workers(self.workers.values(), graceful_timeout=10)
        with self.text_lock:
            if getattr(self, "text_encoder", None) is not None:
                self.text_encoder.release()
            self.text_encoder = None
        if self.media is not None:
            self.media.close()
            self.media = None


def _editing_start(command: dict, preset: int) -> tuple[str, int, int, tuple]:
    caption = command.get("caption")
    if not isinstance(caption, str) or not caption.strip() or len(caption) > 16_000:
        raise ValueError("Editing start requires one caption up to 16000 characters")
    if any(type(command.get(axis)) is not int or not 16 <= command[axis] <= 4096 for axis in ("width", "height")):
        raise ValueError("Editing width and height must be integers from 16 to 4096")
    if command["width"] * command["height"] > MAX_PRESET ** 2:
        raise ValueError("Editing source exceeds the maximum pixel count")
    if command["width"] % 2 or command["height"] % 2:
        raise ValueError("Editing H.264 source dimensions must be even")
    height, width = model_resolution(command["width"], command["height"], preset)
    if max(command["width"], command["height"]) > 4 * min(command["width"], command["height"]):
        raise ValueError("Editing source aspect ratio is outside the supported range")
    images = command.get("reference_images")
    if not isinstance(images, list) or len(images) > 2:
        raise ValueError("Editing supports up to two reference images")
    references = []
    for image in images:
        if not isinstance(image, dict):
            raise ValueError("Invalid Editing reference image")
        mime = image.get("content_type")
        data = image.get("data_base64")
        if not isinstance(mime, str) or mime not in IMAGE_FORMATS or not isinstance(data, str) or len(data) > 7_000_000:
            raise ValueError("Invalid Editing reference format or size")
        try:
            payload = base64.b64decode(data, validate=True)
        except (binascii.Error, ValueError) as exc:
            raise ValueError("Invalid Editing reference image encoding") from exc
        if len(payload) > MAX_REFERENCE_BYTES:
            raise ValueError("Each Editing reference must be at most 5 MiB")
        references.append(reference_pixels(mime, payload, preset))
    return caption, width, height, tuple(references)


def _encode_frame(encoder, pixels, frame_index):
    encoder.write_frame(pixels, pts_ms=round(frame_index * 1000 / FPS), frame_index=frame_index)
    try:
        packet = encoder.packets.get(timeout=5)
    except queue.Empty as exc:
        raise RuntimeError("Editing H.264 encoder timed out") from exc
    if packet.frame_index != frame_index:
        raise RuntimeError("Editing H.264 frame arrived out of order")
    return packet


class EditingServer(LiveModeration):
    def __init__(self, config_path: str | Path, *, supervisor=None) -> None:
        path = Path(config_path).expanduser().resolve()
        self.cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
        self.supervisor = supervisor or EditingSupervisor(path)
        self._configure_moderation(has_audio=False, rtmp_default=False)
        self.app = FastAPI(title="S3-Engine", lifespan=self.moderation_lifespan)
        self.app.get("/health")(self.health)
        self.app.add_api_websocket_route("/editing/control", self.control)
        self.app.add_api_websocket_route("/editing/prepare", self.prepare)
        self._add_moderation_routes()
        self.lock = asyncio.Lock()
        self.preparation_lock = asyncio.Lock()
        self.session_id: str | None = None
        self.session = None
        self.prepared: tuple[str, tuple] | None = None

    async def health(self) -> dict:
        return {"ok": self.supervisor.healthy(), "task": "editing", "variant": self.supervisor.variant,
                "session": self.session_id is not None,
                **self.moderation_status(),
                "ipc_transport": "shared_memory" if self.supervisor.media is not None else "socket"}

    async def _prepare_condition(self, caption: str, references: tuple, session_id: str | None) -> tuple:
        started = time.perf_counter()
        condition = await asyncio.to_thread(self.supervisor.encode_caption, caption)
        text_ms = (time.perf_counter() - started) * 1000
        started = time.perf_counter()
        latents = []
        for reference in references:
            if session_id != self.session_id:
                raise ValueError("Editing session ended during preparation")
            # Use one front request per image. When the old Backbone is running, the Refiner GPUs
            # can encode a donor without waiting for the whole output chunk to finish.
            latents.append(await asyncio.to_thread(self.supervisor.encode_reference, *reference))
        if session_id != self.session_id:
            raise ValueError("Editing session ended during preparation")
        LOG.info("editing.prepare text_ms=%.1f reference_ms=%.1f references=%d replacement=%s",
                 text_ms, (time.perf_counter() - started) * 1000, len(references), session_id is not None)
        return (*condition, *latents)

    async def prepare(self, ws: WebSocket) -> None:
        await ws.accept()
        try:
            if self.preparation_lock.locked():
                raise ValueError("An Editing reference replacement is already preparing")
            async with self.preparation_lock:
                command = await asyncio.wait_for(ws.receive_json(), 5)
                if not isinstance(command, dict) or not self.session_id or command.get("id") != self.session_id:
                    raise ValueError("Editing preparation requires the active session ID")
                session_id = self.session_id
                self.prepared = None
                caption, _, _, references = await asyncio.to_thread(_editing_start, command, self.supervisor.preset)
                condition = await self._prepare_condition(caption, references, session_id)
                preparation_id = uuid.uuid4().hex
                self.prepared = preparation_id, condition
                await ws.send_json({"type": "editing.prepared", "id": session_id, "preparation_id": preparation_id})
        except WebSocketDisconnect:
            pass
        except (ValueError, asyncio.TimeoutError) as exc:
            with suppress(WebSocketDisconnect, RuntimeError):
                await ws.send_json({"type": "editing.error", "error": str(exc) or "Editing preparation request timed out"})
        except (OSError, RuntimeError):
            LOG.exception("Editing reference preparation failed")
            with suppress(WebSocketDisconnect, RuntimeError):
                await ws.send_json({"type": "editing.error", "error": "Editing reference preparation failed"})
        finally:
            with suppress(WebSocketDisconnect, RuntimeError):
                await ws.close()

    async def control(self, ws: WebSocket) -> None:
        await ws.accept()
        if self.lock.locked() or not self.supervisor.healthy():
            await ws.send_json({"type": "editing.error", "error": "Editing inference is busy or unavailable"})
            await ws.close()
            return
        async with self.lock:
            index = 0
            pipeline = None
            encoder = None
            receive = None
            moderation_blocked = None
            send_lock = asyncio.Lock()
            needs_cleanup = False
            last_output_at = None

            async def reply(message, request_id=None):
                if request_id is not None:
                    message["request_id"] = request_id
                async with send_lock:
                    await ws.send_json(message)

            async def end_moderation():
                nonlocal moderation_blocked
                stream, self.session = self.session, None
                if moderation_blocked is not None:
                    moderation_blocked.cancel()
                    await asyncio.gather(moderation_blocked, return_exceptions=True)
                    moderation_blocked = None
                if stream is not None:
                    await self._close_moderated_stream(stream)

            try:
                await reply({"type": "editing.ready", "version": 3, "model": self.supervisor.variant,
                             "input_codec": "h264", "output_codec": "h264"})
                while True:
                    receive = asyncio.create_task(ws.receive())
                    if pipeline is not None:
                        pending = [receive, pipeline.error]
                        if moderation_blocked is not None:
                            pending.append(moderation_blocked)
                        done, _ = await asyncio.wait(pending, return_when=asyncio.FIRST_COMPLETED)
                        if moderation_blocked in done:
                            break
                        if pipeline.error.done():
                            raise pipeline.error.result()
                    message = await receive
                    if message["type"] == "websocket.disconnect":
                        return
                    payload = message.get("bytes")
                    if payload is not None:
                        count = 4 if index else 1
                        try:
                            if pipeline is None or payload[:32] != self.session_id.encode():
                                raise ValueError("Unexpected frame data or stale session ID")
                            if pipeline.inflight >= pipeline.depth:
                                raise ValueError("Editing input queue is full")
                            frames = unpack_h264(memoryview(payload)[32:], count)
                        except ValueError as exc:
                            await reply({"type": "editing.error", "error": str(exc)})
                            continue
                        pipeline.submit(index, count, frames, time.perf_counter())
                        index += 1
                        continue
                    request_id = None
                    try:
                        command = json.loads(message["text"])
                        if not isinstance(command, dict):
                            raise ValueError("Editing commands must be JSON objects")
                        request_id = command.get("request_id")
                        kind = command.get("type")
                        previous_id = self.session_id
                        if kind == "editing.start" and previous_id is None:
                            caption, width, height, references = await asyncio.to_thread(
                                _editing_start, command, self.supervisor.preset,
                            )
                            source_size = command["width"], command["height"]
                            condition = await self._prepare_condition(caption, references, None)
                        elif not previous_id or command.get("id") != previous_id:
                            raise ValueError("Unexpected Editing command or stale session ID")
                        elif kind == "editing.switch":
                            if self.prepared is None or command.get("preparation_id") != self.prepared[0]:
                                raise ValueError("Editing switch requires a prepared replacement")
                            _, condition = self.prepared
                        elif kind != "editing.finish":
                            raise ValueError("Unexpected Editing command")
                    except ValueError as exc:
                        await reply({"type": "editing.error", "error": str(exc)}, request_id)
                        continue
                    if pipeline is not None:
                        # Complete accepted old packets before resetting either causal cache.
                        await pipeline.drain()
                        pipeline = None
                        await asyncio.to_thread(encoder.close)
                        encoder = None
                    if self.session is not None and self.session.blocked_reason:
                        break
                    await end_moderation()
                    self.session_id = None
                    self.prepared = None
                    if kind == "editing.finish":
                        await asyncio.to_thread(self.supervisor.finish)
                        needs_cleanup = False
                        await reply({"type": "editing.finished", "id": previous_id}, request_id)
                        continue
                    needs_cleanup = True
                    before = time.perf_counter()
                    await asyncio.to_thread(self.supervisor.start_session, width, height, condition, previous_id is None)
                    out_width, out_height = width * 2, height * 2
                    encoder = H264Encoder(out_width, out_height, FPS, flush_frames=True)
                    LOG.info("editing.start runtime_ms=%.1f replacement=%s source=%dx%d size=%dx%d output=%dx%d",
                             (time.perf_counter() - before) * 1000, previous_id is not None,
                             *source_size, width, height, out_width, out_height)
                    self.session_id = uuid.uuid4().hex
                    stream = None
                    if self.flv_enabled:
                        stream = self.session = ModeratedStream(stream_id=self.session_id)
                        self._open_moderated_stream(stream)
                        if self.yidun.remote_enabled:
                            moderation_blocked = asyncio.create_task(stream.stop.wait())
                    index = 0
                    last_output_at = None

                    async def publish(packet_index, count, pixels):
                        stride = out_width * out_height * 3
                        first_frame = 0 if packet_index == 0 else 1 + (packet_index - 1) * 4
                        encode_ms = send_ms = output_bytes = 0
                        for offset in range(count):
                            if stream is not None and stream.blocked_reason:
                                break
                            start = time.perf_counter()
                            with pixels[offset * stride:(offset + 1) * stride] as frame:
                                packet = await asyncio.to_thread(_encode_frame, encoder, frame, first_frame + offset)
                            encode_ms += (time.perf_counter() - start) * 1000
                            first = packet.frame_index == 0
                            if first and (not packet.keyframe or not packet.description or not packet.codec_string):
                                raise RuntimeError("Editing H.264 session must start with decoder configuration and a keyframe")
                            start = time.perf_counter()
                            async with send_lock:
                                if stream is not None and stream.blocked_reason:
                                    break
                                if first:
                                    description = base64.b64encode(packet.description).decode("ascii")
                                    if stream is not None:
                                        stream.flv.feed({"kind": "config", "codec": "h264", "description": description}, b"")
                                    await ws.send_json({
                                        "type": "editing.video_config", "id": self.session_id,
                                        "codec_string": packet.codec_string,
                                        "description": description,
                                        "width": out_width, "height": out_height,
                                    })
                                if stream is not None:
                                    stream.flv.feed({"kind": "video", "codec": "h264", "pts_ms": packet.pts_ms,
                                                     "keyframe": packet.keyframe}, packet.data)
                                await ws.send_json({
                                    "type": "editing.video", "id": self.session_id, "index": packet_index,
                                    "offset": offset, "pts_ms": packet.pts_ms, "keyframe": packet.keyframe,
                                })
                                await ws.send_bytes(packet.data)
                            send_ms += (time.perf_counter() - start) * 1000
                            output_bytes += len(packet.data)
                        return round(encode_ms, 3), round(send_ms, 3), output_bytes

                    async def complete(packet_index, count, timing, send_ms, output_bytes):
                        nonlocal last_output_at
                        if stream is not None and stream.blocked_reason:
                            return
                        await reply({"type": "editing.output", "id": self.session_id, "index": packet_index,
                                     "frames": count, "timing_ms": timing})
                        finished = time.perf_counter()
                        interval = round((finished - last_output_at) * 1000, 3) if last_output_at else None
                        last_output_at = finished
                        LOG.info("editing.chunk %s", json.dumps({
                            "session": self.session_id, "index": packet_index, "width": width, "height": height,
                            "frames": count, "format": "h264", "output_bytes": output_bytes,
                            "send_ms": send_ms, "output_interval_ms": interval,
                            "timing_ms": timing,
                        }))

                    pipeline = EditingPipeline(self.supervisor, source_size, (width, height), publish, complete)
                    started = {"type": "editing.started", "id": self.session_id, "width": width, "height": height,
                               "source_width": source_size[0], "source_height": source_size[1],
                               "output_width": out_width, "output_height": out_height,
                               "fps": FPS, "first_frames": 1, "chunk_frames": 4,
                               "max_inflight": pipeline.depth}
                    if previous_id:
                        started.update(type="editing.switched", previous_id=previous_id)
                    await reply(started, request_id)
                reason = self.session.blocked_reason
                await reply({"type": "editing.error", "code": reason, "error": "Editing stopped by content moderation"})
            except WebSocketDisconnect:
                pass
            except (OSError, RuntimeError, ValueError):
                LOG.exception("Editing inference failed")
                with suppress(WebSocketDisconnect, RuntimeError):
                    await reply({"type": "editing.error", "error": "Editing inference failed"})
            finally:
                if receive is not None:
                    if not receive.done():
                        receive.cancel()
                    await asyncio.gather(receive, return_exceptions=True)
                await end_moderation()
                if pipeline is not None:
                    await pipeline.close()
                if encoder is not None:
                    await asyncio.to_thread(encoder.close)
                self.session_id = None
                self.prepared = None
                if needs_cleanup and self.supervisor.healthy():
                    try:
                        await asyncio.to_thread(self.supervisor.finish)
                    except (OSError, RuntimeError):
                        LOG.exception("Editing session cleanup failed")
                with suppress(WebSocketDisconnect, RuntimeError):
                    await ws.close()
