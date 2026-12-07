"""Browser-facing Editing control, caption generation and media relay."""

import asyncio
import json
import logging
import os
import time
from contextlib import suppress
from urllib.parse import urlsplit, urlunsplit

import websockets
from fastapi import WebSocket, WebSocketDisconnect
from pydantic import Field, ValidationError
from websockets.exceptions import WebSocketException

from .api_contract import InlineReferenceImage, StrictAPIModel
from .editing_prompt import EditingClarification, generate_editing_caption, validate_reference_images
from .session_factory import configured_vidu_url

log = logging.getLogger(__name__)
MAX_MEDIA_BYTES = 32 * 1024 * 1024


class EditingEdit(StrictAPIModel):
    instruction: str | None = Field(default=None, max_length=4000)
    reference_images: list[InlineReferenceImage] = Field(default_factory=list, max_length=2)


class EditingStart(EditingEdit):
    width: int = Field(ge=16, le=4096, strict=True)
    height: int = Field(ge=16, le=4096, strict=True)


def editing_video_url() -> str:
    url = os.getenv("DIRECTOR_VIDU_EDITING_URL", "").strip()
    if url:
        return url
    avatar = urlsplit(configured_vidu_url())
    return urlunsplit(avatar._replace(path="/editing/control"))


async def _inference_request(backend, command: dict) -> dict:
    await backend.send(json.dumps(command))
    return json.loads(await asyncio.wait_for(backend.recv(), timeout=120))


async def _prepare_caption(start: EditingStart, instruction: str) -> dict:
    try:
        await asyncio.to_thread(validate_reference_images, start.reference_images)
    except ValueError as exc:
        return {"type": "editing.error", "error": str(exc)}
    before = time.perf_counter()
    try:
        caption, model, selected = await asyncio.to_thread(generate_editing_caption, instruction, start.reference_images)
    except EditingClarification as exc:
        return {"type": "editing.clarify", "question": str(exc)}
    except Exception:
        log.warning("Editing caption generation failed")
        return {"type": "editing.error", "error": "Editing caption generation failed"}
    log.info("editing.caption model=%s refs=%d ms=%.1f", model, len(start.reference_images),
             (time.perf_counter() - before) * 1000)
    return {"caption": caption, "pe_model": model, "selected_images": selected}


def _inference_conditions(start: EditingStart, caption: dict) -> dict:
    return {
        "caption": caption["caption"], "width": start.width, "height": start.height,
        "reference_images": [start.reference_images[index].model_dump() for index in caption["selected_images"]],
    }


async def _prepare_replacement(session_id: str, start: EditingStart, instruction: str) -> dict:
    caption = await _prepare_caption(start, instruction)
    if "type" in caption:
        return caption
    control = urlsplit(editing_video_url())
    prepare_path = control.path.rstrip("/").rsplit("/", 1)[0] + "/prepare"
    prepare_url = urlunsplit(control._replace(path=prepare_path))
    try:
        async with websockets.connect(prepare_url, open_timeout=5, compression=None) as channel:
            result = await _inference_request(
                channel, {"id": session_id, **_inference_conditions(start, caption)},
            )
    except (OSError, ValueError, WebSocketException, TimeoutError):
        return {"type": "editing.error", "error": "Editing reference preparation failed"}
    return {**result, **caption, "instruction": instruction} if result.get("type") == "editing.prepared" else result


class EditingSession:
    def __init__(self, websocket: WebSocket, backend) -> None:
        self.websocket = websocket
        self.backend = backend
        self.session: dict | None = None
        self.instruction = ""
        self.replacement: asyncio.Task | None = None
        self.response: asyncio.Future | None = None
        self.request_id = 0
        self.send_lock = asyncio.Lock()
        self.retired_id = None

    async def reply(self, message: dict) -> None:
        async with self.send_lock:
            await self.websocket.send_json(message)

    async def request(self, command: dict) -> dict:
        self.request_id += 1
        self.response = asyncio.get_running_loop().create_future()
        try:
            await self.backend.send(json.dumps({**command, "request_id": self.request_id}))
            return await asyncio.wait_for(self.response, timeout=120)
        finally:
            self.response = None

    async def read_backend(self) -> None:
        output_bytes = 0
        relay_ms = 0.0
        try:
            while True:
                result = json.loads(await self.backend.recv())
                kind = result.get("type")
                if kind == "editing.video":
                    frame = await asyncio.wait_for(self.backend.recv(), timeout=15)
                    if not isinstance(frame, bytes):
                        raise ValueError("Editing video header requires a binary H.264 frame")
                    started = time.perf_counter()
                    async with self.send_lock:
                        await self.websocket.send_json(result)
                        await self.websocket.send_bytes(frame)
                    output_bytes += len(frame)
                    relay_ms += (time.perf_counter() - started) * 1000
                elif kind == "editing.output":
                    await self.reply(result)
                    log.info("editing.relay id=%s index=%s bytes=%d ms=%.1f",
                             result["id"], result["index"], output_bytes, relay_ms)
                    output_bytes = 0
                    relay_ms = 0.0
                elif kind == "editing.video_config":
                    await self.reply(result)
                elif kind == "editing.error" and str(result.get("code", "")).startswith("moderation_"):
                    if self.response is not None and not self.response.done():
                        self.response.set_result(result)
                    else:
                        await self.reply(result)
                    return
                elif (self.response is not None and not self.response.done()
                      and result.pop("request_id", None) == self.request_id):
                    self.response.set_result(result)
                elif result.get("type") == "editing.error":
                    await self.reply(result)
        except (OSError, ValueError, WebSocketException, TimeoutError, WebSocketDisconnect) as exc:
            if self.response is not None and not self.response.done():
                self.response.set_exception(exc)
            else:
                raise

    async def run(self) -> None:
        message = asyncio.create_task(self.websocket.receive())
        reader = asyncio.create_task(self.read_backend())
        try:
            while True:
                waiting = [message, reader]
                if self.replacement is not None:
                    waiting.append(self.replacement)
                done, _ = await asyncio.wait(waiting, return_when=asyncio.FIRST_COMPLETED)
                if reader in done:
                    reader.result()
                    return
                if message in done:
                    event = message.result()
                    if event["type"] == "websocket.disconnect":
                        return
                    await self.receive(event)
                    message = asyncio.create_task(self.websocket.receive())
                if self.replacement is not None and self.replacement.done():
                    result = self.replacement.result()
                    self.replacement = None
                    await self.switch(result)
        finally:
            pending = [task for task in (message, reader, self.replacement) if task is not None]
            for task in pending:
                task.cancel()
            await asyncio.gather(*pending, return_exceptions=True)

    async def receive(self, message: dict) -> None:
        payload = message.get("bytes")
        if payload is not None:
            session = self.session
            if not session or payload[:32] != session["id"].encode():
                if session and self.retired_id == payload[:32]:
                    return
                await self.reply({"type": "editing.error", "error": "Unexpected frame data or stale session ID"})
                return
            started = time.perf_counter()
            await self.backend.send(payload)
            log.debug("editing.ingress id=%s bytes=%d ms=%.1f", session["id"], len(payload),
                      (time.perf_counter() - started) * 1000)
            return

        try:
            command = json.loads(message["text"])
            if not isinstance(command, dict):
                raise ValueError("Editing commands must be JSON objects")
            kind = command.pop("type", None)
            if kind == "editing.finish" and self.session and command == {"id": self.session["id"]}:
                result = await self.request({"type": kind, **command})
                if result.get("type") == "editing.finished":
                    self.session, self.instruction = None, ""
                    if self.replacement is not None:
                        self.replacement.cancel()
                        await asyncio.gather(self.replacement, return_exceptions=True)
                        self.replacement = None
                await self.reply(result)
                return
            if kind == "editing.start" and self.session is None:
                start = EditingStart.model_validate(command)
            elif kind == "editing.references.replace" and self.session and command.pop("id", None) == self.session["id"]:
                if self.replacement is not None:
                    raise ValueError("An Editing reference replacement is already preparing")
                if "reference_images" not in command:
                    raise ValueError("Reference replacement requires the new reference_images list")
                edit = EditingEdit.model_validate(command)
                start = EditingStart(
                    width=self.session["request_width"], height=self.session["request_height"], **edit.model_dump(),
                )
            else:
                raise ValueError("Unexpected Editing command or stale session ID")
            if max(start.width, start.height) > 4 * min(start.width, start.height):
                raise ValueError("Editing source aspect ratio is outside the supported range")
            instruction = (start.instruction or "").strip()
            if kind == "editing.references.replace" and start.instruction is None:
                instruction = self.instruction
            if not instruction and not start.reference_images:
                raise ValueError("Provide an editing instruction or a reference image")
        except ValidationError as exc:
            await self.reply({"type": "editing.error", "error": exc.errors(include_input=False)[0]["msg"]})
            return
        except ValueError as exc:
            await self.reply({"type": "editing.error", "error": str(exc)})
            return

        if kind == "editing.references.replace":
            self.replacement = asyncio.create_task(_prepare_replacement(self.session["id"], start, instruction))
            return
        caption = await _prepare_caption(start, instruction)
        if "type" in caption:
            await self.reply(caption)
            return
        result = await self.request({
            "type": "editing.start", **_inference_conditions(start, caption),
        })
        if result.get("type") == "editing.started":
            await self.started(result, caption, instruction, start.width, start.height)
        else:
            await self.reply(result)

    async def switch(self, prepared: dict) -> None:
        if self.session is None:
            return
        if prepared.get("type") != "editing.prepared":
            await self.reply(prepared)
            return
        previous_id = self.session["id"]
        if prepared.get("id") != previous_id:
            return
        result = await self.request({
            "type": "editing.switch", "id": previous_id, "preparation_id": prepared["preparation_id"],
        })
        if result.get("type") != "editing.switched":
            await self.reply(result)
            return
        result.pop("previous_id")
        result["type"] = "editing.started"
        self.retired_id = previous_id.encode()
        await self.reply({"type": "editing.finished", "id": previous_id})
        caption = {"caption": prepared["caption"], "pe_model": prepared["pe_model"]}
        await self.started(result, caption, prepared["instruction"],
                           self.session["request_width"], self.session["request_height"])

    async def started(self, result: dict, caption: dict, instruction: str, width: int, height: int) -> None:
        self.session = {
            **result,
            "request_width": width, "request_height": height,
        }
        self.instruction = instruction
        await self.reply({**result, "caption": caption["caption"], "pe_model": caption["pe_model"]})


async def run_editing_session(websocket: WebSocket) -> None:
    await websocket.accept()
    try:
        async with websockets.connect(editing_video_url(), open_timeout=5, max_size=MAX_MEDIA_BYTES,
                                      compression=None) as backend:
            hello = json.loads(await asyncio.wait_for(backend.recv(), timeout=5))
            if hello.get("type") == "editing.ready":
                if (hello.get("version"), hello.get("input_codec"), hello.get("output_codec")) != (3, "h264", "h264"):
                    raise ValueError("Editing video server requires H.264 input and output")
                await websocket.send_json(hello)
                await EditingSession(websocket, backend).run()
            else:
                await websocket.send_json(hello)
    except WebSocketDisconnect:
        pass
    except (OSError, ValueError, WebSocketException, TimeoutError):
        with suppress(WebSocketDisconnect, RuntimeError):
            await websocket.send_json({"type": "editing.error", "error": "Editing inference service unavailable"})
    finally:
        with suppress(WebSocketDisconnect, RuntimeError):
            await websocket.close()
