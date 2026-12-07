"""Relay the local inference server's model state and validate workspace admission."""

import asyncio
import json
import os
from contextlib import asynccontextmanager
from typing import Literal
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from fastapi import WebSocket
from fastapi.responses import JSONResponse
from pydantic import BaseModel


class ModelSelection(BaseModel):
    model: Literal["avatar-pro", "avatar-mini", "editing-pro", "editing-mini"]


def _request(path: str, payload: dict | None = None) -> tuple[int, dict]:
    url = os.environ.get("DIRECTOR_VIDU_MODELS_URL")
    if not url:
        return 404, {"code": "model_switching_unavailable"}
    data = json.dumps(payload).encode() if payload is not None else None
    request = Request(url.rstrip("/") + path, data=data, headers={"Content-Type": "application/json"})
    try:
        with urlopen(request, timeout=3) as response:
            return response.status, json.load(response)
    except HTTPError as exc:
        with exc:
            try:
                return exc.code, json.load(exc)
            except ValueError:
                pass
        return exc.code, {"code": "model_switching_unavailable"}
    except (OSError, ValueError):
        return 503, {"code": "model_unavailable"}


class ModelAdmission:
    def __init__(self) -> None:
        self.sessions = 0
        self.switch_pending = False

    async def state(self) -> JSONResponse:
        status, state = await asyncio.to_thread(_request, "")
        if status == 200:
            state["busy"] = state["busy"] or bool(self.sessions)
        return JSONResponse(state, status_code=status)

    async def switch(self, selection: ModelSelection) -> JSONResponse:
        if self.sessions:
            return JSONResponse({"code": "model_busy"}, status_code=409)
        if self.switch_pending:
            return JSONResponse({"code": "switch_in_progress"}, status_code=409)
        self.switch_pending = True
        try:
            status, state = await asyncio.to_thread(_request, "/switch", selection.model_dump())
            return JSONResponse(state, status_code=status)
        finally:
            self.switch_pending = False

    @asynccontextmanager
    async def workspace(self, socket: WebSocket, task: str):
        if not os.environ.get("DIRECTOR_VIDU_MODELS_URL"):
            yield True
            return
        self.sessions += 1
        try:
            status, state = (503, {}) if self.switch_pending else await asyncio.to_thread(_request, "")
            ready = status == 200 and state.get("status") == "ready"
            if status == 404 or (ready and (state.get("active_model") or "").startswith(f"{task}-")):
                yield True
                return
            code = "model_mismatch" if ready else "model_unavailable"
            message = (f"Switch to an {task.title()} model to use this workspace." if ready
                       else "The inference model is loading or unavailable.")
            await socket.accept()
            await socket.send_json({"type": "editing.error" if task == "editing" else "error",
                                    "code": code, "error": message, "message": message})
            await socket.close(code=1008)
            yield False
        finally:
            self.sessions -= 1
