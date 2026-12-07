"""Route the video service to one loaded Avatar or Editing model."""

from __future__ import annotations

import asyncio
import logging
import os
import tempfile
import time
from contextlib import AsyncExitStack, asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import yaml
from fastapi import FastAPI, WebSocket
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from .editing_server import EditingServer
from .video_server import ROOT, VideoServer

LOG = logging.getLogger("uvicorn.error").getChild("models")
MODEL_IDS = ("avatar-pro", "avatar-mini", "editing-pro", "editing-mini")
WORKSPACES = {
    "/control": "avatar",
    "/media": "avatar",
    "/editing/control": "editing",
    "/editing/prepare": "editing",
}


class ModelSwitchRequest(BaseModel):
    model: Literal["avatar-pro", "avatar-mini", "editing-pro", "editing-mini"]


@dataclass(frozen=True)
class ModelSpec:
    id: str
    task: str
    variant: str
    config_path: Path

    @property
    def public(self) -> dict:
        return {"id": self.id, "task": self.task, "variant": self.variant,
                "label": f"{self.task.title()} {self.variant.title()}"}


class ModelServer:
    def __init__(self, config_path: str | Path) -> None:
        path = Path(config_path).expanduser()
        self.cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
        self.initial = os.environ.get("ENGINE_INITIAL_MODEL") or self.cfg["initial_model"]
        configs = self.cfg["models"]
        if set(configs) != set(MODEL_IDS) or self.initial not in configs:
            raise ValueError("Configure all four models and select a valid initial_model")
        self.models = {}
        for model_id in MODEL_IDS:
            task, variant = model_id.split("-")
            path = ROOT / configs[model_id]
            cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
            if cfg.get("task") != task or cfg["transformer"].get("variant") != variant:
                raise ValueError(f"The configuration {path} does not match {model_id}")
            self.models[model_id] = ModelSpec(model_id, task, variant, path)
        self.active: ModelSpec | None = None
        self.server: VideoServer | EditingServer | None = None
        self.cleanup: AsyncExitStack | None = None
        self.target: str | None = None
        self.error: dict | None = None
        self.connections = 0
        self.transition: asyncio.Task | None = None
        self.shutdown_failed = False
        self.admin = FastAPI(title="S3-Engine", lifespan=self.lifespan)
        self.admin.get("/health")(self.health)
        self.admin.get("/models")(self.state)
        self.admin.post("/models/switch")(self.switch)

    async def _load(self, spec: ModelSpec, *, gpu_gate: Path | None = None) -> None:
        started = time.perf_counter()
        async with AsyncExitStack() as stack:
            factory = VideoServer if spec.task == "avatar" else EditingServer
            server = factory(spec.config_path)
            stack.push_async_callback(self._stop_workers, server.supervisor)
            await asyncio.to_thread(server.supervisor.start, gpu_gate=gpu_gate)
            if spec.task == "avatar":
                server.ready = True
            await stack.enter_async_context(server.app.router.lifespan_context(server.app))
            self.cleanup = stack.pop_all()
        self.server, self.active = server, spec
        LOG.info("Loaded Vidu model %s in %.3fs", spec.id, time.perf_counter() - started)

    async def _stop_workers(self, supervisor) -> None:
        try:
            await asyncio.to_thread(supervisor.close)
        except Exception:
            self.shutdown_failed = True
            raise

    async def _unload(self) -> None:
        self.server = self.active = None
        if self.cleanup is not None:
            cleanup, self.cleanup = self.cleanup, None
            await cleanup.aclose()

    async def _replace_runtime(self, target: ModelSpec) -> None:
        cleanup = self.cleanup
        if cleanup is None:
            await self._load(target)
            return
        self.cleanup = self.server = self.active = None
        with tempfile.TemporaryDirectory(prefix="vidu-loading-") as directory:
            gate = Path(directory) / "gpu"
            # The new workers import their modules while teardown runs. They
            # wait at the gate before initializing CUDA.
            result = asyncio.create_task(self._load(target, gpu_gate=gate))

            def publish(state: str) -> None:
                pending = gate.with_suffix(".pending")
                pending.write_text(state)
                pending.replace(gate)

            try:
                await cleanup.aclose()
            except BaseException:
                publish("cancelled")
                await asyncio.gather(result, return_exceptions=True)
                raise
            publish("ready")
            await result

    @asynccontextmanager
    async def lifespan(self, _app):
        await self._load(self.models[self.initial])
        try:
            yield
        finally:
            if self.transition is not None:
                await self.transition
            await self._unload()

    async def health(self) -> dict:
        if self.target is not None or self.server is None:
            return {"ok": False, "ready": False, "model": None}
        status = await self.server.health()
        return {**status, "ready": bool(status.get("ready", status.get("ok"))),
                "task": self.active.task, "variant": self.active.variant, "model": self.active.id}

    async def state(self) -> dict:
        healthy = self.active is not None and (await self.health())["ready"]
        return {
            "models": [spec.public for spec in self.models.values()],
            "active_model": self.active.id if self.active else None,
            "target_model": self.target,
            "status": "switching" if self.target else "ready" if healthy else "failed",
            "busy": bool(self.connections),
            "error": self.error,
        }

    async def switch(self, request: ModelSwitchRequest):
        model_id = request.model
        if self.shutdown_failed:
            return JSONResponse({"code": "model_unavailable", **await self.state()}, status_code=503)
        if self.target is not None:
            return JSONResponse({"code": "switch_in_progress", **await self.state()}, status_code=409)
        if self.active is not None and self.active.id == model_id and (await self.health())["ready"]:
            return await self.state()
        if self.connections:
            return JSONResponse({"code": "model_busy", **await self.state()}, status_code=409)
        self.target, self.error = model_id, None
        self.transition = asyncio.create_task(self._replace(model_id))
        return JSONResponse(await self.state(), status_code=202)

    async def _replace(self, model_id: str) -> None:
        previous = self.active
        target = self.models[model_id]
        started = time.perf_counter()
        try:
            try:
                if previous is not None and previous.task == target.task and self.server is not None:
                    if await asyncio.to_thread(self.server.supervisor.reload_backbone, target.config_path):
                        self.active = target
                        LOG.info("Switched Vidu Backbone to %s in %.3fs", model_id, time.perf_counter() - started)
                        return
                await self._replace_runtime(target)
            except Exception:
                if self.shutdown_failed:
                    raise
                LOG.exception("Could not load Vidu model %s", model_id)
                self.error = {"code": "model_load_failed", "model": model_id, "restored": None}
                await self._unload()
                if previous is not None and not self.shutdown_failed:
                    await self._load(previous)
                    self.error["restored"] = previous.id
        except Exception:
            LOG.exception("Could not complete Vidu model transition")
            self.error = {"code": "model_switch_failed", "model": model_id, "restored": None}
        finally:
            self.target = None

    async def __call__(self, scope, receive, send) -> None:
        path = scope.get("path")
        kind = scope["type"]
        if kind == "lifespan" or path in {"/health", "/models", "/models/switch"}:
            await self.admin(scope, receive, send)
            return

        expected = WORKSPACES.get(path)
        active = self.active
        unavailable = self.target is not None or self.server is None
        mismatch = expected and active and expected != active.task
        if unavailable or mismatch:
            code = "model_mismatch" if mismatch and not unavailable else "model_unavailable"
            message = (f"Switch to an {expected.title()} model to use this workspace."
                       if code == "model_mismatch" else "The inference model is loading or unavailable.")
            detail = {"code": code, "message": message, "active_model": active.id if active else None}
            if kind == "websocket":
                websocket = WebSocket(scope, receive, send)
                await websocket.accept()
                if expected == "editing":
                    await websocket.send_json({"type": "editing.error", "error": message, **detail})
                else:
                    await websocket.send_json({"type": "session.failed", "reason": detail})
                await websocket.close(code=1008)
            else:
                await JSONResponse(detail, status_code=409 if code == "model_mismatch" else 503)(scope, receive, send)
            return
        if kind == "websocket":
            self.connections += 1
        try:
            await self.server.app(scope, receive, send)
        finally:
            if kind == "websocket":
                self.connections -= 1
