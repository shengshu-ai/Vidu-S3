from __future__ import annotations

import asyncio
import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request, WebSocket
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import HTMLResponse, JSONResponse, Response
from director.recap import redact_secrets

from .api_contract import (
    RecapGenerateRequest,
    RecapPromptGenerateRequest,
)
from .editing_session import run_editing_session
from .generation_api import (
    generate_recap,
    generate_recap_prompt,
)
from .model_api import ModelAdmission
from .public_config import public_config as service_public_config
from .realtime_presets import INVALID_CONFIGURATION, RealtimePresets, load_realtime_presets
from .realtime_session import RealtimeSession
from .recap_configuration import resolve_recap_caption_window_seconds
from .recap_translation import (
    RecapTranslator,
    TranslationBusy,
    TranslationFailed,
    TranslationRequest,
)
from .model_clients import DEFAULT_RECAP_MODEL
from .session_factory import (
    configured_browser_message_max_bytes,
    configured_effective_vidu_reference_ack_timeout_s,
    configured_vidu_input_mode,
    configured_vidu_operation_timeout_s,
    configured_vidu_prompt_format,
    configured_vidu_url,
    enabled,
)

_PROMPT_PROFILE = {"profile_id": "default"}
_STATIC_SCRIPTS = {
    "editing.js": "editing.js",
    "realtime_artifacts.js": "realtime_artifacts.js",
    "recap_monitor.js": "recap_monitor.js",
    "recap_history.js": "recap_history.js",
}


@asynccontextmanager
async def lifespan(application: FastAPI):
    resolve_recap_caption_window_seconds(os.environ)
    try:
        application.state.realtime_presets = await asyncio.wait_for(
            asyncio.to_thread(load_realtime_presets, os.environ.get("DIRECTOR_PRESETS_PATH")),
            timeout=10,
        )
    except asyncio.TimeoutError:
        application.state.realtime_presets = RealtimePresets(error=INVALID_CONFIGURATION)
    application.state.recap_translator = RecapTranslator.from_environment()
    try:
        yield
    finally:
        del application.state.recap_translator
        del application.state.realtime_presets


def studio_dir() -> Path:
    """Resolve the default top-level Studio static asset directory served over same-origin HTTP and
    `/ws`."""

    configured = os.environ.get("DIRECTOR_STUDIO_DIR", "").strip()
    if configured:
        return Path(configured).expanduser()
    checkout_studio = Path(__file__).resolve().parents[2] / "studio"
    if checkout_studio.is_dir():
        return checkout_studio
    return Path.cwd() / "studio"


def studio_file(name: str) -> str:
    path = studio_dir() / name
    try:
        return path.read_text(encoding="utf-8")
    except OSError:
        raise HTTPException(
            404,
            detail=f"Studio file {name!r} not found in {studio_dir()}; set DIRECTOR_STUDIO_DIR",
        ) from None


app = FastAPI(title="Vidu S3 Director", lifespan=lifespan, docs_url=None, redoc_url=None)
model_admission = ModelAdmission()
app.get("/api/v1/models")(model_admission.state)
app.post("/api/v1/models/switch")(model_admission.switch)


def _presets(request: Request) -> RealtimePresets:
    catalog = getattr(request.app.state, "realtime_presets", None)
    if catalog is None or catalog.error:
        raise HTTPException(503, detail=INVALID_CONFIGURATION)
    return catalog


@app.get("/api/v1/realtime-presets")
def realtime_presets(request: Request) -> JSONResponse:
    return JSONResponse(
        {"presets": [preset.metadata() for preset in _presets(request).presets]},
        headers={"Cache-Control": "no-store"},
    )


@app.get("/api/v1/realtime-presets/{preset_id}/selection")
def realtime_preset_selection(preset_id: str, request: Request) -> JSONResponse:
    try:
        preset = _presets(request).get(preset_id)
    except KeyError:
        raise HTTPException(404, detail="Unknown preset.") from None
    return JSONResponse(preset.selection(), headers={"Cache-Control": "no-store"})


@app.get("/api/v1/realtime-presets/{preset_id}/images/{image_id}")
def realtime_preset_image(
    preset_id: str, image_id: str, request: Request, sha256: str | None = None
) -> Response:
    try:
        image = _presets(request).get(preset_id).image(image_id)
    except KeyError:
        raise HTTPException(404, detail="Unknown preset image.") from None
    if sha256 is not None and sha256 != image.sha256:
        raise HTTPException(409, detail="Preset changed. Refresh the page before starting a session.")
    return Response(
        image.data,
        media_type=image.content_type,
        headers={"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff"},
    )


@app.exception_handler(RequestValidationError)
async def redacted_validation_error(
    _request: Request,
    exc: RequestValidationError,
) -> JSONResponse:
    return JSONResponse(
        status_code=422,
        content=jsonable_encoder({"detail": redact_secrets(exc.errors())}),
    )


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    return studio_file("index.html")


@app.get("/static/{name}")
def static_script(name: str) -> Response:
    filename = _STATIC_SCRIPTS.get(name)
    if filename is None:
        raise HTTPException(404, detail=f"Unknown static asset: {name!r}")
    return Response(
        studio_file(filename),
        media_type="text/javascript",
        headers={"Cache-Control": "no-cache"},
    )


@app.post("/api/v1/recap/translate")
async def translate_recap(payload: TranslationRequest, request: Request) -> dict[str, object]:
    translator = getattr(request.app.state, "recap_translator", None)
    if translator is None:
        raise HTTPException(
            503, detail="The translation service is not ready yet; the original text is still available."
        )
    try:
        return await asyncio.to_thread(translator.translate, payload.text)
    except TranslationBusy as exc:
        raise HTTPException(429, detail=str(exc), headers={"Retry-After": "2"}) from None
    except TranslationFailed as exc:
        raise HTTPException(502, detail=str(exc)) from None


@app.get("/config")
async def public_config() -> dict[str, object]:
    config = service_public_config()
    config.update(
        recap_prompt_profile=dict(_PROMPT_PROFILE),
        recap_model=os.environ.get("DIRECTOR_RECAP_MODEL", DEFAULT_RECAP_MODEL).strip(),
        caption_window_seconds=resolve_recap_caption_window_seconds(os.environ),
        vidu_enabled=enabled("DIRECTOR_VIDU_ENABLED"),
        vidu_realtime_url=configured_vidu_url(),
        vidu_input_mode=configured_vidu_input_mode(),
        vidu_operation_timeout_s=configured_vidu_operation_timeout_s(),
        vidu_reference_ack_timeout_s=configured_effective_vidu_reference_ack_timeout_s(),
        browser_message_max_bytes=configured_browser_message_max_bytes(),
        vidu_prompt_format=configured_vidu_prompt_format(),
        vidu_prompt_formats=("json", "markdown"),
    )
    return config


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/api/v1/recap/generate")
async def api_generate_recap(request: RecapGenerateRequest) -> dict[str, object]:
    try:
        return await asyncio.to_thread(generate_recap, request)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.post("/api/v1/recap-prompts/generate")
async def api_generate_recap_prompt(
    request: RecapPromptGenerateRequest,
) -> dict[str, object]:
    try:
        return await asyncio.to_thread(generate_recap_prompt, request)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.websocket("/ws")
async def websocket_session(websocket: WebSocket) -> None:
    async with model_admission.workspace(websocket, "avatar") as available:
        if available:
            await websocket.accept()
            await RealtimeSession(websocket).run()


@app.websocket("/ws/editing")
async def editing_websocket_session(websocket: WebSocket) -> None:
    async with model_admission.workspace(websocket, "editing") as available:
        if available:
            await run_editing_session(websocket)
