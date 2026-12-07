from __future__ import annotations

import asyncio
import inspect
import logging
import os
import sys
from collections.abc import Callable
from contextlib import suppress
from dataclasses import replace as dataclass_replace
from functools import partial
from time import monotonic
from typing import Any
from uuid import uuid4

from fastapi import WebSocket, WebSocketDisconnect
from director.qwen_omni import (
    ResponseDone,
    ResponseStarted,
    SessionReady,
    TransportClosed,
    UserSpeechStarted,
    UserTranscript,
)
from director.recap import (
    DEFAULT_FAREWELL_REPLY_SETTLE_SECONDS,
    ApplyFarewellVisualEffect,
    ApplyOmniInstructionsEffect,
    FinishViduSessionEffect,
    FreezeRecapDispatchEffect,
    GenerateFarewellEffect,
    HttpImageEditClient,
    OmniVisualResponseCompleted,
    OmniVisualResponseStarted,
    OmniVisualStateChanged,
    OmniVisualUserTurn,
    PublishFarewellPromptEffect,
    QuiesceRecapEffect,
    R2VReference,
    ReportFarewellFailureEffect,
    SendFarewellOmniEffect,
    SessionFarewellPolicy,
    StopSessionPlaybackEffect,
    WaitForFarewellReplyEffect,
    WaitForOmniIdleEffect,
    build_r2v_append_transition,
    build_r2v_apply_transition,
    build_r2v_pop_all_transition,
    build_r2v_pop_transition,
    build_r2v_replace_all_transition,
    build_r2v_replace_transition,
    fuse_first_frame,
    initialize_omni_visual_routing_state,
    plan_farewell_generation_failed,
    plan_farewell_generation_succeeded,
    plan_first_frame_fusion,
    plan_session_end_start,
    r2v_application_kind,
    reduce_omni_visual_routing,
    route_r2v_reference,
)
from director.recap.clients.omni_providers import provider_capabilities
from director.recap.reference.continuation import LiveReferenceBusy

from .app import FatalPluginError, RecapDispatchGate, bridge, forward_recap
from .body_state_observer import BodyStateObserver
from .browser_protocol import (
    AudioCommand,
    BrowserError,
    BrowserMediaReady,
    BrowserProtocol,
    CancelCommand,
    ClearInputAudioCommand,
    CloseCommand,
    EndSessionCommand,
    FarewellPrompt,
    ImageCommand,
    InterruptCommand,
    LanguageChanged,
    MotionCommand,
    PlaybackTarget,
    PromptOutcome,
    R2VActiveReference,
    R2VReferenceChanged,
    R2VReferenceCommand,
    R2VReferenceDeparture,
    R2VReferencePreparation,
    SessionUpdateCommand,
    TextInputAccepted,
    TextInputCommand,
    TruncateCommand,
    WirePrompt,
)
from .recap_scheduler import RecapSchedulingEngine
from .session_factory import (
    CoreFactory,
    SessionCore,
    build_session,
)
from .vidu_client import (
    ViduInferenceClient,
    ViduReferenceAckTimeout,
    ViduReferenceImage,
)
from .vidu_integration import (
    PromptOutcomeRecord,
    R2VStateDivergenceError,
    ReferenceDepartureRecord,
    SpokenReferenceChange,
    ViduIntegration,
    WirePromptRecord,
)

ViduFactory = Callable[..., ViduInferenceClient]

REPLY_SETTLE_SECONDS = DEFAULT_FAREWELL_REPLY_SETTLE_SECONDS
HANDSHAKE_TIMEOUT_SECONDS = 30.0
MAX_PREPARED_REFERENCES = 6


def _accepts_keyword(call: object, name: str) -> bool:
    """Return whether an injected callable supports a new optional keyword."""
    try:
        parameters = inspect.signature(call).parameters.values()
    except (TypeError, ValueError):
        return False
    return any(
        (parameter.name == name and parameter.kind is not inspect.Parameter.POSITIONAL_ONLY)
        or parameter.kind is inspect.Parameter.VAR_KEYWORD
        for parameter in parameters
    )


logger = logging.getLogger(__name__)

_UNCHANGED_QUEUE_NOTICE = (
    "The committed reference queue already matches this request; nothing was sent."
)
class ReferenceCommandRefused(ValueError):
    """A reference command the session checked and refused before sending anything."""

    def __init__(self, reason: str, message: str) -> None:
        super().__init__(message)
        self.reason = reason


def _refusal_reason(error: Exception) -> str | None:
    """Return the typed refusal reason for a rejected reference request, or `None` on failure, leaving
    the committed queue and session intact."""

    if isinstance(error, ReferenceCommandRefused):
        return error.reason
    if isinstance(error, LiveReferenceBusy):
        return "reference_busy"
    return None


def _active_references(snapshot: Any) -> tuple[R2VActiveReference, ...]:
    """The committed queue in order, each reference with the slot it occupies now."""

    return tuple(
        R2VActiveReference(
            id=layer.id,
            kind=layer.reference.kind,
            application_kind=layer.application_kind,
            semantic_slot=layer.semantic_slot,
        )
        for layer in snapshot.layers
    )


def _fused_first_frame(settings, core, first_frame):
    """Pass the initial frame to the package for optional editing and return its chosen output, keeping
    the session alive if the image model is unreachable."""

    request = plan_first_frame_fusion(
        core.r2v_reference_queue_state,
        core.initial_r2v_routed,
        first_frame.data,
        base_content_type=first_frame.content_type,
    )
    if request is None:
        return first_frame
    client = HttpImageEditClient(
        endpoint=settings.fusion_endpoint,
        model=settings.fusion_model,
        api_key=os.environ.get("DIRECTOR_FUSION_API_KEY", "").strip() or None,
        timeout=settings.fusion_timeout_s,
    )
    started = monotonic()
    try:
        result = fuse_first_frame(request, client)
    except Exception:
        logger.exception("first-frame fusion failed; continuing on the untouched frame")
        return first_frame
    logger.info(
        "fused first frame kind=%s reference=%s elapsed_ms=%d",
        request.kind,
        request.reference_id,
        round((monotonic() - started) * 1000),
    )
    return ViduReferenceImage(content_type="image/png", data=result.image)


def connection_error_message(
    exc: BaseException,
    *,
    source: str,
    vidu_url: str = "",
) -> str:
    if source != "vidu":
        return f"Failed to connect to the dialogue model. Please try again later. Details: {exc}"
    detail = str(exc)
    if (
        isinstance(exc, ConnectionRefusedError)
        or getattr(exc, "errno", None) == 111
        or "Errno 111" in detail
    ):
        return (
            f"Unable to connect to the live service {vidu_url}. Please confirm that the Vidu "
            'inference engine is running and the address is correct, or select "No Live '
            '(Voice Only)" and try again.'
        )
    if getattr(exc, "code", None) == 1013 or "1013" in detail:
        return (
            "The live service is currently in use by another session. Close any other active "
            "sessions and click Apply to try again."
        )
    if isinstance(exc, TimeoutError):
        return (
            f"Connection to the live service {vidu_url} timed out. Please check the service "
            "status and network connection."
        )
    return f"Failed to connect to the live service. Please check {vidu_url}. Details: {detail}"


class ReplyCompletion:
    """Track the specific in-flight provider reply so session teardown waits for the farewell response
    rather than an earlier cancelled reply."""

    def __init__(self) -> None:
        self._active_response_id: str | None = None
        self._idle = asyncio.Event()
        self._idle.set()
        self._awaited_response_id: str | None = None
        self._armed = False
        self._finished = asyncio.Event()

    async def on_event(self, event: object) -> None:
        if isinstance(event, ResponseStarted):
            self._active_response_id = event.response_id
            self._idle.clear()
            if self._armed and self._awaited_response_id is None:
                self._awaited_response_id = event.response_id
            return
        if isinstance(event, ResponseDone):
            if event.response_id in (None, self._active_response_id):
                self._active_response_id = None
                self._idle.set()
            if (
                self._awaited_response_id is not None
                and event.response_id == self._awaited_response_id
            ):
                self._armed = False
                self._finished.set()

    def arm(self) -> None:
        """Watch for the next reply to start, disregarding any already running."""
        self._finished.clear()
        self._awaited_response_id = None
        self._armed = True

    async def wait(self, timeout: float) -> None:
        """Wait for the armed reply to finish. A reply that never starts times out."""
        with suppress(asyncio.TimeoutError):
            await asyncio.wait_for(self._finished.wait(), timeout)

    async def wait_until_idle(self, timeout: float) -> None:
        """Wait until no reply is running, so the next one is not refused."""
        with suppress(asyncio.TimeoutError):
            await asyncio.wait_for(self._idle.wait(), timeout)


class R2VOmniRouting:
    """Adapt Omni events and execute package-owned visual-routing effects."""

    def __init__(self, qwen: Any, visual_state: Any, *, push_on_change: bool = False) -> None:
        self._qwen = qwen
        self._visual_state = visual_state
        self._state = initialize_omni_visual_routing_state(
            qwen.config.instructions,
            push_on_change=push_on_change,
        )

    def _current_visual_state(self) -> Any:
        return self._visual_state() if callable(self._visual_state) else self._visual_state

    async def on_event(self, event: object) -> None:
        if isinstance(event, (SessionReady, UserSpeechStarted)):
            package_event: Any = OmniVisualStateChanged(
                current_instructions=self._qwen.config.instructions,
                visual_state=self._current_visual_state(),
                user_speaking=isinstance(event, UserSpeechStarted),
            )
        elif isinstance(event, UserTranscript) and event.final and event.text.strip():
            package_event = OmniVisualUserTurn(
                turn_id=event.turn_id,
                text=event.text,
                current_instructions=self._qwen.config.instructions,
                visual_state=self._current_visual_state(),
            )
        elif isinstance(event, ResponseStarted):
            package_event = OmniVisualResponseStarted(
                response_id=event.response_id,
                turn_id=event.turn_id,
            )
        elif isinstance(event, ResponseDone):
            package_event = OmniVisualResponseCompleted(
                response_id=event.response_id,
                current_instructions=self._qwen.config.instructions,
            )
        else:
            return
        reduction = reduce_omni_visual_routing(self._state, package_event)
        self._state = reduction.state
        for effect in reduction.effects:
            if not isinstance(effect, ApplyOmniInstructionsEffect):
                raise TypeError(f"unsupported Omni visual effect: {type(effect).__name__}")
            if effect.turn_id is not None:
                self._qwen.stage_response_instructions(
                    turn_id=effect.turn_id,
                    instructions=effect.instructions,
                )
                continue
            current = self._qwen.config
            await self._qwen.update(dataclass_replace(current, instructions=effect.instructions))


class RealtimeSession:
    """Own one browser conversation from handshake through teardown."""

    def __init__(
        self,
        websocket: WebSocket,
        *,
        core_factory: CoreFactory = partial(build_session, describe_first_frame=True),
        vidu_factory: ViduFactory = ViduInferenceClient,
    ) -> None:
        self._websocket = websocket
        self._core_factory = core_factory
        self._vidu_factory = vidu_factory
        self._tasks: set[asyncio.Future[None]] = set()
        self._websocket_closed = False
        self._body_state_observer: BodyStateObserver | None = None

    async def run(self) -> None:
        try:
            handshake, initial_message = await self._read_handshake()
        except WebSocketDisconnect:
            return
        except ValueError as exc:
            logger.warning("Session handshake rejected: %s", exc)
            try:
                await self._websocket.send_json(
                    {"type": "error", "source": "handshake", "message": str(exc)}
                )
            except WebSocketDisconnect:
                pass
            finally:
                await self._close_websocket(code=1008)
            return
        except asyncio.CancelledError:
            await self._close_websocket()
            raise
        try:
            core = await asyncio.wait_for(
                asyncio.to_thread(self._core_factory, handshake),
                timeout=60.0,
            )
        except TimeoutError:
            await self._websocket.send_json(
                {"type": "error", "message": "Session initialization timed out. Retry Apply."}
            )
            await self._close_websocket(code=1011)
            return
        except Exception as exc:
            await self._websocket.send_json(
                {
                    "type": "error",
                    "message": str(exc),
                }
            )
            await self._close_websocket(code=getattr(exc, "close_code", 1011))
            return
        settings = core.settings
        output = BrowserProtocol(
            self._websocket,
            qwen_config=core.qwen.config,
            persona_profile_id=settings.persona_profile_id,
            persona_subject_source=settings.persona_subject_source,
            persona_subject_rejected_reason=settings.persona_subject_rejected_reason,
            persona_context=settings.persona_context,
            omni_behavior_prompt=settings.omni_behavior_prompt,
            omni_default_actions=settings.omni_default_actions,
            omni_system_override=settings.omni_system_override,
            omni_policy_override=settings.omni_policy_override,
            language=settings.language,
            play_qwen_audio_directly=not settings.vidu_enabled,
            reference_message_max_bytes=settings.browser_message_max_bytes,
        )
        vidu: ViduIntegration | None = None
        scheduler = core.scheduler or RecapSchedulingEngine(
            runtime=core.recap,
            prompt_engine=core.engine,
        )

        close_code = 1000
        try:
            await scheduler.start()
            connection_source = settings.omni_provider
            try:
                await core.qwen.connect()
                if settings.vidu_enabled:
                    if settings.vidu_reference_image is None:
                        raise RuntimeError("enabled Vidu Integration has no Reference Image")
                    connection_source = "vidu"
                    vidu_options: dict[str, Any] = {
                        "close_timeout_s": settings.vidu_close_timeout_s
                    }
                    if settings.vidu_connect_timeout_s != 15.0:
                        vidu_options["connect_timeout_s"] = settings.vidu_connect_timeout_s
                    if settings.vidu_input_mode != "live":
                        vidu_options["input_mode"] = settings.vidu_input_mode
                    if settings.vidu_operation_timeout_s != "inherit":
                        vidu_options["operation_timeout_s"] = settings.vidu_operation_timeout_s
                    if settings.vidu_reference_ack_timeout_s != "inherit":
                        vidu_options["reference_ack_timeout_s"] = (
                            settings.vidu_reference_ack_timeout_s
                        )
                    if settings.vidu_is_external:
                        vidu_options["headers"] = settings.vidu_headers
                    vidu_client = self._vidu_factory(settings.vidu_url, **vidu_options)
                    vidu = ViduIntegration(
                        vidu_client,
                        prompt_format=settings.vidu_prompt_format,
                        caption_profile=settings.r2v_caption_profile,
                        caption_window_seconds=settings.caption_window_seconds,
                        reference_settle_timeout_seconds=settings.vidu_close_timeout_s,
                        initial_expression_state=settings.initial_expression_state,
                        prompt_engine=core.engine,
                        resolved_baseline_state=core.r2v_reference_queue_state,
                        placement_chat=core.placement_chat,
                        placement_system_prompt=core.placement_system_prompt,
                    )
                    vidu.add_spoken_reference_observer(
                        partial(
                            self._forward_spoken_reference_change,
                            output=output,
                            vidu=vidu,
                        )
                    )
                    vidu.add_wire_prompt_observer(partial(self._forward_wire_prompt, output=output))
                    vidu.add_prompt_outcome_observer(
                        partial(self._forward_prompt_outcome, output=output)
                    )
                    vidu.add_reference_departure_observer(
                        partial(self._forward_reference_departure, output=output)
                    )
                    first_frame = settings.vidu_reference_image
                    if settings.fusion_enabled and core.initial_r2v_routed is not None:
                        first_frame = await asyncio.to_thread(
                            _fused_first_frame, settings, core, first_frame
                        )
                    await vidu.connect(
                        session_id=f"director-{uuid4().hex}",
                        reference_image=first_frame,
                        initial_prompt=(
                            core.r2v_reference_queue_state.snapshot().initial_prompt
                            if core.r2v_reference_queue_state is not None
                            else core.engine.baseline_video_prompt
                        ),
                    )
                    if vidu.media_ready:
                        await output.on_event(
                            BrowserMediaReady(
                                url=os.environ.get(
                                    "DIRECTOR_VIDEO_MEDIA_PATH", "/video/media"
                                ).strip(),
                                reference_preparation=vidu.reference_preparation,
                            )
                        )
                    queue_provider_setter = getattr(
                        core.engine,
                        "set_r2v_queue_provider",
                        None,
                    )
                    if queue_provider_setter is not None:
                        queue_provider_setter(vidu.get_queue_snapshot)
                    core.recap.set_r2v_queue_provider(vidu.get_queue_snapshot)
                    if core.body_state_observer_config is not None:
                        self._body_state_observer = BodyStateObserver(
                            vidu, core.body_state_observer_config
                        )
                        core.recap.set_body_state_provider(vidu.body_state_text)
                    if core.initial_r2v_routed is not None:
                        if settings.vidu_reference_controls != "append-pop-batch-v1":
                            raise RuntimeError("initial R2V reference requires append-pop-batch-v1")
                        plan = build_r2v_append_transition(
                            vidu.queue_snapshot,
                            core.initial_r2v_routed,
                        )
                        await vidu.mutate_reference_queue(plan)
                    await scheduler.bind_vidu(
                        vidu,
                        image_grounding=settings.recap_image_enabled,
                    )
            except Exception as exc:
                await output.on_event(
                    BrowserError(
                        source=connection_source,
                        message=connection_error_message(
                            exc,
                            source=connection_source,
                            vidu_url=settings.vidu_url,
                        ),
                    )
                )
                close_code = 1011
                return
            reply_done = ReplyCompletion()
            recap_gate = RecapDispatchGate()
            bridge_plugins = [output]
            if vidu is not None:
                bridge_plugins.append(vidu)
            if vidu is not None:
                bridge_plugins.append(
                    R2VOmniRouting(
                        core.qwen,
                        lambda: vidu.live_state,
                        push_on_change=provider_capabilities(
                            core.settings.omni_provider
                        ).instructions_append_only,
                    )
                )
            bridge_plugins.append(reply_done)
            recap_plugins = [vidu] if vidu is not None else []
            reference_failure = asyncio.get_running_loop().create_future()
            self._tasks = {
                reference_failure,
                asyncio.create_task(bridge(core.qwen, core.recap, bridge_plugins)),
                asyncio.create_task(
                    forward_recap(
                        core.recap,
                        output,
                        recap_plugins,
                        gate=recap_gate,
                    )
                ),
                asyncio.create_task(
                    self._receive_client(
                        core=core,
                        output=output,
                        vidu=vidu,
                        reply_done=reply_done,
                        recap_gate=recap_gate,
                        initial_message=initial_message,
                        reference_failure=reference_failure,
                    )
                ),
            }
            if vidu is not None:
                self._tasks.add(
                    asyncio.create_task(
                        self._forward_vidu_media(
                            vidu,
                            output,
                            scheduler=scheduler,
                        )
                    )
                )
            done, _ = await asyncio.wait(
                self._tasks,
                return_when=asyncio.FIRST_COMPLETED,
            )
            for task in done:
                task.result()
            if core.qwen.failure is not None:
                close_code = 1011
        except FatalPluginError as exc:
            if output is not None:
                try:
                    await output.on_event(BrowserError(source=exc.source, message=str(exc)))
                except Exception:
                    logger.warning("failed to report fatal adapter error to browser", exc_info=True)
            raise
        finally:
            active_error = sys.exc_info()[1]
            if active_error is not None and close_code == 1000:
                close_code = 1011
            try:
                await self._teardown(
                    core,
                    output,
                    vidu=vidu,
                    scheduler=scheduler,
                    close_code=close_code,
                )
            except BaseException:
                if active_error is None:
                    raise

    async def _read_handshake(
        self,
    ) -> tuple[dict[str, Any], dict[str, Any] | None]:
        try:
            first_message = await asyncio.wait_for(
                self._websocket.receive_json(),
                timeout=HANDSHAKE_TIMEOUT_SECONDS,
            )
        except asyncio.TimeoutError as exc:
            raise ValueError(
                "Session handshake timed out. Reconnect and send the configuration "
                f"within {HANDSHAKE_TIMEOUT_SECONDS:g} seconds; send {{}} to use defaults."
            ) from exc
        except (ValueError, KeyError) as exc:
            raise ValueError("Session handshake must be a JSON object.") from exc
        if not isinstance(first_message, dict):
            raise ValueError("Session handshake must be a JSON object.")
        if first_message.get("type") is None:
            return first_message, None
        return {}, first_message

    async def _receive_client(
        self,
        *,
        core: SessionCore,
        output: BrowserProtocol,
        vidu: ViduIntegration | None,
        reply_done: ReplyCompletion,
        recap_gate: RecapDispatchGate,
        initial_message: dict[str, Any] | None,
        reference_failure: asyncio.Future[None] | None = None,
    ) -> None:
        reference_task: asyncio.Task[None] | None = None
        reference_cancelled: asyncio.Event | None = None
        receive_task: asyncio.Task[Any] | None = None
        prepared = {}
        preparation_tasks: dict[str, asyncio.Task[None]] = {}
        preparation_lock = asyncio.Lock()

        def schedule_preparation(ref_id, candidate):
            async def prepare():
                try:
                    async with preparation_lock:
                        analyzer = core.r2v_reference_analyzer
                        if analyzer is None:
                            raise ValueError("R2V VLM analyzer is unavailable")
                        analyzed = await asyncio.to_thread(analyzer, candidate)
                        routed = route_r2v_reference(analyzed, intent_text=candidate.user_description)
                        if routed.reference.id != ref_id:
                            raise ValueError("Prepared reference ID does not match the image")
                        await vidu.prepare_reference(routed.reference)
                        prepared[ref_id] = routed
                    await output.on_event(R2VReferencePreparation(ref_id, "ready"))
                except (WebSocketDisconnect, asyncio.CancelledError):
                    raise
                except Exception as exc:
                    logger.warning("R2V preparation failed for %s", ref_id, exc_info=True)
                    await output.on_event(R2VReferencePreparation(ref_id, "failed", message=str(exc) or "Reference preparation failed"))

            job = asyncio.create_task(prepare(), name="realtime-reference-preparation")
            preparation_tasks[ref_id] = job

            def done(task):
                if preparation_tasks.get(ref_id) is task:
                    del preparation_tasks[ref_id]
                if not task.cancelled():
                    task.exception()

            job.add_done_callback(done)

        def report_reference_failure(task: asyncio.Task[None]) -> None:
            if not task.cancelled():
                error = task.exception()
                if (
                    error is not None
                    and reference_failure is not None
                    and not reference_failure.done()
                ):
                    reference_failure.set_exception(error)

        try:
            message = initial_message
            while True:
                receive_task = asyncio.create_task(output.receive(message))
                if reference_task is not None:
                    done, _ = await asyncio.wait(
                        {receive_task, reference_task}, return_when=asyncio.FIRST_COMPLETED
                    )
                    if reference_task in done:
                        reference_task.result()
                        reference_task = None
                        reference_cancelled = None
                command = await receive_task
                receive_task = None
                message = None
                if reference_cancelled is not None and (
                    isinstance(command, EndSessionCommand)
                    or (isinstance(command, InterruptCommand) and command.interrupt_vidu)
                ):
                    reference_cancelled.set()
                if isinstance(command, AudioCommand):
                    await core.qwen.send_audio(command.data)
                elif isinstance(command, ImageCommand):
                    await core.qwen.send_image(command.data)
                elif isinstance(command, ClearInputAudioCommand):
                    await core.qwen.clear_input_audio()
                elif isinstance(command, CancelCommand):
                    await core.qwen.cancel_response()
                elif isinstance(command, TruncateCommand):
                    await core.qwen.truncate_response(
                        item_id=command.item_id,
                        audio_end_ms=command.audio_end_ms,
                    )
                elif isinstance(command, InterruptCommand):
                    await self._stop_playback(core, command.playback)
                    if vidu is not None and command.interrupt_vidu:
                        await vidu.interrupt(stop_action=True)
                elif isinstance(command, SessionUpdateCommand):
                    await core.qwen.update(command.config)
                    if command.language_changed is not None:
                        await output.on_event(LanguageChanged(command.language_changed))
                elif isinstance(command, MotionCommand):
                    try:
                        from director.recap import MotionPermissions

                        current = core.engine.motion_permissions
                        core.engine.set_motion_permissions(
                            MotionPermissions(
                                character_motion=command.changes.get(
                                    "character_motion", current.character_motion
                                ),
                                camera_motion=command.changes.get(
                                    "camera_motion", current.camera_motion
                                ),
                            )
                        )
                    except ValueError as exc:
                        await output.on_event(BrowserError(source="motion", message=str(exc)))
                elif isinstance(command, R2VReferenceCommand):
                    if vidu is None:
                        await output.on_event(
                            BrowserError(
                                source="r2v_reference",
                                message=(
                                    "Live R2V reference updates are unsupported "
                                    "without a Vidu inference boundary"
                                ),
                                reason="live_mode_required",
                            )
                        )
                        continue
                    if core.settings.vidu_reference_controls != "append-pop-batch-v1":
                        await output.on_event(
                            BrowserError(
                                source="r2v_reference",
                                message=(
                                    "Live R2V reference updates require the inference "
                                    "reference.append/pop batch protocol; this Vidu session "
                                    "was left unchanged"
                                ),
                                reason="reference_batch_unsupported",
                            )
                        )
                        continue
                    if command.action in {"prepare", "discard", "send"}:
                        ref_id = command.reference.id if command.reference is not None else command.reference_id
                        active_ids = set(vidu.queue_snapshot.reference_ids)
                        if ref_id in active_ids:
                            if command.action == "send":
                                await output.on_event(R2VReferencePreparation(ref_id, "failed", message="Reference is already active"))
                            continue
                        if command.action == "discard":
                            prepared.pop(ref_id, None)
                            job = preparation_tasks.pop(ref_id, None)
                            if job is not None:
                                job.cancel()
                            await vidu.discard_prepared_reference(ref_id)
                            continue
                        if command.action == "prepare":
                            if ref_id in preparation_tasks:
                                continue
                            if ref_id in prepared:
                                await output.on_event(R2VReferencePreparation(ref_id, "ready"))
                                continue
                            waiting = (prepared.keys() | preparation_tasks.keys()) - active_ids
                            if len(waiting) >= MAX_PREPARED_REFERENCES:
                                await output.on_event(R2VReferencePreparation(ref_id, "failed", message="Reference preparation list is full"))
                                continue
                            schedule_preparation(ref_id, command.reference)
                            continue
                        if ref_id not in prepared:
                            await output.on_event(R2VReferencePreparation(ref_id, "failed", message="Reference is still preparing"))
                            continue
                        commit = partial(
                            self._handle_reference_command, R2VReferenceCommand(action="append"),
                            prepared_route=prepared[ref_id],
                        )
                    else:
                        commit = partial(self._handle_reference_command, command)
                    if reference_task is not None:
                        await output.on_event(
                            BrowserError(
                                source="r2v_reference",
                                message=(
                                    "Reference operation is busy; "
                                    "wait for its result before retrying."
                                ),
                                reason="reference_busy",
                            )
                        )
                        continue
                    reference_cancelled = asyncio.Event()
                    reference_task = asyncio.create_task(
                        commit(
                            core=core,
                            output=output,
                            vidu=vidu,
                            cancelled=reference_cancelled,
                            prepared_assets=prepared,
                        ),
                        name="realtime-reference-command",
                    )
                    reference_task.add_done_callback(report_reference_failure)
                elif isinstance(command, TextInputCommand):
                    try:
                        await self._handle_text_input(
                            command,
                            core=core,
                            output=output,
                            vidu=vidu,
                            reply_done=reply_done,
                        )
                    except Exception as exc:
                        await output.on_event(
                            BrowserError(
                                source="text_input",
                                message=str(exc),
                            )
                        )
                elif isinstance(command, EndSessionCommand):
                    if reference_task is not None:
                        assert vidu is not None
                        await vidu.interrupt(stop_action=True)
                        await reference_task
                        reference_task = None
                        reference_cancelled = None
                    await self._finish_end_session(
                        core=core,
                        output=output,
                        vidu=vidu,
                        reply_done=reply_done,
                        recap_gate=recap_gate,
                        command=command,
                    )
                    return
                elif isinstance(command, CloseCommand):
                    return
        except WebSocketDisconnect:
            return
        except TransportClosed:
            return
        finally:
            children = [task for task in (receive_task, reference_task, *preparation_tasks.values()) if task is not None]
            for task in children:
                task.cancel()
            if children:
                await asyncio.gather(*children, return_exceptions=True)

    async def _handle_reference_command(
        self,
        command: R2VReferenceCommand,
        *,
        core: SessionCore,
        output: BrowserProtocol,
        vidu: ViduIntegration,
        cancelled: asyncio.Event,
        prepared_route=None,
        prepared_assets=None,
    ) -> None:
        """Run one reference instruction while the session keeps receiving audio."""

        intent_id = f"reference-{uuid4().hex}"
        state = vidu.queue_snapshot

        async def removed_references(committed):
            removed = tuple(ref_id for ref_id in state.reference_ids if ref_id not in committed.reference_ids)
            if prepared_assets is None:
                return removed, ()
            if command.action == "append":
                return removed, tuple(ref_id for ref_id in removed if ref_id in prepared_assets)
            for ref_id in removed:
                if prepared_assets.pop(ref_id, None) is not None:
                    try:
                        await vidu.discard_prepared_reference(ref_id)
                    except Exception:
                        logger.debug("Could not release the saved latent for reference %s", ref_id, exc_info=True)
            return removed, ()

        try:
            await vidu.start_reference_intent(intent_id)
            routed = None
            current = None
            decision = None
            if command.action == "pop":
                assert command.reference_id is not None
                try:
                    opening = core.settings.vidu_reference_image
                    plan = build_r2v_pop_transition(
                        state,
                        command.reference_id,
                        opening_image=None if opening is None else opening.data,
                        opening_content_type=None if opening is None else opening.content_type,
                    )
                except KeyError as exc:
                    raise ReferenceCommandRefused(
                        "reference_inactive",
                        f"Reference {command.reference_id!r} is not active; queue unchanged.",
                    ) from exc
            elif command.action == "clear":
                plan = build_r2v_pop_all_transition(state)
            else:
                if prepared_route is not None:
                    routed_batch = [prepared_route]
                else:
                    batch = command.batch
                    if not batch:
                        raise RuntimeError(f"R2V reference.{command.action} requires an image")
                    analyzer = core.r2v_reference_analyzer
                    if analyzer is None:
                        raise RuntimeError("R2V VLM analyzer is unavailable")
                    routed_batch = []
                    for candidate in batch:
                        analyzed = await asyncio.to_thread(analyzer, candidate)
                        if cancelled.is_set():
                            raise RuntimeError("Reference operation cancelled before applying the image.")
                        routed_batch.append(route_r2v_reference(analyzed, intent_text=candidate.user_description))
                routed = routed_batch[-1]
                current = routed.reference
                decision = routed.decision
                if command.action == "append":
                    plan = build_r2v_apply_transition(state, tuple(routed_batch))
                elif command.action == "replace":
                    assert command.replaces is not None
                    plan = build_r2v_replace_transition(
                        state,
                        routed,
                        replaces=command.replaces,
                    )
                else:
                    plan = build_r2v_replace_all_transition(state, routed)

            if cancelled.is_set():
                raise RuntimeError("Reference operation cancelled before applying the image.")
            unchanged = not plan.mutations
            if unchanged:
                applied = None
                await vidu.fail_reference_intent(
                    intent_id,
                    "reference operation already matches committed state",
                )
            else:
                applied = await vidu.mutate_reference_queue(
                    plan,
                    intent_id=intent_id,
                )
            if cancelled.is_set():
                raise RuntimeError("Reference operation interrupted; no remaining steps were sent.")
            committed = vidu.queue_snapshot
            if not unchanged:
                logger.info(
                    "r2v reference committed queue_revision=%d grounding=%r",
                    committed.revision,
                    tuple(
                        (
                            layer.reference.id,
                            layer.reference.kind,
                            layer.semantic_slot,
                            layer.reference.aliases,
                        )
                        for layer in committed.layers
                    ),
                )
            semantic_slot = next(
                (
                    layer.semantic_slot
                    for layer in plan.next_layers
                    if current is not None and layer.reference.id == current.id
                ),
                None,
            )
            intent_status = decision.status if decision is not None else None
            notice = decision.spoken_notice if decision is not None else None
            if unchanged:
                intent_status, notice = "unchanged", _UNCHANGED_QUEUE_NOTICE
            removed, returned = await removed_references(committed)
            await output.on_event(
                R2VReferenceChanged(
                    action=command.action,
                    revision=vidu.queue_revision,
                    reference_id=(current.id if current is not None else command.reference_id),
                    kind=current.kind if current is not None else None,
                    application_kind=(
                        r2v_application_kind(current) if current is not None else None
                    ),
                    intent_status=intent_status,
                    notice=notice,
                    description=(current.description if current is not None else None),
                    confidence=(current.analysis_confidence if current is not None else None),
                    delivery="none" if unchanged else "inference",
                    mode=plan.expected_mode,
                    epoch=applied.epoch if applied is not None else None,
                    chunk_seq=(applied.chunk_seq if applied is not None else None),
                    queue_revision=vidu.queue_revision,
                    active_reference_ids=committed.reference_ids,
                    evicted_reference_ids=removed,
                    returned_reference_ids=returned,
                    semantic_slot=semantic_slot,
                    active_references=_active_references(committed),
                )
            )
        except ViduReferenceAckTimeout as exc:
            await output.on_event(BrowserError(source="r2v_reference", message=str(exc)))
            raise
        except R2VStateDivergenceError as exc:
            await vidu.fail_reference_intent(intent_id, str(exc))
            await output.on_event(
                BrowserError(
                    source="r2v_reference",
                    message=str(exc),
                )
            )
            raise
        except (RuntimeError, ValueError) as exc:
            await vidu.fail_reference_intent(intent_id, str(exc))
            committed = vidu.queue_snapshot
            partial = committed.revision != state.revision
            if partial:
                removed, returned = await removed_references(committed)
                await output.on_event(
                    R2VReferenceChanged(
                        action="sync",
                        revision=committed.revision,
                        queue_revision=committed.revision,
                        active_reference_ids=committed.reference_ids,
                        evicted_reference_ids=removed,
                        returned_reference_ids=returned,
                        mode="r2v" if committed.layers else "i2v",
                        delivery="inference",
                        intent_status="partial",
                        notice="Reference operation stopped; the committed queue is synchronized.",
                        active_references=_active_references(committed),
                    )
                )
            await output.on_event(
                BrowserError(
                    source="r2v_reference",
                    message=str(exc),
                    reason=None if partial else _refusal_reason(exc),
                )
            )

    @staticmethod
    async def _forward_wire_prompt(
        record: WirePromptRecord,
        *,
        output: BrowserProtocol,
    ) -> None:
        """Show the page the prompt the engine read, not the Recap draft of it."""

        await output.on_event(
            WirePrompt(
                revision=record.revision,
                queue_revision=record.queue_revision,
                source=record.source,
                references=record.references,
                encoded=record.encoded,
                trace=record.trace,
            )
        )

    @staticmethod
    async def _forward_prompt_outcome(
        record: PromptOutcomeRecord,
        *,
        output: BrowserProtocol,
    ) -> None:
        await output.on_event(
            PromptOutcome(
                status=record.status,
                revision=record.revision,
                effect_id=record.effect_id,
                queue_revision=record.queue_revision,
                epoch=record.epoch,
                chunk_seq=record.chunk_seq,
                boundary_pts_ms=record.boundary_pts_ms,
            )
        )

    @staticmethod
    async def _forward_reference_departure(
        record: ReferenceDepartureRecord,
        *,
        output: BrowserProtocol,
    ) -> None:
        await output.on_event(
            R2VReferenceDeparture(
                stage=record.stage,
                reference_ids=record.reference_ids,
                boundary_pts_ms=record.boundary_pts_ms,
                budget_seconds=record.budget_seconds,
                reason=record.reason,
            )
        )

    @staticmethod
    async def _forward_spoken_reference_change(
        change: SpokenReferenceChange,
        *,
        output: BrowserProtocol,
        vidu: ViduIntegration,
    ) -> None:
        """Relay a speech-driven queue move the same way an explicit command is relayed."""

        decision = change.decision
        plan = change.plan
        if plan is None:
            await output.on_event(
                R2VReferenceChanged(
                    action="speak",
                    revision=vidu.queue_revision,
                    application_kind=decision.application_kind,
                    intent_status=decision.status,
                    notice=decision.spoken_notice,
                    delivery="prompt-only",
                    mode="r2v",
                )
            )
            return
        moved: dict[str, R2VReference] = {}
        for mutation in plan.mutations:
            if mutation.action == "append" and mutation.reference is not None:
                moved.setdefault(mutation.reference.id, mutation.reference)
        slots = {layer.reference.id: layer.semantic_slot for layer in plan.next_layers}
        evicted = tuple(
            reference_id
            for reference_id in plan.removed_reference_ids
            if reference_id not in plan.expected_reference_ids
        )
        applied = change.applied
        for reference in moved.values() or (None,):
            await output.on_event(
                R2VReferenceChanged(
                    action="move",
                    revision=vidu.queue_revision,
                    reference_id=reference.id if reference is not None else None,
                    kind=reference.kind if reference is not None else None,
                    application_kind=decision.application_kind,
                    intent_status=decision.status,
                    notice=decision.spoken_notice,
                    description=reference.description if reference is not None else None,
                    confidence=reference.analysis_confidence if reference is not None else None,
                    delivery="inference",
                    mode=plan.expected_mode,
                    epoch=applied.epoch if applied is not None else None,
                    chunk_seq=applied.chunk_seq if applied is not None else None,
                    queue_revision=vidu.queue_revision,
                    active_reference_ids=tuple(vidu.queue_snapshot.reference_ids),
                    evicted_reference_ids=evicted,
                    semantic_slot=slots.get(reference.id) if reference is not None else None,
                )
            )

    @staticmethod
    async def _handle_text_input(
        command: TextInputCommand,
        *,
        core: SessionCore,
        output: BrowserProtocol,
        vidu: ViduIntegration | None,
        reply_done: ReplyCompletion,
    ) -> None:
        if command.mode == "conversation":
            await reply_done.wait_until_idle(REPLY_SETTLE_SECONDS)
            turn_id = await core.qwen.send_text(command.text)
            await output.on_event(TextInputAccepted(mode=command.mode, turn_id=turn_id))
            return
        if command.mode == "recap":
            turn_id = core.qwen.reserve_local_turn()
            await core.recap.notify_speech_started(turn_id=turn_id)
            if vidu is not None:
                vidu.note_user_utterance(command.text)
            await output.on_event(UserTranscript(command.text, True, turn_id))
            await core.recap.submit_transcript(turn_id=turn_id, text=command.text)
            await output.on_event(TextInputAccepted(mode=command.mode, turn_id=turn_id))
            return
        if vidu is None:
            raise RuntimeError("direct Vidu prompt requires Live Mode")
        if command.encoded_prompt is None:
            raise RuntimeError("direct Vidu prompt is missing encoded content")
        revision = await vidu.update_encoded_prompt(command.encoded_prompt)
        await output.on_event(
            TextInputAccepted(
                mode=command.mode,
                revision=revision,
                prompt_format=command.prompt_format,
            )
        )

    async def _finish_end_session(
        self,
        *,
        core: SessionCore,
        output: BrowserProtocol,
        vidu: ViduIntegration | None,
        reply_done: ReplyCompletion,
        recap_gate: RecapDispatchGate,
        command: EndSessionCommand,
    ) -> None:
        policy = SessionFarewellPolicy(
            enabled=core.settings.farewell_enabled,
            user_text=core.settings.farewell_user_text,
            omni_instruction=core.settings.farewell_instruction,
            close_delay_seconds=core.settings.farewell_close_delay_s,
            spoken_reply_supported=not provider_capabilities(
                core.settings.omni_provider
            ).instructions_append_only,
        )
        pending = list(
            plan_session_end_start(
                policy,
                item_feedback=getattr(core.recap, "item_feedback", None),
                vidu_enabled=vidu is not None,
            )
        )
        while pending:
            effect = pending.pop(0)
            if isinstance(effect, QuiesceRecapEffect):
                await core.recap.quiesce()
            elif isinstance(effect, FreezeRecapDispatchEffect):
                await recap_gate.freeze()
            elif isinstance(effect, StopSessionPlaybackEffect):
                await self._stop_playback(core, command.playback)
            elif isinstance(effect, GenerateFarewellEffect):
                kwargs = {"mode": effect.mode}
                if _accepts_keyword(core.engine.generate, "item_feedback"):
                    kwargs["item_feedback"] = effect.item_feedback
                try:
                    result = await asyncio.to_thread(
                        core.engine.generate,
                        effect.user_text,
                        **kwargs,
                    )
                    pending[0:0] = plan_farewell_generation_succeeded(
                        policy,
                        result,
                        vidu_enabled=vidu is not None,
                    )
                except Exception as exc:
                    pending[0:0] = plan_farewell_generation_failed(
                        policy,
                        exc,
                        vidu_enabled=vidu is not None,
                    )
            elif isinstance(effect, PublishFarewellPromptEffect):
                await output.on_event(
                    FarewellPrompt(
                        prompt=effect.prompt,
                        changed_segments=list(effect.changed_segments),
                        elapsed_seconds=effect.elapsed_seconds,
                        request_id=effect.request_id,
                    )
                )
            elif isinstance(effect, ApplyFarewellVisualEffect):
                if vidu is not None:
                    try:
                        await vidu.update_prompt(
                            effect.video_prompt,
                            summary=effect.summary,
                        )
                    except Exception as exc:
                        pending.insert(
                            0,
                            ReportFarewellFailureEffect(
                                message=f"farewell recap: {exc}",
                            ),
                        )
            elif isinstance(effect, ReportFarewellFailureEffect):
                await output.on_event(BrowserError(message=effect.message))
            elif isinstance(effect, WaitForOmniIdleEffect):
                await reply_done.wait_until_idle(effect.timeout_seconds)
            elif isinstance(effect, SendFarewellOmniEffect):
                reply_done.arm()
                await core.qwen.create_user_message(effect.instruction)
                await core.qwen.create_response()
            elif isinstance(effect, WaitForFarewellReplyEffect):
                await reply_done.wait(effect.timeout_seconds)
            elif isinstance(effect, FinishViduSessionEffect):
                if vidu is not None:
                    await vidu.finish()
            else:
                raise TypeError(f"unsupported session end effect: {type(effect)!r}")

    @staticmethod
    async def _stop_playback(core: SessionCore, target: PlaybackTarget) -> None:
        if target.cancel_response:
            await core.qwen.cancel_response()
        if target.item_id is not None:
            await core.qwen.truncate_response(
                item_id=target.item_id,
                audio_end_ms=target.audio_end_ms,
            )

    async def _forward_vidu_media(
        self,
        vidu: ViduIntegration,
        output: BrowserProtocol,
        *,
        scheduler: RecapSchedulingEngine,
    ) -> None:
        try:
            async for message in vidu.messages():
                scheduler.observe_media(message)
                if self._body_state_observer is not None:
                    self._body_state_observer.observe_media(message)
        except Exception as exc:
            await output.on_event(BrowserError(message=str(exc), source="vidu"))
            raise

    async def _teardown(
        self,
        core: SessionCore,
        output: BrowserProtocol,
        *,
        vidu: ViduIntegration | None,
        scheduler: RecapSchedulingEngine,
        close_code: int = 1000,
    ) -> None:
        for task in self._tasks:
            task.cancel()
        if self._tasks:
            await asyncio.gather(*self._tasks, return_exceptions=True)

        errors: list[BaseException] = []
        try:
            await output.close()
        except BaseException as exc:
            errors.append(exc)

        close_operations = [core.qwen.close(), scheduler.close()]
        if vidu is not None:
            close_operations.insert(0, vidu.close())
        if self._body_state_observer is not None:
            close_operations.insert(0, self._body_state_observer.close())
        results = await asyncio.gather(*close_operations, return_exceptions=True)
        for result in results:
            if isinstance(result, BaseException):
                errors.append(result)
        try:
            effective_close_code = 1011 if errors and close_code == 1000 else close_code
            await self._close_websocket(code=effective_close_code)
        except BaseException as exc:
            errors.append(exc)
        if errors:
            raise errors[0]

    async def _close_websocket(self, code: int = 1000) -> None:
        if self._websocket_closed:
            return
        self._websocket_closed = True
        try:
            await self._websocket.close(code=code)
        except WebSocketDisconnect:
            return
        except RuntimeError:
            return
