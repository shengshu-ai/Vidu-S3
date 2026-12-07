from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import threading
import time
from collections.abc import (
    AsyncIterator,
    Awaitable,
    Callable,
    Coroutine,
    Iterable,
    Mapping,
    Sequence,
)
from dataclasses import dataclass, field, replace
from typing import Any, Literal, Protocol

from director.qwen_omni import (
    AssistantAudio,
    ResponseDone,
    ResponseStarted,
    UserSpeechStarted,
    UserSpeechStopped,
    UserTranscript,
)
from director.recap import (
    ActionReady,
    ActionRequested,
    ActionStopRequested,
    ApplyPromptEffect,
    ApplyReferenceBoundaryEffect,
    CancelLiveTimerEffect,
    CheckedLiveVisualReduction,
    FacialExpressionConfigured,
    FacialExpressionState,
    LiveIdleElapsed,
    LiveSessionClosed,
    LiveTimerFired,
    LiveVisualReducer,
    LiveVisualState,
    PromptEffectApplied,
    PromptEffectFailed,
    ProvidedPromptReady,
    R2VCaptionProfile,
    R2VIntentDecision,
    R2VMainCachePolicy,
    R2VQueueMutationPlan,
    R2VReferenceLayer,
    R2VReferenceQueueSnapshot,
    R2VReferenceQueueState,
    R2VReferenceReplacement,
    R2VResolvedBaselineState,
    ReferenceBoundaryApplied,
    ReferenceBoundaryFailed,
    ReferenceIntentFailed,
    ReferenceIntentStarted,
    ReferenceSnapshotRequested,
    ScheduleLiveTimerEffect,
    SpeechAudioDrained,
    SpeechAudioStarted,
    SpeechInterrupted,
    SpeechResponseDone,
    SpeechResponseStarted,
    TerminateLiveSessionEffect,
    ViduPromptFormat,
    WaitForAudioDrainEffect,
    adopt_r2v_placement,
    encode_live_prompt_effect,
    live_visual_media_is_current,
    parse_r2v_caption_profile,
    plan_r2v_serial_boundaries,
    plan_spoken_reference_role_change,
    preflight_r2v_serial_boundaries,
    r2v_boundary_target_snapshot,
    r2v_queue_placement_request,
    reduce_live_visual_checked,
    validate_caption_window_seconds,
    withhold_video_prompt_effect,
)
from director.recap.state.body_observation import BodyStateMoment, BodyStateObservation
from director.recap.caption.reference_caption import DEFAULT_R2V_CAPTION_PROFILE, PreparedReferencePrompt
from director.recap.reference.continuation import (
    LiveReferenceBusy,
    ReferenceContinuation,
    reference_busy_decision,
)
from director.recap.runtime import IdleBaseline, RecapError, RecapPrompt, SpeakingBaseline
from director.recap.runtime.session_reducer import (
    BodyStateObserved,
    NativeMediaBoundary,
    ReferenceDepartureFailed,
    ReferenceDepartureMediaObserved,
    current_body_state_sentences,
    end_serial_reference_instruction,
    live_visual_recovery_event,
    prepare_live_reference_boundary_effect,
    prepare_video_prompt_effect,
    reference_departure_failure_reason,
    settled_body_state_moment,
    validate_reference_settle_timeout,
)

from .app import FatalPluginError
from .burst_audio_timeline import BurstTimelineInterrupted
from .vidu_client import (
    ViduMessage,
    ViduPromptApplied,
    ViduPromptFailed,
    ViduPromptOutcome,
    ViduReferenceApplied,
    ViduReferenceFailed,
    ViduReferenceImage,
    ViduReferenceOutcome,
    ViduReferenceQueueAppend,
    ViduReferenceQueueMutation,
    ViduReferenceQueuePop,
)

_PCM_QUEUE_SIZE = 64
_REFERENCE_MEDIA_COMMIT_TIMEOUT_SECONDS = 10.0
PLACEMENT_RESOLVE_TIMEOUT_SECONDS = 4.0
_PCM_BYTES_PER_SECOND = 24000 * 2
_SILENCE_CHUNK_MS = int(os.environ.get("DIRECTOR_VIDU_SILENCE_MS", "100"))
_SILENCE_PCM = b"\x00\x00" * (24000 * _SILENCE_CHUNK_MS // 1000)
_BURST_PCM_BUFFER_BYTES = 20 * _PCM_BYTES_PER_SECOND
_VIDEO_FRAME_COVERAGE_MS = 42
_DEPARTURE_BUDGET_MEMORY = 16
logger = logging.getLogger(__name__)


def _log_outgoing_prompt(
    revision: int,
    *,
    queue_revision: int,
    layers: Iterable[Any],
    source: str,
    encoded: Mapping[str, Any],
) -> tuple[str, ...]:
    """Log every outgoing Vidu prompt revision alongside its active reference queue across both speech
    and reference transports."""

    references = tuple(
        f"{layer.id}:{layer.application_kind}:{layer.semantic_slot}" for layer in layers
    )
    encoded_json = json.dumps(dict(encoded), ensure_ascii=False, sort_keys=True)
    if logger.isEnabledFor(logging.INFO):
        logger.info(
            "vidu prompt revision=%s queue_revision=%s source=%s references=[%s] bytes=%s",
            revision,
            queue_revision,
            source,
            ", ".join(references),
            len(encoded_json),
        )
    if logger.isEnabledFor(logging.DEBUG):
        logger.debug(
            "vidu prompt revision=%s queue_revision=%s source=%s references=[%s] prompt=%s",
            revision,
            queue_revision,
            source,
            ", ".join(references),
            encoded_json,
        )
    return references


class R2VStateDivergenceError(RuntimeError):
    """Inference ACKed a state the package reducer cannot commit."""


class ReferenceDepartureError(RuntimeError):
    """Exception raised when a departing reference fails to complete its exit video window, leaving the
    reference in the committed queue and recording the failure `reason`."""

    def __init__(self, reason: str, *, reference_ids: Sequence[str] = ()) -> None:
        self.reason = reason
        self.reference_ids = tuple(reference_ids)
        departing = ", ".join(self.reference_ids) or "the departing object"
        super().__init__(f"reference departure failed; {departing} kept its reference: {reason}")


_DEPARTURE_ENDING_EVENTS = (
    LiveTimerFired,
    SpeechInterrupted,
    ActionStopRequested,
    PromptEffectApplied,
    PromptEffectFailed,
    ReferenceBoundaryFailed,
    ReferenceDepartureFailed,
)

_REFERENCE_LIFECYCLE_ENDED = "reference lifecycle was interrupted or failed"


def _serial_instruction_cancelled(reason: str) -> RuntimeError:
    return RuntimeError(f"serial reference instruction cancelled: {reason}")


def _native_media_boundary(outcome: ViduPromptApplied) -> NativeMediaBoundary | None:
    """The media position of a native ACK, when the provider stamped its input."""

    pts_ms = getattr(outcome, "boundary_pts_ms", None)
    values = (outcome.epoch, outcome.chunk_seq, pts_ms)
    if any(type(value) is not int or value < 0 for value in values):
        return None
    return NativeMediaBoundary(outcome.epoch, outcome.chunk_seq, pts_ms)


class ViduPort(Protocol):
    async def connect(
        self,
        *,
        session_id: str,
        reference_image: ViduReferenceImage,
        initial_prompt: Mapping[str, Any],
    ) -> None: ...

    async def push_pcm(self, payload: bytes) -> None: ...

    async def update_prompt(
        self,
        revision: int,
        prompt: Mapping[str, Any],
    ) -> None: ...

    async def replace_reference(
        self,
        revision: int,
        *,
        reference_id: str,
        reference_kind: str,
        reference_image: ViduReferenceImage,
        prompt: Mapping[str, Any],
        main_cache_policy: R2VMainCachePolicy,
    ) -> ViduReferenceOutcome: ...

    async def clear_reference(
        self,
        revision: int,
        *,
        prompt: Mapping[str, Any],
        main_cache_policy: R2VMainCachePolicy,
    ) -> ViduReferenceOutcome: ...

    async def mutate_reference_queue(
        self,
        revision: int,
        *,
        mutations: Sequence[ViduReferenceQueueMutation],
        prompt: Mapping[str, Any],
        main_cache_policy: R2VMainCachePolicy,
        base_queue_revision: int,
        expected_queue_revision: int,
    ) -> ViduReferenceOutcome: ...

    async def interrupt(self) -> None: ...

    async def finish(self) -> None: ...

    async def messages(self) -> AsyncIterator[ViduMessage]: ...

    async def prompt_outcomes(self) -> AsyncIterator[ViduPromptOutcome]: ...

    async def close(self) -> None: ...


@dataclass(frozen=True)
class PromptUpdate:
    revision: int
    prompt: Mapping[str, str]
    source_event: object
    summary: str | None = None
    neutral_body: bool = False
    retires_previous_action: bool = False
    queue_revision: int | None = None
    preplanned: bool = False


@dataclass(frozen=True)
class _PreparedPromptSource:
    event: object


class PromptObserver(Protocol):
    async def on_prompt_update(self, update: PromptUpdate) -> None: ...


@dataclass(frozen=True)
class SpokenReferenceChange:
    """What Recap decided one utterance does to the committed queue."""

    decision: R2VIntentDecision
    plan: R2VQueueMutationPlan | None
    applied: ViduReferenceApplied | None


SpokenReferenceObserver = Callable[[SpokenReferenceChange], Awaitable[None]]


@dataclass(frozen=True)
class WirePromptRecord:
    """The prompt one revision actually carried to the engine."""

    revision: int
    queue_revision: int
    source: str
    references: tuple[str, ...]
    encoded: Mapping[str, Any]
    trace: Mapping[str, Any] | None = None


WirePromptObserver = Callable[[WirePromptRecord], Awaitable[None]]


@dataclass(frozen=True)
class PromptOutcomeRecord:
    """One native prompt ACK after the package reducer consumed it; metadata only."""

    status: Literal["applied", "failed"]
    revision: int
    effect_id: str
    queue_revision: int
    epoch: int
    chunk_seq: int
    boundary_pts_ms: int | None = None


PromptOutcomeObserver = Callable[[PromptOutcomeRecord], Awaitable[None]]


@dataclass(frozen=True)
class ReferenceDepartureRecord:
    """Metadata record tracking a departing reference's media window stage (`started`, `acknowledged`,
    `covered`, or `failed`)."""

    stage: Literal["started", "acknowledged", "covered", "failed"]
    effect_id: str
    reference_ids: tuple[str, ...]
    boundary_pts_ms: int | None = None
    budget_seconds: float | None = None
    reason: str | None = None


ReferenceDepartureObserver = Callable[[ReferenceDepartureRecord], Awaitable[None]]
_RECAP_SOURCE_TURNS = 8


@dataclass
class _ReferenceMediaBoundary:
    effect_id: str
    queue_revision: int
    completed: asyncio.Event
    wait_deadline: float | None = None


@dataclass
class _ReferenceContinuationWait:
    continuation: ReferenceContinuation
    ready: asyncio.Future[None]


@dataclass
class _DepartureVideoRun:
    """The latest contiguous native video run of one epoch and queue revision."""

    epoch: int | None = None
    queue_revision: int | None = None
    frame_index: int | None = None
    start_pts_ms: int = 0
    end_pts_ms: int = 0

    def add(self, *, epoch: int, queue_revision: int, frame_index: int, pts_ms: int) -> None:
        contiguous = (
            self.frame_index is not None
            and epoch == self.epoch
            and queue_revision == self.queue_revision
            and frame_index == self.frame_index + 1
        )
        if not contiguous:
            self.epoch, self.queue_revision, self.start_pts_ms = epoch, queue_revision, pts_ms
        self.frame_index = frame_index
        self.end_pts_ms = pts_ms + _VIDEO_FRAME_COVERAGE_MS


@dataclass
class _ReferenceDepartureWait:
    """A departure whose settled clear the reference transport waits for."""

    effect_id: str
    reference_ids: tuple[str, ...]
    released: asyncio.Future[ApplyReferenceBoundaryEffect]
    budget_seconds: float | None = None
    boundary_pts_ms: int | None = None
    run: _DepartureVideoRun = field(default_factory=_DepartureVideoRun)
    acknowledged: bool = False
    covered: bool = False
    reported: bool = False


class ViduIntegration:
    """Transport package reducer effects to one Vidu inference session."""

    def __init__(
        self,
        client: ViduPort,
        *,
        prompt_format: ViduPromptFormat = "json",
        caption_profile: R2VCaptionProfile = DEFAULT_R2V_CAPTION_PROFILE,
        caption_window_seconds: float = 5.0,
        preserve_scene_state: bool = False,
        initial_expression_state: FacialExpressionState | None = None,
        prompt_engine: object | None = None,
        resolved_baseline_state: (R2VResolvedBaselineState | R2VReferenceQueueState | None) = None,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], Any] = asyncio.sleep,
        placement_chat: Callable[[list[dict[str, str]]], str] | None = None,
        placement_timeout_seconds: float = PLACEMENT_RESOLVE_TIMEOUT_SECONDS,
        placement_system_prompt: str | None = None,
        reference_settle_timeout_seconds: float | None = None,
    ) -> None:
        if initial_expression_state is not None and not isinstance(
            initial_expression_state, FacialExpressionState
        ):
            raise TypeError("initial_expression_state must be FacialExpressionState or None")
        self._client = client
        self._burst_input = getattr(client, "input_mode", "live") == "burst"
        self._reference_settle_timeout_seconds = validate_reference_settle_timeout(
            reference_settle_timeout_seconds
        )
        self._prompt_format = prompt_format
        self._caption_profile = parse_r2v_caption_profile(caption_profile)
        self._caption_window_seconds = validate_caption_window_seconds(caption_window_seconds)
        self._initial_expression_state = initial_expression_state or FacialExpressionState()
        self._input_aspect_ratio: float | None = None
        self._preserve_scene_state = preserve_scene_state
        self._prompt_engine = prompt_engine
        self._initial_snapshot = (
            resolved_baseline_state.snapshot()
            if isinstance(resolved_baseline_state, R2VReferenceQueueState)
            else None
        )
        self._state: LiveVisualState | None = None
        self._revision = 0
        self._clock = clock
        self._sleep = sleep
        self._dispatch_lock = asyncio.Lock()
        self._write_lock = asyncio.Lock()
        self._reference_media_boundary: _ReferenceMediaBoundary | None = None
        self._reference_operation: object | None = None
        self._reference_operation_cancelled = False
        self._reference_continuation: _ReferenceContinuationWait | None = None
        self._reference_departure: _ReferenceDepartureWait | None = None
        self._departure_tasks: set[asyncio.Task[None]] = set()
        self._departure_budget_by_effect: dict[str, float | None] = {}
        self._departure_budget_by_revision: dict[int, float | None] = {}
        self._departure_records: list[ReferenceDepartureRecord] = []
        self._departure_flushing = False
        self._closing = False
        self._finishing = False
        self._finish_task: asyncio.Task[None] | None = None
        self._interrupt_tasks: set[asyncio.Task[None]] = set()
        self._event_sequence = 0
        self._prompt_effect_by_revision: dict[int, ApplyPromptEffect] = {}
        self._prompt_source_by_revision: dict[int, object] = {}
        self._timer_tasks: dict[str, asyncio.Task[None]] = {}
        self._outcome_task: asyncio.Task[None] | None = None
        self._prompt_outcome_subscribers: set[
            asyncio.Queue[ViduPromptOutcome | BaseException | None]
        ] = set()
        self._prompt_outcomes_closed = False
        self._prompt_outcome_error: BaseException | None = None
        self._prompt_observers: list[PromptObserver] = []
        self._spoken_reference_observers: list[SpokenReferenceObserver] = []
        self._wire_prompt_observers: list[WirePromptObserver] = []
        self._prompt_outcome_observers: list[PromptOutcomeObserver] = []
        self._reference_departure_observers: list[ReferenceDepartureObserver] = []
        self._recap_sources: dict[int, RecapPrompt] = {}
        self._latest_video_frame: bytes | None = None
        self._frame_lock = threading.Lock()
        self._body_state_conflicts_logged: BodyStateObservation | None = None
        self._latest_media_boundary: NativeMediaBoundary | None = None
        self._pcm_queue: asyncio.Queue[tuple[int, bytes, int] | None] = asyncio.Queue(
            maxsize=_PCM_QUEUE_SIZE
        )
        self._pcm_sender: asyncio.Task[None] | None = None
        self._pcm_changed = asyncio.Event()
        self._pcm_interrupt_epoch = 0
        self._pcm_buffered_bytes = 0
        self._pcm_capacity_error: FatalPluginError | None = None
        self._pcm_sequence = 0
        self._pcm_queue_drops = 0
        self._silence_ms = _SILENCE_CHUNK_MS
        self._silence_pcm = _SILENCE_PCM
        self._pending_pcm: dict[int, int] = {}
        self._pcm_drained: dict[int, asyncio.Event] = {}
        self._pcm_playback: dict[int, tuple[float, float]] = {}
        self._drain_tasks: dict[int, asyncio.Task[None]] = {}
        self._pending_role_user_text: str | None = None
        self._placement_chat = placement_chat
        self._placement_timeout_seconds = float(placement_timeout_seconds)
        self._placement_system_prompt = placement_system_prompt

    def note_user_utterance(self, text: str) -> None:
        """Buffer a user utterance until the reference-relocation check can evaluate it against the
        target action's committed queue snapshot."""

        utterance = str(text or "").strip()
        self._pending_role_user_text = utterance or None

    @property
    def media_ready(self):
        return getattr(self._client, "media_ready", None)

    @property
    def reference_preparation(self) -> bool:
        return bool(getattr(self._client, "reference_preparation", False))

    @property
    def live_state(self) -> LiveVisualState:
        if self._state is None:
            raise RuntimeError("Vidu integration is not connected")
        return self._state

    def _set_live_state(
        self,
        state: LiveVisualState,
        *,
        event: object = None,
        events: Sequence[object] = (),
    ) -> None:
        before = self._state
        self._state = state
        self._track_departure(before, state, tuple(events) or (event,))
        if isinstance(event, ActionStopRequested):
            self._cancel_reference_operation("explicit action stop")
        waiting = self._reference_continuation
        if waiting is not None and before is not None and not waiting.ready.done():
            status = waiting.continuation.observe(before, event, state)
            if status == "ready":
                waiting.ready.set_result(None)
            elif status == "cancelled":
                self._cancel_reference_operation(_REFERENCE_LIFECYCLE_ENDED)
        boundary = self._reference_media_boundary
        pending = state.pending_reference
        if boundary is not None and (pending is None or pending.effect_id != boundary.effect_id):
            boundary.completed.set()

    def _cancel_reference_operation(
        self,
        reason: str,
        *,
        error: Exception | None = None,
        fail_departure: bool = True,
    ) -> None:
        """Cancel the serial instruction; ``fail_departure=False`` leaves a departure to
        the reduction that follows, which reports the reducer's own failure reason."""

        if self._reference_operation is not None:
            self._reference_operation_cancelled = True
        waiting = self._reference_continuation
        if waiting is not None and not waiting.ready.done():
            waiting.ready.set_exception(
                error if error is not None else _serial_instruction_cancelled(reason)
            )
        departure = self._reference_departure
        if departure is not None and fail_departure:
            self._fail_departure_wait(departure, reason, error=error)

    @property
    def queue_snapshot(self) -> R2VReferenceQueueSnapshot:
        return self.live_state.queue_snapshot

    def get_queue_snapshot(self) -> R2VReferenceQueueSnapshot:
        return self.queue_snapshot

    def body_state_moment(self, message: ViduMessage) -> BodyStateMoment | None:
        """Return the settled `(epoch, queue_revision, body_generation)` moment for a stamped video
        frame after the newest ACK boundary, or `None` while motion may continue."""

        state = self._state
        if state is None or self._finishing or self._closing or message.kind != "video":
            return None
        boundary = self._latest_media_boundary
        if boundary is not None and boundary.epoch == message.epoch:
            if message.pts_ms < boundary.pts_ms:
                return None
        native_revision = (
            message.queue_revision if message.queue_revision_inferred is False else None
        )
        return settled_body_state_moment(state, epoch=message.epoch, queue_revision=native_revision)

    def _note_media_boundary(self, boundary: NativeMediaBoundary | None) -> None:
        latest = self._latest_media_boundary
        if boundary is None:
            return
        if latest is None or boundary.epoch != latest.epoch or boundary.pts_ms > latest.pts_ms:
            self._latest_media_boundary = boundary

    async def observe_body_state(self, observation: BodyStateObservation) -> bool:
        """Hand an observed body state to the reducer; whether it was kept as current."""

        if self._state is None:
            return False
        await self._dispatch(
            BodyStateObserved(self._next_event_id("body-state"), observation, self._clock())
        )
        return self._state is not None and self._state.body_observation is observation

    def body_state_text(self) -> str | None:
        """Return the observed per-part body state text for the next Recap turn, or `None` if
        unavailable, reconciling any hand-state mismatch into the committed queue."""

        state = self._state
        if state is None:
            return None
        written = current_body_state_sentences(state)
        if written is None or not written.text:
            return None
        observation = state.body_observation
        if written.conflicts and self._body_state_conflicts_logged is not observation:
            self._body_state_conflicts_logged = observation
            logger.info(
                "observed body state differs from the committed queue: %s",
                "; ".join(written.conflicts),
            )
        if observation is not None:
            logger.info(
                "turn starts from the observed body state queue_revision=%d body_generation=%d "
                "pts_ms=%s: %s",
                observation.queue_revision,
                observation.body_generation,
                observation.pts_ms,
                written.text,
            )
        return written.text

    @property
    def queue_revision(self) -> int:
        return self.queue_snapshot.revision

    async def connect(
        self,
        *,
        session_id: str,
        reference_image: ViduReferenceImage,
        initial_prompt: Mapping[str, Any],
    ) -> None:
        from director.recap.reference.references import r2v_image_aspect

        self._input_aspect_ratio = r2v_image_aspect(reference_image.data)
        if self._input_aspect_ratio is None:
            logger.warning(
                "first frame (%s, %d bytes) has no readable size; the prompt cannot state "
                "its aspect ratio",
                reference_image.content_type,
                len(reference_image.data),
            )
        started = LiveVisualReducer.start(
            session_id,
            initial_prompt,
            queue_snapshot=self._initial_snapshot,
            preserve_scene_state=self._preserve_scene_state,
        )
        if len(started.effects) != 1 or not isinstance(started.effects[0], ApplyPromptEffect):
            raise RuntimeError("package live session start must emit one prompt effect")
        initial_effect = started.effects[0]
        encoded_prompt = self._encode_prompt(initial_effect, started.state)
        self._set_live_state(started.state)
        record = WirePromptRecord(
            revision=0,
            queue_revision=initial_effect.queue_snapshot.revision,
            source="InitialPrompt",
            references=tuple(
                f"{layer.id}:{layer.application_kind}:{layer.semantic_slot}"
                for layer in initial_effect.queue_snapshot.layers
            ),
            encoded=encoded_prompt,
            trace={
                "effect_id": initial_effect.effect_id,
                "effect_prompt": dict(initial_effect.prompt),
                "caption_profile": self._caption_profile,
                "caption_window_seconds": self._caption_window_seconds,
                "first_frame_sha256": hashlib.sha256(reference_image.data).hexdigest(),
                "speech_phase": initial_effect.speech_phase,
                "authority": initial_effect.authority,
                "delivery": "sent",
            },
        )
        try:
            await self._client.connect(
                session_id=session_id,
                reference_image=reference_image,
                initial_prompt=encoded_prompt,
            )
        except BaseException:
            if getattr(self._client, "last_written_prompt_revision", None) == 0:
                await self._notify_wire_prompt_observers(
                    replace(record, trace={**record.trace, "acknowledgement": "unknown"})
                )
            raise
        self._start_pcm_sender()
        self._outcome_task = asyncio.create_task(
            self._pump_prompt_outcomes(), name="vidu-prompt-outcomes"
        )
        await self._notify_wire_prompt_observers(record)
        if self._initial_expression_state.active:
            await self._dispatch(
                FacialExpressionConfigured(
                    self._next_event_id("facial-configure"),
                    self._initial_expression_state,
                    self._clock(),
                )
            )

    def add_prompt_observer(self, observer: PromptObserver) -> None:
        self._prompt_observers.append(observer)

    def add_spoken_reference_observer(self, observer: SpokenReferenceObserver) -> None:
        self._spoken_reference_observers.append(observer)

    def add_wire_prompt_observer(self, observer: WirePromptObserver) -> None:
        self._wire_prompt_observers.append(observer)

    def add_prompt_outcome_observer(self, observer: PromptOutcomeObserver) -> None:
        """Observe each native prompt ACK once the package reducer has consumed it."""

        self._prompt_outcome_observers.append(observer)

    def add_reference_departure_observer(self, observer: ReferenceDepartureObserver) -> None:
        """Observe each stage of a departing object's media window, in order."""

        self._reference_departure_observers.append(observer)

    def get_latest_frame(self) -> bytes | None:
        with self._frame_lock:
            return self._latest_video_frame

    async def on_event(self, event: object) -> None:
        if self._finishing or self._closing:
            return
        if isinstance(event, ResponseStarted):
            await self._dispatch(
                SpeechResponseStarted(
                    event_id=self._next_event_id("speech-start"),
                    response_id=event.response_id,
                    turn_id=event.turn_id,
                    now=self._clock(),
                ),
                source_event=event,
            )
            return
        if isinstance(event, AssistantAudio):
            self._raise_pcm_sender_error()
            try:
                await self._dispatch(
                    SpeechAudioStarted(
                        event_id=self._next_event_id("speech-audio"),
                        response_id=event.response_id,
                        now=self._clock(),
                    ),
                    source_event=event,
                )
            finally:
                if not (self._finishing or self._closing):
                    self._enqueue_assistant_pcm(event.data)
            await asyncio.sleep(0)
            return
        if isinstance(event, ResponseDone):
            await self._dispatch(
                SpeechResponseDone(
                    event_id=self._next_event_id("speech-done"),
                    response_id=event.response_id,
                    now=self._clock(),
                ),
                source_event=event,
            )
            return
        if isinstance(event, UserSpeechStarted):
            await self._interrupt(user_speech=event)
            return
        if isinstance(event, UserSpeechStopped):
            return
        if isinstance(event, UserTranscript):
            if event.final:
                self.note_user_utterance(event.text)
            return
        if isinstance(event, RecapError):
            return
        if isinstance(event, RecapPrompt):
            turn_id = event.turn_id
            if turn_id is None:
                return
            self._remember_recap_source(event)
            prepared_prompt, preplanned = await self._prepare_prompt_for_observers(
                event.video_prompt,
                source_event=event,
            )
            await self._apply_spoken_role_change()
            if turn_id > self.live_state.latest_requested_turn:
                await self._dispatch(
                    ActionRequested(
                        event_id=self._next_event_id("action-request"),
                        turn_id=turn_id,
                        now=self._clock(),
                    ),
                    source_event=event,
                )
            await self._dispatch(
                ActionReady(
                    event_id=self._next_event_id("action-ready"),
                    turn_id=turn_id,
                    prompt=prepared_prompt,
                    queue_revision=(
                        self.queue_revision
                        if event.queue_revision is None
                        else event.queue_revision
                    ),
                    now=self._clock(),
                    accessory_feedback=event.accessory_feedback,
                    item_feedback=event.item_feedback,
                    posture_state=event.posture_state,
                    source_reference_context=event.source_reference_context,
                ),
                source_event=_PreparedPromptSource(event) if preplanned else event,
            )
            return
        if isinstance(event, IdleBaseline):
            await self._dispatch(
                LiveIdleElapsed(
                    event_id=self._next_event_id("idle"),
                    now=self._clock(),
                ),
                source_event=event,
            )
            return
        if isinstance(event, SpeakingBaseline):
            return

    async def update_prompt(
        self,
        prompt: Mapping[str, Any],
        *,
        summary: str | None = None,
    ) -> int:
        """Send a caller-authored prompt."""

        source: object = prompt if summary is None else {"summary": summary}
        await self._dispatch(
            ProvidedPromptReady(
                event_id=self._next_event_id("provided-prompt"),
                prompt=prompt,
                queue_revision=self.queue_revision,
                now=self._clock(),
            ),
            source_event=source,
        )
        return self._revision

    async def update_encoded_prompt(self, prompt: Mapping[str, Any]) -> int:
        """Send a pre-encoded raw `vidu` diagnostics prompt directly over the wire without rewriting or
        caption field validation."""

        async with self._write_lock:
            self._require_accepting_input()
            self._revision += 1
            revision = self._revision
            encoded = dict(prompt)
            references = _log_outgoing_prompt(
                revision,
                queue_revision=self.queue_revision,
                layers=self.live_state.queue_snapshot.layers,
                source="ManualEncodedPrompt",
                encoded=encoded,
            )
            await self._client.update_prompt(revision, encoded)
            record = WirePromptRecord(
                revision=revision,
                queue_revision=self.queue_revision,
                source="ManualEncodedPrompt",
                references=references,
                encoded=encoded,
                trace={"delivery": "sent", "authority": "manual"},
            )
        await self._notify_wire_prompt_observers(record)
        return revision

    async def complete_action(self) -> None:
        """Apply package-owned action recovery without interrupting audio transport."""

        await self._dispatch(
            ActionStopRequested(
                event_id=self._next_event_id("action-completed"),
                now=self._clock(),
            )
        )

    async def mutate_reference_queue(
        self,
        plan: R2VQueueMutationPlan,
        *,
        intent_id: str | None = None,
    ) -> ViduReferenceApplied:
        if plan.base_revision != self.queue_revision:
            raise ValueError(
                "stale R2V queue plan: "
                f"expected base {self.queue_revision}, got {plan.base_revision}"
            )
        return await self._transport_plan(plan, intent_id=intent_id)

    async def prepare_reference(self, reference) -> None:
        if reference.image is None or reference.content_type is None:
            raise ValueError("Reference preparation requires its image")
        await self._client.prepare_reference(reference.id, ViduReferenceImage(reference.content_type, reference.image))

    async def discard_prepared_reference(self, ref_id: str) -> None:
        if self.reference_preparation:
            await self._client.discard_prepared_reference(ref_id)

    async def start_reference_intent(self, intent_id: str) -> None:
        """Tell the package reducer that image/VLM preparation has started."""

        if self._reference_operation is not None:
            raise LiveReferenceBusy("a serial reference instruction is already in progress")
        await self._dispatch(
            ReferenceIntentStarted(
                event_id=self._next_event_id("reference-intent-started"),
                intent_id=intent_id,
                now=self._clock(),
            )
        )

    async def fail_reference_intent(self, intent_id: str, reason: str) -> None:
        """Resolve an intent that failed before a reference boundary was planned."""

        await self._dispatch(
            ReferenceIntentFailed(
                event_id=self._next_event_id("reference-intent-failed"),
                intent_id=intent_id,
                reason=reason,
                now=self._clock(),
            )
        )

    async def recover_transport(
        self,
        reason: str = "Vidu transport reconnected before effect acknowledgement",
    ) -> None:
        """Apply the package-owned recovery plan after a transport reconnect."""

        self._cancel_reference_operation(reason, fail_departure=False)
        self._latest_media_boundary = None
        async with self._dispatch_lock:
            self._require_accepting_input()
            self._state = end_serial_reference_instruction(self.live_state)
            event = live_visual_recovery_event(
                self.live_state,
                event_id=self._next_event_id("transport-recovered"),
                now=self._clock(),
                reason=reason,
            )
            if event is None:
                return
            source = {"transport_recovery": reason}
            checked = self._admit(event)
            self._set_live_state(checked.state, event=event)
            outputs = await self._execute_checked_locked(checked, source_event=source)
        await self._publish_prompt_updates(outputs, notify_prompt_observers=False)

    async def _resolve_unnamed_placement(self, utterance: str) -> None:
        """Query the placement model for an unnamed reference location, leaving the object in place if
        the lookup fails or times out."""

        if self._placement_chat is None:
            return
        request = r2v_queue_placement_request(
            utterance,
            self.queue_snapshot.layers,
            system_prompt=self._placement_system_prompt,
        )
        if request is None:
            return
        messages = [
            {"role": "system", "content": request.system_prompt},
            {"role": "user", "content": request.user_prompt},
        ]
        try:
            content, _usage, _request_id = await asyncio.wait_for(
                asyncio.to_thread(self._placement_chat, messages),
                timeout=self._placement_timeout_seconds,
            )
        except (TimeoutError, asyncio.TimeoutError):
            logger.info("placement resolve timed out after %.1fs", self._placement_timeout_seconds)
            return
        except Exception:
            logger.warning("placement resolve failed", exc_info=True)
            return
        if adopt_r2v_placement(request, str(content or "")) is None:
            logger.info("placement resolve returned no usable placement")

    async def _apply_spoken_role_change(self) -> None:
        """Bind whatever the package decided the last utterance does to the queue."""

        utterance = self._pending_role_user_text
        self._pending_role_user_text = None
        if not utterance or not self.queue_snapshot.layers:
            return
        await self._resolve_unnamed_placement(utterance)
        decision, plan = plan_spoken_reference_role_change(self.queue_snapshot, utterance)
        if decision is None:
            return
        if plan is None:
            if decision.spoken_notice:
                await self._notify_spoken_reference_observers(
                    SpokenReferenceChange(decision=decision, plan=None, applied=None)
                )
            return
        try:
            applied = await self._transport_plan(plan)
        except LiveReferenceBusy:
            await self._notify_spoken_reference_observers(
                SpokenReferenceChange(
                    decision=reference_busy_decision(decision), plan=None, applied=None
                )
            )
            return
        await self._notify_spoken_reference_observers(
            SpokenReferenceChange(decision=decision, plan=plan, applied=applied)
        )

    async def _transport_plan(
        self,
        plan: R2VQueueMutationPlan,
        *,
        action_prompt: Mapping[str, Any] | None = None,
        action_turn_id: int | None = None,
        intent_id: str | None = None,
    ) -> ViduReferenceApplied:
        """Bind one package-planned transition, one mutation per boundary."""

        if self._reference_operation is not None:
            raise LiveReferenceBusy("a serial reference instruction is already in progress")
        operation = object()
        self._reference_operation = operation
        self._reference_operation_cancelled = False
        try:
            snapshot = self.queue_snapshot
            steps = plan_r2v_serial_boundaries(snapshot, plan)
            plans = preflight_r2v_serial_boundaries(snapshot, steps)
            await self._preflight_reference_steps(snapshot, plans)
            applied: ViduReferenceApplied | None = None
            for index, step in enumerate(steps):
                applied = await self._mutate_target(
                    step.target_layers,
                    action_prompt=None if step.instruction_continues else action_prompt,
                    action_turn_id=action_turn_id,
                    intent_id=intent_id,
                    vacated_layers=step.vacated_layers,
                    instruction_continues=step.instruction_continues,
                    reasserted_ids=step.reasserted_ids,
                    reference_replacements=step.reference_replacements,
                    departing_reference_ids=step.departing_reference_ids,
                    current_body_prompt=step.current_body_prompt,
                    wait_for_settle=index + 1 < len(steps),
                    instruction_starts=index == 0,
                )
                if self._reference_operation_cancelled and index + 1 < len(steps):
                    raise RuntimeError(
                        "serial reference instruction cancelled; committed queue kept"
                    )
                intent_id = None
            if applied is None:
                raise ValueError("R2V target snapshot produced no inference mutation")
            return applied
        finally:
            if self._reference_operation is operation:
                self._reference_operation = None

    async def _preflight_reference_steps(
        self,
        snapshot: R2VReferenceQueueSnapshot,
        plans: Sequence[R2VQueueMutationPlan],
    ) -> None:
        """Validate planned reference-step captions against predicted post-ACK queues and session wire
        settings before executing any serial pop."""

        phase = self.live_state.speech.phase
        for index, plan in enumerate(plans):
            target = r2v_boundary_target_snapshot(snapshot, plan)
            effect = ApplyReferenceBoundaryEffect(
                effect_id=f"reference-preflight:{index}", plan=plan, speech_phase=phase
            )
            self._prepare_reference(effect)
            snapshot = target

    async def _mutate_target(
        self,
        target_layers: Sequence[R2VReferenceLayer],
        *,
        action_prompt: Mapping[str, Any] | None = None,
        action_turn_id: int | None = None,
        intent_id: str | None = None,
        vacated_layers: Sequence[R2VReferenceLayer] = (),
        instruction_continues: bool = False,
        reasserted_ids: Sequence[str] = (),
        reference_replacements: Sequence[R2VReferenceReplacement] = (),
        departing_reference_ids: Sequence[str] = (),
        current_body_prompt: Mapping[str, str] | None = None,
        wait_for_settle: bool = False,
        instruction_starts: bool = False,
    ) -> ViduReferenceApplied:
        request = ReferenceSnapshotRequested(
            event_id=self._next_event_id("reference-request"),
            target_layers=tuple(target_layers),
            now=self._clock(),
            action_prompt=action_prompt,
            action_turn_id=action_turn_id,
            intent_id=intent_id,
            vacated_layers=tuple(vacated_layers),
            instruction_continues=instruction_continues,
            reasserted_ids=tuple(reasserted_ids),
            reference_replacements=tuple(reference_replacements),
            departing_reference_ids=tuple(departing_reference_ids),
            current_body_prompt=current_body_prompt,
            serial_step_follows=wait_for_settle,
            instruction_starts=instruction_starts,
        )
        boundary: _ReferenceMediaBoundary | None = None
        waiting: _ReferenceContinuationWait | None = None
        departure: _ReferenceDepartureWait | None = None
        try:
            async with self._dispatch_lock:
                self._require_accepting_input()
                checked = self._admit(request)
                reference_effect = next(
                    (
                        effect
                        for effect in checked.effects
                        if isinstance(effect, ApplyReferenceBoundaryEffect)
                    ),
                    None,
                )
                departure_prompt = next(
                    (
                        effect
                        for effect in checked.effects
                        if isinstance(effect, ApplyPromptEffect) and effect.reference_departure
                    ),
                    None,
                )
                pending = checked.state.pending_reference
                prepared: PreparedReferencePrompt | None = None
                if reference_effect is not None:
                    prepared = self._prepare_reference(reference_effect)
                elif departure_prompt is not None and pending is not None:
                    self._prepare_reference(
                        ApplyReferenceBoundaryEffect(
                            effect_id=pending.effect_id,
                            plan=pending.plan,
                            speech_phase=checked.state.speech.phase,
                            settled=True,
                        )
                    )
                outputs: list[object] = []
                self._set_live_state(checked.state)
                if reference_effect is not None:
                    boundary = _ReferenceMediaBoundary(
                        reference_effect.effect_id,
                        reference_effect.plan.base_revision + 1,
                        asyncio.Event(),
                    )
                    self._reference_media_boundary = boundary
                elif departure_prompt is not None and pending is not None:
                    departure = _ReferenceDepartureWait(
                        pending.effect_id,
                        departure_prompt.reference_departure,
                        asyncio.get_running_loop().create_future(),
                        budget_seconds=self._departure_budget_by_effect.get(
                            departure_prompt.effect_id
                        ),
                    )
                    self._reference_departure = departure
                try:
                    outputs.extend(
                        await self._execute_checked_locked(
                            checked,
                            source_event=request,
                            effects=tuple(
                                effect
                                for effect in checked.effects
                                if effect is not reference_effect
                            ),
                        )
                    )
                except BaseException:
                    if departure is not None:
                        self._reference_departure = None
                        self._roll_back_unsent_reference(departure.effect_id)
                    raise
                if departure is not None:
                    self._record_departure("started", departure)
            await self._publish_prompt_updates(outputs, notify_prompt_observers=False)
            if departure is not None:
                reference_effect, prepared, boundary = await self._release_settled_clear(
                    departure, request
                )
            if reference_effect is None or prepared is None or boundary is None:
                raise ValueError("R2V target snapshot produced no inference mutation")
            try:
                outcome, wire_record, transition_budget = await self._transport_reference_effect(
                    reference_effect, prepared
                )
            except BaseException:
                async with self._dispatch_lock:
                    self._roll_back_unsent_reference(reference_effect.effect_id)
                raise
            if isinstance(outcome, ViduReferenceFailed):
                async with self._dispatch_lock:
                    outputs = await self._dispatch_locked(
                        ReferenceBoundaryFailed(
                            event_id=self._next_event_id("reference-failed"),
                            effect_id=reference_effect.effect_id,
                            reason=str(outcome.reason),
                            now=self._clock(),
                        ),
                        source_event=request,
                    )
                await self._publish_prompt_updates(outputs, notify_prompt_observers=False)
                await self._notify_wire_prompt_observers(wire_record)
                reason = (
                    outcome.reason.get("message") or outcome.reason.get("code") or outcome.reason
                )
                raise RuntimeError(f"Vidu reference update failed: {reason}")
            applied = outcome
            plan = reference_effect.plan
            if (
                applied.action != "batch"
                or applied.mode != plan.expected_mode
                or applied.queue_revision is None
            ):
                boundary.completed.set()
                await self._notify_wire_prompt_observers(wire_record)
                raise R2VStateDivergenceError(
                    "inference reference ACK envelope does not match the package-planned batch"
                )
            try:
                async with self._dispatch_lock:
                    before_ack = self.live_state
                    ack = ReferenceBoundaryApplied(
                        event_id=self._next_event_id("reference-applied"),
                        effect_id=reference_effect.effect_id,
                        queue_revision=applied.queue_revision,
                        active_reference_ids=applied.active_reference_ids,
                        removed_reference_ids=applied.evicted_reference_ids,
                        revision=applied.revision,
                        epoch=applied.epoch,
                        chunk_seq=applied.chunk_seq,
                        now=self._clock(),
                        transition_budget_seconds=transition_budget,
                        reference_settle_timeout_seconds=self._reference_settle_timeout_seconds,
                    )
                    outputs = await self._dispatch_locked(ack, source_event=request)
                    continuation = ReferenceContinuation.after_ack(before_ack, ack, self.live_state)
                    if (
                        wait_for_settle
                        and continuation is not None
                        and not self._reference_operation_cancelled
                        and not self._finishing
                        and not self._closing
                    ):
                        waiting = _ReferenceContinuationWait(
                            continuation, asyncio.get_running_loop().create_future()
                        )
                        self._reference_continuation = waiting
            except ValueError as error:
                boundary.completed.set()
                await self._notify_wire_prompt_observers(wire_record)
                raise R2VStateDivergenceError(
                    "inference applied the reference boundary but the package "
                    "reducer rejected its ACK; the session must stop"
                ) from error
            await self._publish_prompt_updates(outputs, notify_prompt_observers=False)
            await self._publish_prompt_updates(
                [
                    PromptUpdate(
                        revision=applied.revision,
                        prompt=dict(
                            plan.settled_prompt
                            if reference_effect.settled
                            else plan.transition_prompt
                        ),
                        source_event=request,
                        neutral_body=False,
                        queue_revision=applied.queue_revision,
                    ),
                    wire_record,
                ]
            )
            if waiting is not None:
                await waiting.ready
            return applied
        finally:
            if waiting is not None:
                if self._reference_continuation is waiting:
                    self._reference_continuation = None
                if not waiting.ready.done():
                    waiting.ready.cancel()
                elif not waiting.ready.cancelled():
                    waiting.ready.exception()
            if boundary is not None:
                boundary.completed.set()
                if self._reference_media_boundary is boundary:
                    self._reference_media_boundary = None
            if departure is not None:
                self._retire_departure_wait(departure)

    async def _release_settled_clear(
        self, departure: _ReferenceDepartureWait, request: ReferenceSnapshotRequested
    ) -> tuple[ApplyReferenceBoundaryEffect, PreparedReferencePrompt, _ReferenceMediaBoundary]:
        """Wait without holding locks for covering video to release a departure's clear prompt, or mark
        the departure `failed` and raise if no clear is sent."""

        try:
            released = await departure.released
        except BaseException:
            await self._flush_departure_records()
            raise
        try:
            async with self._dispatch_lock:
                self._require_accepting_input()
                state = self.live_state
                pending = state.pending_reference
                if pending is None or pending.effect_id != released.effect_id:
                    raise ReferenceDepartureError(
                        "the departure ended before its clear was sent",
                        reference_ids=departure.reference_ids,
                    )
                effect = replace(released, speech_phase=state.speech.phase)
                prepared = self._prepare_reference(effect)
                boundary = _ReferenceMediaBoundary(
                    effect.effect_id, effect.plan.base_revision + 1, asyncio.Event()
                )
                self._reference_media_boundary = boundary
        except BaseException as error:
            self._record_departure("failed", departure, reason=str(error))
            await self._flush_departure_records()
            raise
        return effect, prepared, boundary

    async def _dispatch(
        self,
        event: object,
        *,
        source_event: object | None = None,
    ) -> list[object]:
        """Reduce, admit and transport one event, then publish after the lock."""

        async with self._dispatch_lock:
            outputs = await self._dispatch_locked(event, source_event=source_event)
        return await self._publish_prompt_updates(outputs)

    async def _dispatch_many(
        self,
        events: Sequence[object],
        *,
        source_event: object | None = None,
    ) -> list[object]:
        async with self._dispatch_lock:
            if self._finishing or self._closing:
                return []
            checked = self._admit_many(events)
            self._set_live_state(checked.state, event=events[-1], events=events)
            outputs = await self._execute_checked_locked(
                checked, source_event=source_event or events[-1]
            )
        return await self._publish_prompt_updates(outputs)

    async def _publish_prompt_updates(
        self, outputs: Sequence[object], *, notify_prompt_observers: bool = True
    ) -> list[object]:
        """Publish prompt updates to business observers and wire tracing after releasing
        `_dispatch_lock` to allow synchronous observer re-entry and non-blocking ACK handling."""

        retained: list[object] = []
        cancelled = False
        try:
            for output in outputs:
                if isinstance(output, PromptUpdate):
                    if notify_prompt_observers:
                        await self._notify_prompt_observers(output)
                elif not isinstance(output, WirePromptRecord):
                    retained.append(output)
        except asyncio.CancelledError:
            cancelled = True
            raise
        finally:
            if not cancelled:
                for output in outputs:
                    if isinstance(output, WirePromptRecord):
                        await self._notify_wire_prompt_observers(output)
                await self._flush_departure_records()
        return retained

    async def _dispatch_locked(
        self,
        event: object,
        *,
        source_event: object | None = None,
        allow_finishing: bool = False,
    ) -> list[object]:
        if self._closing:
            return []
        if self._finishing and not allow_finishing:
            if isinstance(
                event,
                (
                    PromptEffectApplied,
                    PromptEffectFailed,
                    ReferenceBoundaryApplied,
                    ReferenceBoundaryFailed,
                ),
            ):
                self._set_live_state(
                    LiveVisualReducer.reduce(self.live_state, event).state, event=event
                )
            return []
        checked = self._admit(event)
        self._set_live_state(checked.state, event=event)
        return await self._execute_checked_locked(checked, source_event=source_event or event)


    def _encode_prompt(self, effect: ApplyPromptEffect, state: LiveVisualState) -> dict[str, Any]:
        """Validate and encode an outgoing prompt against its candidate `state` and session wire
        settings, capturing any departure exit budget before state installation."""

        options: dict[str, Any] = {
            "prompt_format": self._prompt_format,
            "caption_profile": self._caption_profile,
            "caption_window_seconds": self._caption_window_seconds,
            "input_aspect_ratio": self._input_aspect_ratio,
            "expression_state": state.expression_state,
            "expression_configured_turn": state.expression_configured_turn,
            "expression_turn": state.latest_requested_turn,
        }
        if effect.reference_departure:
            prepared = prepare_video_prompt_effect(effect, **options)
            budgets = self._departure_budget_by_effect
            budgets.pop(effect.effect_id, None)
            budgets[effect.effect_id] = prepared.transition_budget_seconds
            while len(budgets) > _DEPARTURE_BUDGET_MEMORY:
                budgets.pop(next(iter(budgets)))
            return dict(prepared.wire_prompt)
        return encode_live_prompt_effect(effect, **options)

    def _prepare_reference(
        self,
        effect: ApplyReferenceBoundaryEffect,
    ) -> PreparedReferencePrompt:
        """Encode the transition caption paired with one reference batch."""

        return prepare_live_reference_boundary_effect(
            effect,
            prompt_format="markdown",
            caption_profile=self._caption_profile,
            caption_window_seconds=self._caption_window_seconds,
            input_aspect_ratio=self._input_aspect_ratio,
        )

    def _admit(self, event: object) -> CheckedLiveVisualReduction:
        """Reduce one event and encode every prompt it sends before it is installed."""

        return reduce_live_visual_checked(self.live_state, event, encode_prompt=self._encode_prompt)

    def _admit_many(self, events: Sequence[object]) -> CheckedLiveVisualReduction:
        """Admit an ingress burst, encoding each retained prompt against its final state."""

        reduction = LiveVisualReducer.reduce_many(self.live_state, events)
        wires = {
            effect.effect_id: self._encode_prompt(effect, reduction.state)
            for effect in reduction.effects
            if isinstance(effect, ApplyPromptEffect)
        }
        return CheckedLiveVisualReduction(reduction.state, tuple(reduction.effects), wires)

    async def _execute_checked_locked(
        self,
        checked: CheckedLiveVisualReduction,
        *,
        source_event: object,
        effects: Sequence[object] | None = None,
    ) -> list[object]:
        outputs: list[object] = []
        for effect in checked.effects if effects is None else effects:
            outputs.extend(
                await self._execute_effect_locked(
                    effect,
                    source_event=source_event,
                    encoded_prompt=checked.wire_prompts.get(getattr(effect, "effect_id", "")),
                )
            )
        return outputs

    def _roll_back_unsent_reference(self, effect_id: str) -> None:
        """Roll back a reference boundary or departure whose transport write failed, withholding unsent
        prompts and cancelling timers without leaving pending state."""

        before = self.live_state
        event = ReferenceBoundaryFailed(
            event_id=self._next_event_id("reference-failed"),
            effect_id=effect_id,
            reason="reference transport failed",
            now=self._clock(),
        )
        reduction = LiveVisualReducer.reduce(before, event)
        for unsent in tuple(reduction.effects):
            if isinstance(unsent, ApplyPromptEffect):
                reduction = withhold_video_prompt_effect(before, event, reduction, unsent.effect_id)
        self._set_live_state(reduction.state)
        for cancelled in reduction.effects:
            if isinstance(cancelled, CancelLiveTimerEffect):
                self._cancel_timer(cancelled.timer_id)

    def _remember_recap_source(self, event: RecapPrompt) -> None:
        turn_id = event.turn_id
        self._recap_sources.pop(turn_id, None)
        self._recap_sources[turn_id] = event
        while len(self._recap_sources) > _RECAP_SOURCE_TURNS:
            self._recap_sources.pop(next(iter(self._recap_sources)))

    async def _execute_effect_locked(
        self,
        effect: object,
        *,
        source_event: object,
        encoded_prompt: Mapping[str, Any] | None = None,
    ) -> list[object]:
        if isinstance(effect, ApplyPromptEffect):
            update, wire_record = await self._apply_prompt_effect_locked(
                effect, source_event, encoded_prompt=encoded_prompt
            )
            return [update, wire_record]
        if isinstance(effect, ApplyReferenceBoundaryEffect):
            raise RuntimeError(
                "reference effects must execute through the unlocked reference transport boundary"
            )
        if isinstance(effect, ScheduleLiveTimerEffect):
            self._schedule_timer(effect)
            return []
        if isinstance(effect, CancelLiveTimerEffect):
            self._cancel_timer(effect.timer_id)
            return []
        if isinstance(effect, WaitForAudioDrainEffect):
            self._schedule_audio_drain(effect)
            return []
        if isinstance(effect, TerminateLiveSessionEffect):
            return []
        raise TypeError(f"unsupported live visual effect: {type(effect)!r}")

    async def _apply_prompt_effect_locked(
        self,
        effect: ApplyPromptEffect,
        source_event: object,
        *,
        encoded_prompt: Mapping[str, Any] | None = None,
    ) -> tuple[PromptUpdate, WirePromptRecord]:
        if encoded_prompt is None:
            raise RuntimeError(f"prompt effect {effect.effect_id} reached transport unchecked")
        encoded = encoded_prompt
        preplanned = isinstance(source_event, _PreparedPromptSource)
        observer_source = source_event.event if preplanned else source_event
        turn_id, request_id = self._prompt_lineage(effect, observer_source)
        budget = self._departure_budget_by_effect.pop(effect.effect_id, None)
        async with self._write_lock:
            self._revision += 1
            revision = self._revision
            references = _log_outgoing_prompt(
                revision,
                queue_revision=effect.queue_snapshot.revision,
                layers=getattr(effect.queue_snapshot, "layers", ()),
                source=type(source_event).__name__,
                encoded=encoded,
            )
            self._prompt_effect_by_revision[revision] = effect
            self._prompt_source_by_revision[revision] = observer_source
            if effect.reference_departure:
                budgets = self._departure_budget_by_revision
                budgets[revision] = budget
                while len(budgets) > _DEPARTURE_BUDGET_MEMORY:
                    budgets.pop(next(iter(budgets)))
            try:
                await self._client.update_prompt(revision, encoded)
            except BaseException:
                self._prompt_effect_by_revision.pop(revision, None)
                self._prompt_source_by_revision.pop(revision, None)
                self._departure_budget_by_revision.pop(revision, None)
                raise
        trace: dict[str, Any] = {
            "effect_id": effect.effect_id,
            "turn_id": turn_id,
            "request_id": request_id,
            "effect_prompt": dict(effect.prompt),
            "caption_profile": self._caption_profile,
            "caption_window_seconds": self._caption_window_seconds,
            "speech_phase": effect.speech_phase,
            "authority": effect.authority,
            "reason": effect.reason,
            "neutral_body": effect.neutral_body,
            "retires_previous_action": effect.retires_previous_action,
            "released_action": effect.released_action,
            "delivery": "sent",
        }
        if effect.reference_departure:
            trace["reference_departure"] = list(effect.reference_departure)
            trace["transition_budget_seconds"] = budget
        if effect.resend_of is not None:
            trace["resend_of_effect_id"] = effect.resend_of
        return (
            PromptUpdate(
                revision=revision,
                prompt=dict(effect.prompt),
                source_event=observer_source,
                neutral_body=effect.neutral_body,
                retires_previous_action=effect.retires_previous_action,
                queue_revision=effect.queue_snapshot.revision,
                preplanned=preplanned,
            ),
            WirePromptRecord(
                revision=revision,
                queue_revision=effect.queue_snapshot.revision,
                source=type(source_event).__name__,
                references=references,
                encoded=encoded,
                trace=trace,
            ),
        )

    def _prompt_lineage(
        self, effect: ApplyPromptEffect, source: object
    ) -> tuple[int | None, str | None]:
        """Return the originating conversation turn and Recap request for a sent prompt, falling back
        to the installed action's lineage for delayed or resent prompts."""

        turn_id = getattr(source, "turn_id", None)
        request_id = getattr(source, "request_id", None)
        action = self.live_state.action
        if (
            (effect.content_source == "deferred" or effect.resend_of is not None)
            and action.turn_id is not None
            and action.apply_effect_id in (None, effect.effect_id)
        ):
            turn_id = action.turn_id
            recap = self._recap_sources.get(turn_id) if effect.authority == "recap" else None
            request_id = recap.request_id if recap is not None else None
        return turn_id, request_id

    async def _transport_reference_effect(
        self,
        effect: ApplyReferenceBoundaryEffect,
        prepared: PreparedReferencePrompt,
    ) -> tuple[ViduReferenceOutcome, WirePromptRecord, float | None]:
        """Send one boundary with the caption admitted before its request was installed."""

        plan = effect.plan
        mutations: list[ViduReferenceQueueMutation] = []
        for mutation in plan.mutations:
            if mutation.action == "pop":
                assert mutation.reference_id is not None
                mutations.append(ViduReferenceQueuePop(mutation.reference_id))
                continue
            reference = mutation.reference
            assert reference is not None
            if reference.image is None or reference.content_type is None:
                raise ValueError("live R2V reference.append requires image bytes and content_type")
            mutations.append(
                ViduReferenceQueueAppend(
                    reference.id,
                    reference.kind,
                    ViduReferenceImage(reference.content_type, reference.image),
                )
            )
        encoded = dict(prepared.wire_prompt)
        record = None
        try:
            async with self._write_lock:
                self._require_accepting_input()
                self._revision += 1
                revision = self._revision
                references = _log_outgoing_prompt(
                    revision,
                    queue_revision=plan.base_revision + 1,
                    layers=plan.next_layers,
                    source="ReferenceBoundary",
                    encoded=encoded,
                )
                record = WirePromptRecord(
                    revision=revision,
                    queue_revision=plan.base_revision + 1,
                    source="ReferenceBoundary",
                    references=references,
                    encoded=encoded,
                    trace={
                        "effect_id": effect.effect_id,
                        "effect_prompt": dict(
                            plan.settled_prompt if effect.settled else plan.transition_prompt
                        ),
                        "caption_profile": self._caption_profile,
                        "caption_window_seconds": self._caption_window_seconds,
                        "main_cache_policy": plan.main_cache_policy,
                        "transition_budget_seconds": prepared.transition_budget_seconds,
                        **({"settled": True} if effect.settled else {}),
                        "reference_images": [
                            {
                                "reference_id": layer.id,
                                "sha256": (
                                    hashlib.sha256(layer.reference.image).hexdigest()
                                    if layer.reference.image is not None
                                    else None
                                ),
                            }
                            for layer in plan.next_layers
                        ],
                        "speech_phase": effect.speech_phase,
                        "delivery": "sent",
                    },
                )
                outcome = await self._client.mutate_reference_queue(
                    revision,
                    mutations=mutations,
                    prompt=encoded,
                    main_cache_policy=plan.main_cache_policy,
                    base_queue_revision=plan.base_revision,
                    expected_queue_revision=plan.base_revision + 1,
                )
        except BaseException:
            if (
                record is not None
                and getattr(self._client, "last_written_prompt_revision", None) == record.revision
            ):
                await self._notify_wire_prompt_observers(
                    replace(record, trace={**record.trace, "acknowledgement": "unknown"})
                )
            raise
        receipt = {
            "status": "applied" if isinstance(outcome, ViduReferenceApplied) else "failed",
            "revision": outcome.revision,
            **(
                {
                    "epoch": outcome.epoch,
                    "chunk_seq": outcome.chunk_seq,
                    "queue_revision": outcome.queue_revision,
                    "boundary_pts_ms": outcome.boundary_pts_ms,
                }
                if isinstance(outcome, ViduReferenceApplied)
                else {}
            ),
        }
        record = replace(record, trace={**record.trace, "reference_outcome": receipt})
        return outcome, record, prepared.transition_budget_seconds

    def _schedule_audio_drain(self, effect: WaitForAudioDrainEffect) -> None:
        """Schedule audio-drain reporting on a background task outside `_dispatch_lock` so user
        interrupts are not blocked during speech playback."""

        if self._finishing or self._closing:
            return
        generation = effect.speech_generation
        existing = self._drain_tasks.pop(generation, None)
        if existing is not None:
            existing.cancel()
        self._drain_tasks[generation] = asyncio.create_task(
            self._report_audio_drain(effect),
            name=f"vidu-audio-drain:{generation}",
        )

    async def _report_audio_drain(self, effect: WaitForAudioDrainEffect) -> None:
        generation = effect.speech_generation
        try:
            await self._wait_for_pcm_drain(generation)
            if generation != self.live_state.speech.generation:
                return
            await self._dispatch(
                SpeechAudioDrained(
                    event_id=self._next_event_id("speech-drained"),
                    speech_generation=generation,
                    response_id=effect.response_id,
                    now=self._clock(),
                )
            )
        except asyncio.CancelledError:
            raise
        except BaseException:
            logger.warning("audio drain reporting failed", exc_info=True)
        finally:
            if self._drain_tasks.get(generation) is asyncio.current_task():
                self._drain_tasks.pop(generation, None)

    def _cancel_audio_drains(self) -> None:
        for task in list(self._drain_tasks.values()):
            if task is not asyncio.current_task():
                task.cancel()
        self._drain_tasks.clear()
        self._pcm_playback.clear()

    def _schedule_timer(self, effect: ScheduleLiveTimerEffect) -> None:
        if self._finishing or self._closing:
            return
        self._cancel_timer(effect.timer_id)
        self._timer_tasks[effect.timer_id] = asyncio.create_task(
            self._fire_timer(effect),
            name=f"live-visual-timer:{effect.timer_id}",
        )

    async def _fire_timer(self, effect: ScheduleLiveTimerEffect) -> None:
        try:
            while (remaining := effect.deadline - self._clock()) > 0:
                await self._sleep(remaining)
            await self._dispatch(
                LiveTimerFired(
                    event_id=self._next_event_id("timer"),
                    timer_id=effect.timer_id,
                    now=self._clock(),
                )
            )
        except asyncio.CancelledError:
            raise
        except Exception as error:
            waiting = self._reference_continuation
            if waiting is None or waiting.ready.done():
                raise
            self._cancel_reference_operation("reference timer transport failed", error=error)
            async with self._dispatch_lock:
                reduction = LiveVisualReducer.reduce(
                    self.live_state,
                    LiveSessionClosed(self._next_event_id("reference-timer-failed"), str(error)),
                )
                self._set_live_state(reduction.state)
                for cancelled in reduction.effects:
                    if isinstance(cancelled, CancelLiveTimerEffect):
                        self._cancel_timer(cancelled.timer_id)
        finally:
            task = self._timer_tasks.get(effect.timer_id)
            if task is asyncio.current_task():
                self._timer_tasks.pop(effect.timer_id, None)

    def _cancel_timer(self, timer_id: str) -> None:
        task = self._timer_tasks.get(timer_id)
        if task is asyncio.current_task():
            return
        self._timer_tasks.pop(timer_id, None)
        if task is not None:
            task.cancel()

    async def _pump_prompt_outcomes(self) -> None:
        try:
            prompt_outcomes = getattr(self._client, "prompt_outcomes", None)
            if prompt_outcomes is None:
                self._close_prompt_outcomes()
                return
            async for outcome in prompt_outcomes():
                record: PromptOutcomeRecord | None = None
                async with self._dispatch_lock:
                    outputs: list[object] = []
                    effect = self._prompt_effect_by_revision.pop(
                        outcome.revision,
                        None,
                    )
                    source = self._prompt_source_by_revision.pop(
                        outcome.revision,
                        outcome,
                    )
                    budget = self._departure_budget_by_revision.pop(outcome.revision, None)
                    if effect is not None:
                        queue_revision = (
                            effect.queue_snapshot.revision
                            if outcome.queue_revision is None
                            else outcome.queue_revision
                        )
                        if isinstance(outcome, ViduPromptApplied):
                            media_boundary = _native_media_boundary(outcome)
                            self._note_media_boundary(media_boundary)
                            outputs = await self._dispatch_locked(
                                PromptEffectApplied(
                                    event_id=self._next_event_id("prompt-applied"),
                                    effect_id=effect.effect_id,
                                    revision=outcome.revision,
                                    queue_revision=queue_revision,
                                    epoch=outcome.epoch,
                                    chunk_seq=outcome.chunk_seq,
                                    authority=effect.authority,
                                    now=self._clock(),
                                    media_boundary=media_boundary,
                                    transition_budget_seconds=budget,
                                ),
                                source_event=source,
                            )
                            record = PromptOutcomeRecord(
                                "applied",
                                outcome.revision,
                                effect.effect_id,
                                queue_revision,
                                outcome.epoch,
                                outcome.chunk_seq,
                                None if media_boundary is None else media_boundary.pts_ms,
                            )
                        elif isinstance(outcome, ViduPromptFailed):
                            outputs = await self._dispatch_locked(
                                PromptEffectFailed(
                                    event_id=self._next_event_id("prompt-failed"),
                                    effect_id=effect.effect_id,
                                    revision=outcome.revision,
                                    queue_revision=queue_revision,
                                    epoch=outcome.epoch,
                                    chunk_seq=outcome.fallback_chunk_seq,
                                    reason=json.dumps(
                                        dict(outcome.reason),
                                        ensure_ascii=False,
                                        sort_keys=True,
                                    ),
                                    now=self._clock(),
                                ),
                                source_event=source,
                            )
                            record = PromptOutcomeRecord(
                                "failed",
                                outcome.revision,
                                effect.effect_id,
                                queue_revision,
                                outcome.epoch,
                                outcome.fallback_chunk_seq,
                            )
                await self._publish_prompt_updates(outputs)
                if record is not None:
                    await self._notify_prompt_outcome_observers(record)
                self._publish_prompt_outcome(outcome)
        except asyncio.CancelledError:
            raise
        except BaseException as exc:
            self._prompt_outcome_error = exc
            self._publish_prompt_outcome(exc)
        finally:
            self._close_prompt_outcomes()

    def _publish_prompt_outcome(self, outcome: ViduPromptOutcome | BaseException | None) -> None:
        for queue in tuple(self._prompt_outcome_subscribers):
            queue.put_nowait(outcome)

    def _close_prompt_outcomes(self) -> None:
        if self._prompt_outcomes_closed:
            return
        self._prompt_outcomes_closed = True
        self._publish_prompt_outcome(None)

    async def interrupt(self, *, stop_action: bool = False) -> None:
        await self._interrupt(stop_action=stop_action)

    async def _interrupt(
        self, *, stop_action: bool = False, user_speech: UserSpeechStarted | None = None
    ) -> None:
        if self._finishing or self._closing or self.live_state.closed:
            return
        if stop_action:
            self._cancel_reference_operation("explicit interruption", fail_departure=False)
        self._pcm_interrupt_epoch += 1
        self._pcm_changed.set()
        self._discard_queued_pcm()
        self._cancel_audio_drains()
        events: list[object] = [
            SpeechInterrupted(
                event_id=self._next_event_id("speech-interrupted"),
                now=self._clock(),
            ),
        ]
        if stop_action:
            events.append(
                ActionStopRequested(
                    event_id=self._next_event_id("action-stop"),
                    now=self._clock(),
                )
            )
        operation = self._interrupt_basic(events)
        task = asyncio.create_task(operation, name="vidu-interrupt")
        self._interrupt_tasks.add(task)
        try:
            await task
        except asyncio.CancelledError:
            if not self._closing:
                raise
        finally:
            self._interrupt_tasks.discard(task)

    async def _interrupt_basic(self, events: Sequence[object]) -> None:
        if self._finishing or self._closing:
            return
        await self._client.interrupt()
        await self._dispatch_many(events)

    def _track_departure(
        self,
        before: LiveVisualState | None,
        state: LiveVisualState,
        events: Sequence[object],
    ) -> None:
        """Follow the waiting departure through each newly installed state."""

        waiting = self._reference_departure
        if waiting is None or waiting.released.done():
            return
        pending = state.pending_reference
        departure = (
            pending.departure
            if pending is not None and pending.effect_id == waiting.effect_id
            else None
        )
        if departure is None:
            prior = None if before is None else before.pending_reference
            stage = (
                prior.departure.stage
                if prior is not None and prior.departure is not None
                else "awaiting-ack"
            )
            ending = next(
                (item for item in events if isinstance(item, _DEPARTURE_ENDING_EVENTS)),
                events[-1] if events else None,
            )
            self._fail_departure_wait(
                waiting, reference_departure_failure_reason(ending, stage=stage)
            )
        elif departure.stage == "awaiting-media" and not waiting.acknowledged:
            waiting.acknowledged = True
            boundary = departure.boundary
            waiting.boundary_pts_ms = None if boundary is None else boundary.pts_ms
            waiting.budget_seconds = departure.budget_seconds
            self._record_departure("acknowledged", waiting)
            self._judge_departure_video(waiting, state, frame=False)
        elif departure.stage == "media-covered" and not waiting.covered:
            waiting.covered = True
            self._record_departure("covered", waiting)

    def _fail_departure_wait(
        self,
        waiting: _ReferenceDepartureWait,
        reason: str,
        *,
        error: Exception | None = None,
    ) -> None:
        if waiting.released.done():
            return
        waiting.released.set_exception(
            error
            if error is not None
            else ReferenceDepartureError(reason, reference_ids=waiting.reference_ids)
        )
        self._record_departure("failed", waiting, reason=reason if error is None else str(error))

    def _record_departure(
        self,
        stage: Literal["started", "acknowledged", "covered", "failed"],
        waiting: _ReferenceDepartureWait,
        *,
        reason: str | None = None,
    ) -> None:
        record = ReferenceDepartureRecord(
            stage=stage,
            effect_id=waiting.effect_id,
            reference_ids=waiting.reference_ids,
            boundary_pts_ms=waiting.boundary_pts_ms,
            budget_seconds=waiting.budget_seconds,
            reason=reason,
        )
        logger.info(
            "vidu reference departure stage=%s effect_id=%s reference_ids=%s "
            "boundary_pts_ms=%s budget_seconds=%s reason=%s",
            record.stage,
            record.effect_id,
            ",".join(record.reference_ids),
            record.boundary_pts_ms,
            record.budget_seconds,
            record.reason,
        )
        self._departure_records.append(record)

    async def _flush_departure_records(self) -> None:
        """Deliver queued departure stage records in order after releasing the reducer lock, coalescing
        nested calls into the active flush."""

        if self._departure_flushing:
            return
        self._departure_flushing = True
        try:
            while self._departure_records:
                record = self._departure_records.pop(0)
                for observer in self._reference_departure_observers:
                    try:
                        await observer(record)
                    except Exception:
                        logger.warning("reference departure observer failed", exc_info=True)
        finally:
            self._departure_flushing = False

    def _retire_departure_wait(self, departure: _ReferenceDepartureWait) -> None:
        if self._reference_departure is departure:
            self._reference_departure = None
        if not departure.released.done():
            departure.released.cancel()
        elif not departure.released.cancelled():
            departure.released.exception()

    def _observe_departure_video(self, message: ViduMessage) -> None:
        """Non-blockingly extend the active departure's continuous video run using only native frames
        stamped with the committed queue revision and frame index."""

        waiting = self._reference_departure
        state = self._state
        if waiting is None or waiting.reported or waiting.released.done() or state is None:
            return
        if (
            message.queue_revision_inferred is not False
            or message.frame_index is None
            or message.queue_revision is None
            or message.queue_revision != state.queue_snapshot.revision
        ):
            return
        waiting.run.add(
            epoch=message.epoch,
            queue_revision=message.queue_revision,
            frame_index=message.frame_index,
            pts_ms=message.pts_ms,
        )
        self._judge_departure_video(waiting, state, frame=True)

    def _judge_departure_video(
        self, waiting: _ReferenceDepartureWait, state: LiveVisualState, *, frame: bool
    ) -> None:
        """Complete the departure video check once native frames cover the frozen exit budget or a
        frame gap, epoch change, or stop makes coverage impossible."""

        pending = state.pending_reference
        departure = (
            pending.departure
            if pending is not None and pending.effect_id == waiting.effect_id
            else None
        )
        run = waiting.run
        if (
            waiting.reported
            or departure is None
            or departure.stage != "awaiting-media"
            or departure.boundary is None
            or departure.budget_seconds is None
            or run.frame_index is None
        ):
            return
        boundary = departure.boundary
        if run.epoch != boundary.epoch:
            if frame:
                self._report_departure_failure(
                    waiting, "the media epoch changed before the exit was covered"
                )
            return
        if run.start_pts_ms > boundary.pts_ms:
            if frame:
                self._report_departure_failure(
                    waiting, "a video frame gap left the departure boundary uncovered"
                )
            return
        if run.end_pts_ms - boundary.pts_ms >= round(departure.budget_seconds * 1000):
            waiting.reported = True
            self._spawn_departure_task(
                self._observe_departure_media(
                    waiting,
                    ReferenceDepartureMediaObserved(
                        event_id=self._next_event_id("departure-media"),
                        effect_id=waiting.effect_id,
                        epoch=boundary.epoch,
                        queue_revision=state.queue_snapshot.revision,
                        start_pts_ms=run.start_pts_ms,
                        end_pts_ms=run.end_pts_ms,
                        now=self._clock(),
                    ),
                ),
                name="vidu-departure-media",
            )

    def _report_departure_failure(self, waiting: _ReferenceDepartureWait, reason: str) -> None:
        waiting.reported = True
        self._spawn_departure_task(
            self._dispatch_departure_failure(waiting, reason), name="vidu-departure-failed"
        )

    def _spawn_departure_task(self, operation: Coroutine[Any, Any, None], *, name: str) -> None:
        task = asyncio.create_task(operation, name=name)
        self._departure_tasks.add(task)
        task.add_done_callback(self._departure_tasks.discard)

    async def _observe_departure_media(
        self, waiting: _ReferenceDepartureWait, event: ReferenceDepartureMediaObserved
    ) -> None:
        """Reduce one aggregated media observation; its settled clear wakes the transport."""

        outputs: list[object] = []
        try:
            async with self._dispatch_lock:
                if (
                    self._closing
                    or self._finishing
                    or waiting is not self._reference_departure
                    or waiting.released.done()
                ):
                    return
                checked = self._admit(event)
                released = next(
                    (
                        effect
                        for effect in checked.effects
                        if isinstance(effect, ApplyReferenceBoundaryEffect)
                    ),
                    None,
                )
                self._set_live_state(checked.state, event=event)
                outputs = await self._execute_checked_locked(
                    checked,
                    source_event=event,
                    effects=tuple(effect for effect in checked.effects if effect is not released),
                )
                if released is not None and not waiting.released.done():
                    waiting.released.set_result(released)
        except Exception as error:
            logger.warning("reference departure media observation failed", exc_info=True)
            self._fail_departure_wait(waiting, str(error), error=error)
        await self._publish_prompt_updates(outputs)

    async def _dispatch_departure_failure(
        self, waiting: _ReferenceDepartureWait, reason: str
    ) -> None:
        if waiting is not self._reference_departure or waiting.released.done():
            return
        try:
            await self._dispatch(
                ReferenceDepartureFailed(
                    event_id=self._next_event_id("departure-failed"),
                    effect_id=waiting.effect_id,
                    reason=reason,
                    now=self._clock(),
                )
            )
        except Exception as error:
            logger.warning("reference departure failure was not reduced", exc_info=True)
            self._fail_departure_wait(waiting, reason, error=error)

    async def _wait_for_reference_media_commit(self, message: ViduMessage) -> None:
        boundary = self._reference_media_boundary
        state = self.live_state
        pending = state.pending_reference
        if (
            self._closing
            or boundary is None
            or boundary.completed.is_set()
            or pending is None
            or pending.effect_id != boundary.effect_id
            or message.queue_revision != boundary.queue_revision
            or message.queue_revision != pending.target_snapshot.revision
            or message.queue_revision <= state.queue_snapshot.revision
            or message.epoch < state.waterline.epoch
        ):
            return
        loop = asyncio.get_running_loop()
        if boundary.wait_deadline is None:
            boundary.wait_deadline = loop.time() + _REFERENCE_MEDIA_COMMIT_TIMEOUT_SECONDS
        remaining = boundary.wait_deadline - loop.time()
        try:
            await asyncio.wait_for(boundary.completed.wait(), max(0.0, remaining))
        except asyncio.TimeoutError as error:
            raise TimeoutError(
                "timed out waiting for reference media commit "
                f"effect={boundary.effect_id} queue_revision={boundary.queue_revision}"
            ) from error

    async def messages(self) -> AsyncIterator[ViduMessage]:
        async for message in self._client.messages():
            await self._wait_for_reference_media_commit(message)
            if not live_visual_media_is_current(
                self.live_state,
                epoch=message.epoch,
                queue_revision=message.queue_revision,
            ):
                logger.info(
                    "dropping stale Vidu media epoch=%s queue_revision=%s",
                    message.epoch,
                    message.queue_revision,
                )
                continue
            if message.kind == "video":
                with self._frame_lock:
                    self._latest_video_frame = message.payload
                self._observe_departure_video(message)
            yield message

    async def prompt_outcomes(self) -> AsyncIterator[ViduPromptOutcome]:
        """Yield native prompt outcomes emitted after subscription.

        The iterator is a live subscription, not a replay buffer: outcomes emitted
        before the first iteration are not delivered, and nothing accumulates when
        no caller subscribes. Subscribe once before prompting to observe every
        outcome, and close the iterator when done.
        """

        if self._prompt_outcomes_closed:
            if self._prompt_outcome_error is not None:
                raise self._prompt_outcome_error
            return
        queue: asyncio.Queue[ViduPromptOutcome | BaseException | None] = asyncio.Queue()
        self._prompt_outcome_subscribers.add(queue)
        try:
            while True:
                outcome = await queue.get()
                if outcome is None:
                    return
                if isinstance(outcome, BaseException):
                    raise outcome
                yield outcome
        finally:
            self._prompt_outcome_subscribers.discard(queue)

    async def finish(self) -> None:
        if self._finish_task is None:
            if self._closing:
                return
            self._finishing = True
            self._cancel_reference_operation("session finishing")
            self._finish_task = asyncio.create_task(
                self._finish_inputs(), name="vidu-finish-inputs"
            )
        await asyncio.shield(self._finish_task)

    async def _finish_inputs(self) -> None:
        await asyncio.gather(*tuple(self._interrupt_tasks))
        async with self._dispatch_lock:
            outputs: list[object] = []
            timer_tasks = tuple(self._timer_tasks.values())
            drain_tasks = tuple(self._drain_tasks.values())
            for timer_id in tuple(self._timer_tasks):
                self._cancel_timer(timer_id)
            self._cancel_audio_drains()
        await asyncio.gather(*timer_tasks, *drain_tasks, return_exceptions=True)
        await self._publish_prompt_updates(outputs)
        await self._drain_accepted_pcm()
        async with self._write_lock:
            pass
        async with self._dispatch_lock:
            pass
        async with self._write_lock:
            if not self._closing:
                await self._client.finish()

    def _require_accepting_input(self) -> None:
        if self._finishing or self._closing:
            raise RuntimeError("Vidu input is finishing or closed")

    async def _drain_accepted_pcm(self) -> None:
        self._raise_pcm_sender_error()
        joined = asyncio.create_task(self._pcm_queue.join(), name="vidu-finish-pcm")
        try:
            sender = self._pcm_sender
            if sender is not None:
                await asyncio.wait((joined, sender), return_when=asyncio.FIRST_COMPLETED)
                self._raise_pcm_sender_error()
                if sender.done() and not joined.done():
                    raise RuntimeError("PCM sender stopped before draining accepted audio")
            await joined
            self._raise_pcm_sender_error()
        finally:
            if not joined.done():
                joined.cancel()
            await asyncio.gather(joined, return_exceptions=True)

    async def close(self) -> None:
        self._closing = True
        self._close_prompt_outcomes()
        self._pcm_interrupt_epoch += 1
        self._pcm_changed.set()
        self._cancel_reference_operation("session closed")
        if self._reference_media_boundary is not None:
            self._reference_media_boundary.completed.set()
        finish_task = self._finish_task
        if finish_task is not None and finish_task is not asyncio.current_task():
            finish_task.cancel()
        interrupt_tasks = tuple(self._interrupt_tasks)
        for task in interrupt_tasks:
            if task is not asyncio.current_task():
                task.cancel()
        departure_tasks = tuple(self._departure_tasks)
        for task in departure_tasks:
            if task is not asyncio.current_task():
                task.cancel()
        timer_tasks = tuple(self._timer_tasks.values())
        for timer_id in tuple(self._timer_tasks):
            self._cancel_timer(timer_id)
        outcome_task, self._outcome_task = self._outcome_task, None
        if outcome_task is not None:
            outcome_task.cancel()
        drain_tasks = tuple(self._drain_tasks.values())
        self._cancel_audio_drains()
        async with self._dispatch_lock:
            if self._state is not None and not self._state.closed:
                reduction = LiveVisualReducer.reduce(
                    self._state,
                    LiveSessionClosed(
                        event_id=self._next_event_id("session-close"),
                    ),
                )
                self._set_live_state(reduction.state)
            timer_tasks = (*timer_tasks, *self._timer_tasks.values())
            drain_tasks = (*drain_tasks, *self._drain_tasks.values())
            for timer_id in tuple(self._timer_tasks):
                self._cancel_timer(timer_id)
            self._cancel_audio_drains()
        sender, self._pcm_sender = self._pcm_sender, None
        self._discard_queued_pcm()
        if sender is not None:
            sender.cancel()
        await asyncio.gather(
            *(
                task
                for task in (
                    *timer_tasks,
                    *drain_tasks,
                    *interrupt_tasks,
                    *departure_tasks,
                    outcome_task,
                    sender,
                    finish_task,
                )
                if task is not None and task is not asyncio.current_task()
            ),
            return_exceptions=True,
        )
        await self._client.close()

    def _enqueue_assistant_pcm(self, data: bytes) -> None:
        generation = self.live_state.speech.generation
        if self._burst_input:
            self._check_burst_pcm_capacity(len(data))
        if self._pcm_queue.full():
            dropped = self._pcm_queue.get_nowait()
            self._pcm_queue.task_done()
            if dropped is not None:
                self._pcm_finished(dropped[0], len(dropped[1]))
            self._pcm_queue_drops += 1
            if self._pcm_queue_drops == 1 or self._pcm_queue_drops % 100 == 0:
                logger.warning(
                    "Vidu TTS PCM queue full; dropped %d chunk(s) (%d bytes), "
                    "queue=%d,max=%d buffered=%d",
                    self._pcm_queue_drops,
                    len(dropped[1]) if dropped is not None else 0,
                    self._pcm_queue.qsize(),
                    _PCM_QUEUE_SIZE,
                    self._pcm_buffered_bytes,
                )
        self._pcm_queued(generation, len(data))
        self._pcm_queue.put_nowait((generation, data, self._pcm_interrupt_epoch))

    def _start_pcm_sender(self) -> None:
        sender = self._pcm_sender
        if sender is not None and not sender.done():
            return
        self._pcm_sender = asyncio.create_task(
            self._send_pcm_in_order(),
            name="vidu-pcm-sender",
        )
        self._pcm_sender.add_done_callback(lambda _sender: self._pcm_changed.set())

    def _check_burst_pcm_capacity(self, size: int) -> None:
        if self._pcm_queue.full() or size > _BURST_PCM_BUFFER_BYTES - self._pcm_buffered_bytes:
            self._pcm_capacity_error = FatalPluginError(
                "Burst audio buffer capacity exceeded; "
                "the session was stopped to keep memory bounded.",
                source="vidu",
            )
            self._pcm_changed.set()
            raise self._pcm_capacity_error

    async def _send_pcm_in_order(self) -> None:
        while True:
            if self._burst_input:
                item = await self._pcm_queue.get()
            else:
                try:
                    item = await asyncio.wait_for(
                        self._pcm_queue.get(),
                        timeout=self._silence_ms / 1000.0,
                    )
                except asyncio.TimeoutError:
                    self._pcm_changed.set()
                    if self._closing:
                        return
                    try:
                        await self._client.push_pcm(self._silence_pcm)
                    except TimeoutError:
                        if self._closing:
                            return
                        logger.warning("Vidu audio ACK timed out; continuing with the next idle PCM packet")
                    except Exception:
                        if self._closing:
                            return
                        raise
                    continue
            self._pcm_changed.set()
            try:
                if item is None:
                    return
                generation, payload, queued_epoch = item
                if (
                    generation == self.live_state.speech.generation
                    and queued_epoch == self._pcm_interrupt_epoch
                ):
                    interrupt_epoch = self._pcm_interrupt_epoch
                    try:
                        await self._client.push_pcm(payload)
                    except BurstTimelineInterrupted:
                        if (
                            not self._closing
                            and interrupt_epoch == self._pcm_interrupt_epoch
                            and generation == self.live_state.speech.generation
                        ):
                            raise
                    else:
                        self._pcm_sent(generation, len(payload))
            finally:
                if item is not None:
                    self._pcm_finished(item[0], len(item[1]))
                self._pcm_queue.task_done()

    def _discard_queued_pcm(self) -> None:
        while not self._pcm_queue.empty():
            item = self._pcm_queue.get_nowait()
            self._pcm_queue.task_done()
            if item is not None:
                self._pcm_finished(item[0], len(item[1]))
        self._pcm_changed.set()

    def _pcm_queued(self, generation: int, size: int) -> None:
        self._pcm_sequence += 1
        self._pcm_buffered_bytes += size
        self._pending_pcm[generation] = self._pending_pcm.get(generation, 0) + 1
        self._pcm_drained.setdefault(generation, asyncio.Event()).clear()
        self._pcm_changed.set()

    def _pcm_finished(self, generation: int, size: int) -> None:
        self._pcm_changed.set()
        self._pcm_buffered_bytes -= size
        remaining = self._pending_pcm.get(generation, 0) - 1
        if remaining > 0:
            self._pending_pcm[generation] = remaining
            return
        self._pending_pcm.pop(generation, None)
        self._pcm_drained.setdefault(generation, asyncio.Event()).set()

    def _pcm_sent(self, generation: int, size: int) -> None:
        """Record how much speech the renderer has been given, and since when."""

        if self._burst_input:
            return
        started, seconds = self._pcm_playback.get(generation, (self._clock(), 0.0))
        self._pcm_playback[generation] = (started, seconds + size / _PCM_BYTES_PER_SECOND)

    def _playback_remaining(self, generation: int) -> float:
        playback = self._pcm_playback.get(generation)
        if playback is None:
            return 0.0
        started, seconds = playback
        return max(0.0, started + seconds - self._clock())

    async def _wait_for_pcm_drain(self, generation: int) -> None:
        """Wait on the audio timeline until handed-over PCM speech has had time to play out before
        reporting drain."""

        if self._burst_input:
            await self._wait_for_burst_pcm_drain(generation)
            return
        while True:
            if self._pending_pcm.get(generation, 0) > 0:
                await self._pcm_drained.setdefault(generation, asyncio.Event()).wait()
            self._raise_pcm_sender_error()
            remaining = self._playback_remaining(generation)
            if remaining <= 0.0:
                self._pcm_playback.pop(generation, None)
                return
            await self._sleep(remaining)

    async def _wait_for_burst_pcm_drain(self, generation: int) -> None:
        while True:
            self._pcm_changed.clear()
            self._raise_pcm_sender_error()
            if self._closing or generation != self.live_state.speech.generation:
                return
            if self._pending_pcm.get(generation, 0) > 0:
                await self._pcm_changed.wait()
                continue
            sequence = self._pcm_sequence
            await self._client.wait_for_audio_playback()
            self._raise_pcm_sender_error()
            if sequence == self._pcm_sequence and not self._pending_pcm.get(generation, 0):
                return

    def _raise_pcm_sender_error(self) -> None:
        if self._pcm_capacity_error is not None:
            raise self._pcm_capacity_error
        sender = self._pcm_sender
        if sender is None or not sender.done() or sender.cancelled():
            return
        error = sender.exception()
        if error is not None:
            raise error

    async def _notify_prompt_observers(self, update: PromptUpdate) -> None:
        for observer in self._prompt_observers:
            await observer.on_prompt_update(update)

    async def _notify_spoken_reference_observers(self, change: SpokenReferenceChange) -> None:
        for observer in self._spoken_reference_observers:
            await observer(change)

    async def _notify_wire_prompt_observers(self, record: WirePromptRecord) -> None:
        for observer in self._wire_prompt_observers:
            try:
                await observer(record)
            except Exception:
                logger.warning("wire prompt observer failed", exc_info=True)

    async def _notify_prompt_outcome_observers(self, record: PromptOutcomeRecord) -> None:
        for observer in self._prompt_outcome_observers:
            try:
                await observer(record)
            except Exception:
                logger.warning("prompt outcome observer failed", exc_info=True)

    async def _prepare_prompt_for_observers(
        self,
        prompt: Mapping[str, Any],
        *,
        source_event: object,
    ) -> tuple[dict[str, str], bool]:
        prepared = {str(key): str(value) for key, value in prompt.items()}
        preplanned = False
        for observer in self._prompt_observers:
            prepare_prompt = getattr(observer, "prepare_prompt", None)
            if prepare_prompt is None:
                continue
            preplanned = True
            candidate = await prepare_prompt(
                PromptUpdate(
                    revision=0,
                    prompt=prepared,
                    source_event=source_event,
                    queue_revision=self.queue_revision,
                )
            )
            prepared = {str(key): str(value) for key, value in candidate.items()}
        return prepared, preplanned

    def _next_event_id(self, prefix: str) -> str:
        self._event_sequence += 1
        return f"{prefix}:{self._event_sequence}"
