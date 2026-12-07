from __future__ import annotations

import asyncio
import inspect
import logging
import re
from collections.abc import AsyncIterator, Callable, Mapping
from contextlib import suppress
from dataclasses import dataclass
from enum import Enum, auto
from typing import Any, Protocol, cast

from ..state.accessories import AccessoryFeedback, apply_active_accessory_state
from ..prompts.baseline_input import normalize_visual_baseline
from ..state.posture import BodyPostureState
from ..engine import ItemFeedback, clean_marked_subject, parse_marked, rebuild_clean
from ..caption.document import compose_video_prompt, normalize_baseline
from ..reference.queue import R2VReferenceLayer, R2VReferenceQueueSnapshot, R2VReferenceQueueState
from ..reference.references import R2VResolvedBaselineState, remove_initial_visual_props
from .session_reducer import rebase_turn_item_feedback, reference_owned_accessory_feedback
from .stage_diagnostics import (
    degraded_stages,
    sanitize_rejected_subject,
    sanitize_stage_errors,
    stage_status_text,
)
from .config import RecapRuntimeConfig
from .events import (
    IdleBaseline,
    RecapError,
    RecapEvent,
    RecapPrompt,
    SpeakingBaseline,
)
from .scheduling import Clock, RepeatingIdleTimer, SystemClock
from .scheduling import TurnSequencer

logger = logging.getLogger(__name__)

_END = object()


_REFERENCE_CHANGED = "reference_changed"


class _RuntimePhase(Enum):
    CREATED = auto()
    RUNNING = auto()
    QUIESCED = auto()
    CLOSED = auto()


@dataclass(frozen=True)
class _AccessorySource:
    """The committed queue a turn's accessory input was aligned with."""

    revision: int
    layers: tuple[R2VReferenceLayer, ...]
    feedback: AccessoryFeedback


@dataclass(frozen=True)
class _QueuedEvent:
    event: RecapEvent
    epoch: int
    turn_id: int | None = None
    idle_revision: int | None = None
    baseline_revision: int | None = None
    commits_item_feedback: bool = False
    item_feedback: ItemFeedback | None = None
    accessory_feedback: AccessoryFeedback | None = None
    posture_state: BodyPostureState | None = None
    previous_action_before: str | None = None
    previous_action_after: str | None = None
    revision_independent: bool = False
    accessory_source: _AccessorySource | None = None


def _stage_text(value: Any) -> str:
    return "" if value is None else str(value).strip()


def _baseline_video_prompt(baseline: Mapping[str, Any] | str) -> dict[str, str]:
    document = normalize_baseline(baseline)
    return compose_video_prompt(document, clean_marked_subject(document["Subject"]))


def _baseline_without_holding(baseline: Mapping[str, Any] | str) -> dict[str, str]:
    """Return a baseline without canonical or image-derived held-object state."""
    document = normalize_baseline(baseline)
    segments, kinds = parse_marked(document["Subject"])
    if not segments:
        subject = remove_initial_visual_props(document["Subject"])
    else:
        retained = {}
        for number, text in segments.items():
            if kinds.get(number) == "H":
                continue
            cleaned = remove_initial_visual_props(text)
            if cleaned:
                retained[number] = cleaned
        subject = rebuild_clean(retained)
    if not subject:
        subject = "The same subject remains visible with both hands empty."
    return compose_video_prompt(document, subject)


class RecapEngineProtocol(Protocol):
    """Structural type for ``director.recap.RecapEngine`` so callers can inject fakes."""

    def generate(
        self,
        user_speech: str,
        *,
        item_feedback: ItemFeedback | None,
        accessory_feedback: AccessoryFeedback | None,
    ) -> Mapping[str, Any]: ...


class RecapRuntime:
    def __init__(
        self,
        *,
        engine: RecapEngineProtocol,
        visual_baseline: Mapping[str, Any] | str,
        resolved_baseline_state: (R2VResolvedBaselineState | R2VReferenceQueueState | None) = None,
        config: RecapRuntimeConfig | None = None,
        clock: Clock | None = None,
    ) -> None:
        self._engine = engine
        normalized_visual = normalize_visual_baseline(visual_baseline)
        self._visual_baseline = _baseline_video_prompt(normalized_visual)
        self._resolved_baseline_state = resolved_baseline_state
        self._r2v_queue_provider: (
            Callable[[], R2VReferenceQueueSnapshot | R2VReferenceQueueState | None] | None
        ) = None
        self._config = config or RecapRuntimeConfig()
        self._clock = clock or SystemClock()
        self._events: asyncio.Queue[_QueuedEvent | object] | None = None
        self._sequencer = TurnSequencer()
        self._tasks: set[asyncio.Task[None]] = set()
        self._sync_engine_tasks: set[asyncio.Task[Mapping[str, Any]]] = set()
        self._last_submitted_turn = 0
        self._latest_observed_turn = 0
        self._item_feedback: ItemFeedback | None = None
        self._item_feedback_baseline_revision: int | None = None
        self._engine_accepts_item_feedback = self._accepts_keyword(
            self._engine.generate, "item_feedback", allow_var_keyword=True
        )
        self._accessory_feedback = AccessoryFeedback()
        self._accessory_source: _AccessorySource | None = None
        self._engine_accepts_accessory_feedback = self._accepts_keyword(
            self._engine.generate, "accessory_feedback", allow_var_keyword=True
        )
        self._posture_state = BodyPostureState()
        self._engine_accepts_posture_state = self._accepts_keyword(
            self._engine.generate, "posture_state", allow_var_keyword=True
        )
        self._engine_accepts_turn_id = self._accepts_keyword(
            self._engine.generate, "turn_id", explicit_parameter_only=True
        )
        self._engine_accepts_body_state = self._accepts_keyword(
            self._engine.generate, "current_body_state", explicit_parameter_only=True
        )
        self._body_state_provider: Callable[[], str | None] | None = None
        self._item_feedback_tail: asyncio.Task[None] | None = None
        self._phase = _RuntimePhase.CREATED
        self._epoch = 0
        self._idle_revision = 0
        self._started = False
        self._quiesce_task: asyncio.Task[None] | None = None
        self._close_task: asyncio.Task[None] | None = None
        self._stream_finished = False
        self._idle = RepeatingIdleTimer(
            interval=self._config.idle_seconds,
            repeat=self._config.repeat_idle,
            callback=self._emit_idle,
            clock=self._clock,
        )

    @property
    def item_feedback(self) -> ItemFeedback | None:
        """The latest delivered prompt's feedback, or ``None`` before the first one."""
        return self._item_feedback

    @property
    def accessory_feedback(self) -> AccessoryFeedback:
        """The accessory state the next turn starts from (see _committed_accessory_feedback)."""
        return self._committed_accessory_feedback()

    async def start(self) -> None:
        if self._phase is _RuntimePhase.CLOSED:
            raise RuntimeError("runtime is closed")
        if self._phase is _RuntimePhase.QUIESCED:
            raise RuntimeError("runtime is quiesced")
        if self._phase is _RuntimePhase.RUNNING:
            return
        self._phase = _RuntimePhase.RUNNING
        self._started = True
        resolved_state = self._current_resolved_baseline_state()
        visual_baseline = (
            resolved_state.prompt() if resolved_state is not None else self._visual_baseline
        )
        self._queue_event(
            SpeakingBaseline(
                subject=visual_baseline["Subject"],
                video_prompt=visual_baseline,
                emitted_at=self._clock.monotonic(),
            ),
            epoch=self._epoch,
            baseline_revision=self._baseline_revision(),
        )
        self._reset_idle()

    async def submit_transcript(self, *, turn_id: int, text: str) -> None:
        if not self._accepts_input():
            return
        if turn_id <= self._last_submitted_turn:
            raise ValueError(
                f"turn_id must be strictly increasing; got {turn_id} "
                f"after {self._last_submitted_turn}"
            )
        if turn_id < self._latest_observed_turn:
            raise ValueError(
                f"turn_id {turn_id} is older than observed turn {self._latest_observed_turn}"
            )
        self._last_submitted_turn = turn_id
        self._latest_observed_turn = max(self._latest_observed_turn, turn_id)
        epoch = self._epoch
        baseline_revision = self._baseline_revision()

        normalized = text.strip()
        if not normalized:
            return

        feedback_predecessor = (
            self._item_feedback_tail
            if (self._engine_accepts_item_feedback or self._engine_accepts_accessory_feedback)
            else None
        )
        task = asyncio.create_task(
            self._run_recap(
                turn_id=turn_id,
                text=normalized,
                epoch=epoch,
                baseline_revision=baseline_revision,
                feedback_predecessor=feedback_predecessor,
            ),
            name=f"recap-turn-{turn_id}",
        )
        if self._engine_accepts_item_feedback or self._engine_accepts_accessory_feedback:
            self._item_feedback_tail = task
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        logger.info(
            "recap turn %d submitted baseline_revision=%s epoch=%d",
            turn_id,
            baseline_revision,
            epoch,
        )

    async def notify_speech_started(self, *, turn_id: int | None = None) -> None:
        """Cancel older in-flight turns and suppress idle baseline output when new user speech begins."""
        if not self._accepts_input():
            return
        if turn_id is not None:
            if isinstance(turn_id, bool) or not isinstance(turn_id, int) or turn_id <= 0:
                raise ValueError(f"turn_id must be a positive integer; got {turn_id!r}")
            self._latest_observed_turn = max(self._latest_observed_turn, turn_id)
        self._reset_idle()

    async def events(self) -> AsyncIterator[RecapEvent]:
        if not self._started:
            raise RuntimeError("start() must be called before events()")
        events = self._event_queue()
        while True:
            queued = await events.get()
            if queued is _END:
                break
            event = cast(_QueuedEvent, queued)
            stale_reason = self._queued_stale_reason(event)
            if stale_reason is not None:
                if event.turn_id is not None and isinstance(event.event, (RecapPrompt, RecapError)):
                    self._log_discarded(
                        event.turn_id,
                        epoch=event.epoch,
                        baseline_revision=event.baseline_revision,
                        reason=stale_reason,
                    )
                if (
                    event.previous_action_before is not None
                    and self._engine_previous_action() == event.previous_action_after
                ):
                    self._restore_previous_action(event.previous_action_before)
                if stale_reason == "baseline_revision" and isinstance(event.event, RecapPrompt):
                    logger.info(
                        "recap turn %d reported reason=%s", event.event.turn_id, _REFERENCE_CHANGED
                    )
                    yield self._reference_changed_error(event.event.turn_id)
                continue
            if event.commits_item_feedback:
                item_feedback = event.item_feedback
                feedback_revision = event.baseline_revision
                if not self._baseline_revision_is_current(event.baseline_revision):
                    item_feedback = self._rebased_delivered_item_feedback(event)
                    feedback_revision = self._baseline_revision()
                self._item_feedback = None if self._queue_owns_object_state() else item_feedback
                self._item_feedback_baseline_revision = (
                    feedback_revision
                    if self._item_feedback is not None
                    and self._item_feedback.reference_id is not None
                    else None
                )
                if event.posture_state is not None:
                    self._posture_state = event.posture_state
                if event.accessory_feedback is not None:
                    self._accessory_feedback = event.accessory_feedback
                    self._accessory_source = event.accessory_source
                    if (
                        self._r2v_queue_provider is None
                        and self._resolved_baseline_state is not None
                    ):
                        self._resolved_baseline_state.set_accessory_feedback(
                            event.accessory_feedback
                        )
                self._reset_idle()
            yield event.event

    async def quiesce(self) -> None:
        """Permanently stop ordinary turn and idle-baseline generation while leaving the event stream
        open for terminal flows."""
        if self._phase is _RuntimePhase.CREATED:
            raise RuntimeError("start() must be called before quiesce()")
        if self._phase is _RuntimePhase.CLOSED:
            return
        if self._phase is _RuntimePhase.QUIESCED:
            quiesce_task = self._quiesce_task
            if quiesce_task is not None:
                await asyncio.shield(quiesce_task)
            return

        self._phase = _RuntimePhase.QUIESCED
        self._epoch += 1
        tasks = self._cancel_turn_tasks()
        self._quiesce_task = asyncio.create_task(
            self._stop_background_work(tasks),
            name="recap-quiesce",
        )
        await asyncio.shield(self._quiesce_task)

    async def close(self) -> None:
        if self._phase is _RuntimePhase.CLOSED:
            close_task = self._close_task
            if close_task is not None:
                await asyncio.shield(close_task)
            return
        self._phase = _RuntimePhase.CLOSED
        self._epoch += 1
        tasks = self._cancel_turn_tasks()
        quiesce_task = self._quiesce_task
        self._close_task = asyncio.create_task(
            self._finish_close(tasks, quiesce_task),
            name="recap-close",
        )
        await asyncio.shield(self._close_task)

    async def _run_recap(
        self,
        *,
        turn_id: int,
        text: str,
        epoch: int,
        baseline_revision: int | None,
        feedback_predecessor: asyncio.Task[None] | None,
    ) -> None:
        try:
            if feedback_predecessor is not None:
                await feedback_predecessor
            if self._r2v_queue_provider is not None:
                baseline_revision = self._baseline_revision()
            if feedback_predecessor is not None:
                reason = self._stale_reason(
                    turn_id=turn_id,
                    epoch=epoch,
                    baseline_revision=baseline_revision,
                )
            elif self._phase is not _RuntimePhase.RUNNING:
                reason = "closed"
            elif epoch != self._epoch:
                reason = "epoch"
            elif not self._baseline_revision_is_current(baseline_revision):
                reason = "baseline_revision"
            else:
                reason = None
            if reason is not None:
                self._log_discarded(
                    turn_id, epoch=epoch, baseline_revision=baseline_revision, reason=reason
                )
                if reason == "baseline_revision":
                    self._emit_reference_changed(turn_id=turn_id, epoch=epoch)
                return
            item_feedback = self._current_item_feedback()
            accessory_feedback = self._committed_accessory_feedback()
            accessory_source = self._accessory_source_now()
            posture_state = self._committed_posture_state()
            previous_action_before = self._engine_previous_action()
            generation_started = self._clock.monotonic()
            result = await self._generate(
                text,
                item_feedback=item_feedback,
                accessory_feedback=accessory_feedback,
                posture_state=posture_state,
                turn_id=turn_id,
            )
            logger.info(
                "recap turn %d generated elapsed=%.2fs stage_status=%s degraded=%s request_id=%s",
                turn_id,
                self._clock.monotonic() - generation_started,
                stage_status_text(result, default="unknown"),
                ",".join(degraded_stages(result)) or "none",
                result.get("request_id"),
            )
            subject, video_prompt = self._prompt_fields(result)
            next_item_feedback = self._next_item_feedback(result, item_feedback)
            next_accessory_feedback = self._next_accessory_feedback(
                result,
                accessory_feedback,
            )
            next_posture_state = self._next_posture_state(result, posture_state)
            event = self._prompt_event(
                turn_id,
                subject,
                video_prompt,
                result,
                accessory_feedback=next_accessory_feedback,
                item_feedback=next_item_feedback,
                posture_state=next_posture_state,
            )
        except asyncio.CancelledError:
            self._log_discarded(turn_id, epoch=epoch, baseline_revision=baseline_revision)
            raise
        except Exception as exc:
            logger.warning("recap turn %d failed error=%s", turn_id, type(exc).__name__)
            self._emit_turn_error(
                turn_id=turn_id,
                message=str(exc),
                epoch=epoch,
                baseline_revision=baseline_revision,
            )
            return

        rebasable = (
            self._r2v_queue_provider is not None and event.source_reference_context is not None
        )
        reason = self._stale_reason(
            turn_id=turn_id,
            epoch=epoch,
            baseline_revision=baseline_revision,
            revision_independent=rebasable,
        )
        if reason is not None:
            self._log_discarded(
                turn_id, epoch=epoch, baseline_revision=baseline_revision, reason=reason
            )
            self._restore_previous_action(previous_action_before)
            if reason == "baseline_revision":
                self._emit_reference_changed(turn_id=turn_id, epoch=epoch)
            return
        if not self._sequencer.admit(turn_id):
            self._log_discarded(
                turn_id,
                epoch=epoch,
                baseline_revision=baseline_revision,
                reason="superseded_turn",
            )
            self._restore_previous_action(previous_action_before)
            return
        self._emit_prompt(
            event,
            item_feedback=next_item_feedback,
            accessory_feedback=next_accessory_feedback,
            posture_state=next_posture_state,
            epoch=epoch,
            baseline_revision=baseline_revision,
            previous_action_before=previous_action_before,
            revision_independent=rebasable,
            accessory_source=accessory_source,
        )

    async def _generate(
        self,
        text: str,
        *,
        item_feedback: ItemFeedback | None,
        accessory_feedback: AccessoryFeedback,
        posture_state: BodyPostureState,
        turn_id: int | None = None,
    ) -> Mapping[str, Any]:
        generate = self._engine.generate
        kwargs: dict[str, Any] = {}
        if self._engine_accepts_item_feedback:
            kwargs["item_feedback"] = item_feedback
        if self._engine_accepts_accessory_feedback:
            kwargs["accessory_feedback"] = accessory_feedback
        if self._engine_accepts_posture_state:
            kwargs["posture_state"] = posture_state
        if self._engine_accepts_turn_id:
            kwargs["turn_id"] = turn_id
        if self._engine_accepts_body_state and self._body_state_provider is not None:
            body_state = self._body_state_provider()
            if body_state:
                kwargs["current_body_state"] = str(body_state)
        if inspect.iscoroutinefunction(generate):
            result = await generate(text, **kwargs)
        else:
            engine_task = asyncio.create_task(
                asyncio.to_thread(generate, text, **kwargs),
                name="recap-sync-engine",
            )
            self._sync_engine_tasks.add(engine_task)
            engine_task.add_done_callback(self._sync_engine_tasks.discard)
            result = await asyncio.shield(engine_task)
        if inspect.isawaitable(result):
            result = await result
        if not isinstance(result, Mapping):
            raise TypeError("RecapEngine.generate() must return a mapping")
        return result

    @staticmethod
    def _accepts_keyword(
        generate: Any,
        name: str,
        *,
        allow_var_keyword: bool = False,
        explicit_parameter_only: bool = False,
    ) -> bool:
        """Return True if a callable accepts the given parameter under the runtime's keyword-injection
        compatibility rules."""
        try:
            parameters = inspect.signature(generate).parameters.values()
        except (TypeError, ValueError):
            return False
        for parameter in parameters:
            if parameter.name == name:
                if explicit_parameter_only:
                    if parameter.kind in (
                        inspect.Parameter.KEYWORD_ONLY,
                        inspect.Parameter.POSITIONAL_OR_KEYWORD,
                    ):
                        return True
                elif parameter.kind is not inspect.Parameter.POSITIONAL_ONLY:
                    return True
            if allow_var_keyword and parameter.kind is inspect.Parameter.VAR_KEYWORD:
                return True
        return False

    @staticmethod
    def _next_item_feedback(
        result: Mapping[str, Any],
        previous: ItemFeedback | None,
    ) -> ItemFeedback | None:
        if "item_feedback" not in result:
            return previous
        candidate = result["item_feedback"]
        if not isinstance(candidate, ItemFeedback):
            raise TypeError("Recap result item_feedback must be an ItemFeedback")
        return candidate

    @staticmethod
    def _next_accessory_feedback(
        result: Mapping[str, Any],
        previous: AccessoryFeedback,
    ) -> AccessoryFeedback:
        if "accessory_feedback" not in result:
            return previous
        candidate = result["accessory_feedback"]
        if not isinstance(candidate, AccessoryFeedback):
            raise TypeError("Recap result accessory_feedback must be an AccessoryFeedback")
        return candidate

    def _engine_previous_action(self) -> str:
        """The action a later segment would release, when the engine exposes it."""

        return str(getattr(self._engine, "previous_action", "") or "")

    def _restore_previous_action(self, value: str) -> None:
        """Put back the release state a discarded turn overwrote, if it can be."""

        if not hasattr(type(self._engine), "previous_action"):
            return
        try:
            self._engine.previous_action = value
        except AttributeError:
            pass

    @staticmethod
    def _next_posture_state(
        result: Mapping[str, Any],
        previous: BodyPostureState,
    ) -> BodyPostureState:
        if "posture_state" not in result:
            return previous
        candidate = result["posture_state"]
        if not isinstance(candidate, BodyPostureState):
            raise TypeError("Recap result posture_state must be a BodyPostureState")
        return candidate

    @staticmethod
    def _prompt_fields(result: Mapping[str, Any]) -> tuple[str, Mapping[str, str]]:
        """Extract and validate prompt and structured_prompt fields from an engine result, raising
        ValueError if neither is present."""
        subject = result.get("subject")
        video_prompt = result.get("video_prompt")
        if not isinstance(subject, str) or not subject.strip():
            raise ValueError("Recap result has no non-empty subject")
        if not isinstance(video_prompt, Mapping) or not video_prompt:
            raise ValueError("Recap result has no video_prompt document")
        return subject, cast("Mapping[str, str]", video_prompt)

    @staticmethod
    def _prompt_event(
        turn_id: int,
        subject: str,
        video_prompt: Mapping[str, str],
        result: Mapping[str, Any],
        *,
        accessory_feedback: AccessoryFeedback,
        item_feedback: ItemFeedback | None,
        posture_state: BodyPostureState | None = None,
    ) -> RecapPrompt:
        changed = result.get("changed_segments") or []
        request_id = result.get("request_id")
        elapsed_seconds = result.get("elapsed_seconds")
        source_reference_context = result.get("r2v_source_reference_context")
        if source_reference_context is not None and not isinstance(
            source_reference_context, Mapping
        ):
            raise TypeError("Recap source_reference_context must be a mapping")
        return RecapPrompt(
            turn_id=turn_id,
            subject=subject,
            video_prompt=video_prompt,
            changed_segments=[int(item) for item in changed],
            request_id=str(request_id) if request_id is not None else None,
            elapsed_seconds=(float(elapsed_seconds) if elapsed_seconds is not None else None),
            subject_raw=_stage_text(result.get("subject_raw")),
            item=_stage_text(result.get("item")),
            performance=_stage_text(result.get("performance")),
            emotion=_stage_text(result.get("emotion")),
            degraded_stages=degraded_stages(result),
            prompt_tokens=int(result.get("prompt_tokens") or 0),
            completion_tokens=int(result.get("completion_tokens") or 0),
            total_tokens=int(result.get("total_tokens") or 0),
            queue_revision=(
                int(result["r2v_queue_revision"])
                if result.get("r2v_queue_revision") is not None
                else None
            ),
            active_reference_ids=tuple(
                str(item) for item in result.get("r2v_active_reference_ids") or ()
            ),
            source_reference_context=source_reference_context,
            stage_errors=sanitize_stage_errors(result.get("stage_errors")),
            rejected_subject_raw=sanitize_rejected_subject(result.get("rejected_subject_raw")),
            performance_plan_raw=sanitize_rejected_subject(result.get("performance_plan_raw")),
            accessory_feedback=accessory_feedback,
            item_feedback=item_feedback,
            posture_state=posture_state,
            stage_status=(
                {str(name): str(status) for name, status in result["stage_status"].items()}
                if isinstance(result.get("stage_status"), Mapping)
                else None
            ),
            turn_route=(
                dict(result["turn_route"])
                if isinstance(result.get("turn_route"), Mapping)
                else None
            ),
            fallback_used=(
                str(result["fallback_used"]) if result.get("fallback_used") is not None else None
            ),
            current_snapshot_merge_status=(
                str(result["current_snapshot_merge_status"])
                if result.get("current_snapshot_merge_status") is not None
                else None
            ),
        )

    def _emit_prompt(
        self,
        event: RecapPrompt,
        *,
        item_feedback: ItemFeedback | None,
        accessory_feedback: AccessoryFeedback,
        posture_state: BodyPostureState | None = None,
        epoch: int,
        baseline_revision: int | None,
        previous_action_before: str | None = None,
        revision_independent: bool = False,
        accessory_source: _AccessorySource | None = None,
    ) -> None:
        reason = self._stale_reason(
            turn_id=event.turn_id,
            epoch=epoch,
            baseline_revision=baseline_revision,
            revision_independent=revision_independent,
        )
        if reason is not None:
            self._log_discarded(
                event.turn_id, epoch=epoch, baseline_revision=baseline_revision, reason=reason
            )
            if previous_action_before is not None:
                self._restore_previous_action(previous_action_before)
            if reason == "baseline_revision":
                self._emit_reference_changed(turn_id=event.turn_id, epoch=epoch)
            return
        self._queue_event(
            event,
            epoch=epoch,
            turn_id=event.turn_id,
            commits_item_feedback=True,
            item_feedback=item_feedback,
            accessory_feedback=accessory_feedback,
            posture_state=posture_state,
            baseline_revision=baseline_revision,
            previous_action_before=previous_action_before,
            previous_action_after=(
                self._engine_previous_action() if previous_action_before is not None else None
            ),
            revision_independent=revision_independent,
            accessory_source=accessory_source,
        )

    async def _emit_idle(self, emitted_at: float) -> None:
        if self._phase is _RuntimePhase.RUNNING:
            resolved_state = self._current_resolved_baseline_state()
            visual_baseline = (
                resolved_state.prompt() if resolved_state is not None else self._visual_baseline
            )
            visual_baseline_without_holding = _baseline_without_holding(visual_baseline)
            feedback = self._current_item_feedback()
            if feedback is None:
                subject = visual_baseline["Subject"]
                video_prompt = visual_baseline
            elif feedback.holding_subject:
                subject = self._subject_with_holding(
                    visual_baseline_without_holding["Subject"], feedback.holding_subject
                )
                video_prompt = compose_video_prompt(
                    visual_baseline_without_holding,
                    subject,
                    item=feedback.item,
                )
            else:
                subject = visual_baseline_without_holding["Subject"]
                video_prompt = visual_baseline_without_holding
                if feedback.item and feedback.reference_id is None:
                    video_prompt = {**video_prompt, "Item": feedback.item}
            video_prompt = cast(
                "Mapping[str, str]",
                apply_active_accessory_state(
                    dict(video_prompt),
                    self._committed_accessory_feedback(),
                ),
            )
            self._queue_event(
                IdleBaseline(
                    subject=subject,
                    video_prompt=video_prompt,
                    emitted_at=emitted_at,
                ),
                epoch=self._epoch,
                turn_id=self._latest_observed_turn,
                idle_revision=self._idle_revision,
                baseline_revision=self._baseline_revision(),
            )

    @staticmethod
    def _subject_with_holding(subject: str, holding_subject: str) -> str:
        holding = clean_marked_subject(holding_subject).strip()
        if not holding or holding in subject:
            return subject
        sentences = re.split(r"(?<=[.!?。！？])\s*", subject.strip())
        retained = [
            sentence
            for sentence in sentences
            if not (
                re.search(
                    r"(?:\b(?:hands?|arms?)\b.{0,72}\b(?:empty|at (?:her|his|its|their) side|rest(?:s|ing)?|hang(?:s|ing)?)\b)",
                    sentence,
                    re.IGNORECASE,
                )
            )
        ]
        return " ".join([*retained, holding]).strip()

    def _accepts_input(self) -> bool:
        if self._phase is _RuntimePhase.CLOSED:
            raise RuntimeError("runtime is closed")
        if self._phase is _RuntimePhase.CREATED:
            raise RuntimeError("start() must be called before submit_transcript()")
        return self._phase is _RuntimePhase.RUNNING

    def _reset_idle(self) -> None:
        self._idle_revision += 1
        self._idle.reset()

    def set_body_state_provider(self, provider: Callable[[], str | None] | None) -> None:
        """Supply the observed body state each turn starts from (``director.recap.state.body_observation``)."""

        if provider is not None and not callable(provider):
            raise TypeError("body state provider must be callable or None")
        self._body_state_provider = provider

    def set_r2v_queue_provider(
        self,
        provider: Callable[[], R2VReferenceQueueSnapshot | R2VReferenceQueueState | None] | None,
    ) -> None:
        """Read the package reducer's committed queue instead of a copied state."""

        if provider is not None and not callable(provider):
            raise TypeError("R2V queue provider must be callable or None")
        self._r2v_queue_provider = provider

    def _committed_posture_state(self) -> BodyPostureState:
        """Return the starting posture state for a turn from the reducer if present, or from the
        runtime's last delivered state otherwise."""

        if self._r2v_queue_provider is not None:
            state = self._r2v_queue_provider()
            if isinstance(state, (R2VReferenceQueueSnapshot, R2VReferenceQueueState)):
                return state.posture_state or BodyPostureState()
        return self._posture_state

    def _committed_accessory_feedback(self) -> AccessoryFeedback:
        """Return the starting accessory feedback state for a turn, merging reducer-owned reference
        boundary states with the runtime's delivered state."""

        if self._r2v_queue_provider is None:
            return self._accessory_feedback
        state = self._r2v_queue_provider()
        if not isinstance(state, (R2VReferenceQueueSnapshot, R2VReferenceQueueState)):
            return self._accessory_feedback
        source = self._accessory_source
        previous_layers: tuple[R2VReferenceLayer, ...] = ()
        previous_feedback: AccessoryFeedback | None = AccessoryFeedback()
        if source is not None:
            previous_layers = source.layers
            previous_feedback = source.feedback if source.revision != state.revision else None
        return reference_owned_accessory_feedback(
            self._accessory_feedback,
            previous_layers=previous_layers,
            current_layers=state.layers,
            current_feedback=state.accessory_feedback,
            previous_feedback=previous_feedback,
        )

    def _accessory_source_now(self) -> _AccessorySource | None:
        if self._r2v_queue_provider is None:
            return None
        state = self._r2v_queue_provider()
        if not isinstance(state, (R2VReferenceQueueSnapshot, R2VReferenceQueueState)):
            return None
        return _AccessorySource(state.revision, tuple(state.layers), state.accessory_feedback)

    def _rebased_delivered_item_feedback(self, queued: _QueuedEvent) -> ItemFeedback | None:
        """A late turn's held item as the reducer will commit it: nothing that left."""

        prompt = queued.event
        state = self._current_resolved_baseline_state()
        if (
            not isinstance(prompt, RecapPrompt)
            or prompt.source_reference_context is None
            or prompt.queue_revision is None
            or not isinstance(state, (R2VReferenceQueueSnapshot, R2VReferenceQueueState))
        ):
            return None
        snapshot = state.snapshot() if isinstance(state, R2VReferenceQueueState) else state
        try:
            return rebase_turn_item_feedback(
                queued.item_feedback,
                source_reference_context=prompt.source_reference_context,
                queue_revision=prompt.queue_revision,
                current=snapshot,
            )
        except ValueError:
            return None

    def _current_resolved_baseline_state(
        self,
    ) -> R2VResolvedBaselineState | R2VReferenceQueueState | R2VReferenceQueueSnapshot | None:
        if self._r2v_queue_provider is None:
            return self._resolved_baseline_state
        state = self._r2v_queue_provider()
        if state is not None and not isinstance(
            state,
            (R2VReferenceQueueSnapshot, R2VReferenceQueueState),
        ):
            raise TypeError("R2V queue provider must return a queue state, snapshot, or None")
        return state

    def _baseline_revision(self) -> int | None:
        state = self._current_resolved_baseline_state()
        return state.revision if state is not None else None

    def _baseline_revision_is_current(self, revision: int | None) -> bool:
        return revision is None or revision == self._baseline_revision()

    def _current_item_feedback(self) -> ItemFeedback | None:
        feedback = self._item_feedback
        state = self._current_resolved_baseline_state()
        if self._queue_owns_object_state():
            self._item_feedback = None
            self._item_feedback_baseline_revision = None
            return None
        if (
            feedback is not None
            and feedback.reference_id is not None
            and state is not None
            and (
                (
                    isinstance(
                        state,
                        (R2VReferenceQueueState, R2VReferenceQueueSnapshot),
                    )
                    and feedback.reference_id not in state.reference_ids
                )
                or (
                    isinstance(state, R2VResolvedBaselineState)
                    and feedback.reference_id != state.reference_id
                )
                or self._item_feedback_baseline_revision != state.revision
            )
        ):
            self._item_feedback = None
            self._item_feedback_baseline_revision = None
            return None
        return feedback

    def _queue_owns_object_state(self) -> bool:
        state = self._current_resolved_baseline_state()
        return isinstance(
            state,
            (R2VReferenceQueueState, R2VReferenceQueueSnapshot),
        ) and any(layer.application_kind == "object" for layer in state.layers)

    def _stale_reason(
        self,
        *,
        turn_id: int,
        epoch: int,
        baseline_revision: int | None = None,
        revision_independent: bool = False,
    ) -> str | None:
        """Why a turn's outcome can no longer be delivered, or ``None`` while it can."""

        if self._phase is not _RuntimePhase.RUNNING:
            return "closed"
        if epoch != self._epoch:
            return "epoch"
        if turn_id != self._latest_observed_turn:
            return "superseded_turn"
        if not revision_independent and not self._baseline_revision_is_current(baseline_revision):
            return "baseline_revision"
        return None

    def _log_discarded(
        self,
        turn_id: int,
        *,
        epoch: int,
        baseline_revision: int | None,
        reason: str | None = None,
    ) -> None:
        """Record a turn outcome dropped as stale; nothing else ever reports it."""

        logger.info(
            "recap turn %d discarded reason=%s baseline_revision=%s->%s",
            turn_id,
            reason
            or self._stale_reason(turn_id=turn_id, epoch=epoch, baseline_revision=baseline_revision)
            or "cancelled",
            baseline_revision,
            self._baseline_revision(),
        )

    def _emit_turn_error(
        self,
        *,
        turn_id: int,
        message: str,
        epoch: int,
        baseline_revision: int | None = None,
        reason: str | None = None,
        diagnostics: Mapping[str, object] | None = None,
    ) -> None:
        stale_reason = self._stale_reason(
            turn_id=turn_id,
            epoch=epoch,
            baseline_revision=baseline_revision,
            revision_independent=True,
        )
        if stale_reason is not None:
            self._log_discarded(
                turn_id, epoch=epoch, baseline_revision=baseline_revision, reason=stale_reason
            )
            return
        self._queue_event(
            RecapError(
                turn_id=turn_id,
                message=message,
                reason=reason,
                diagnostics=diagnostics,
            ),
            epoch=epoch,
            turn_id=turn_id,
            baseline_revision=baseline_revision,
            revision_independent=True,
        )

    @staticmethod
    def _reference_changed_error(turn_id: int) -> RecapError:
        return RecapError(
            turn_id=turn_id,
            message=(
                "the reference queue changed while this turn was generated and its Recap "
                "Prompt carries no generation-source identities to rebase; it was not sent"
            ),
            reason=_REFERENCE_CHANGED,
        )

    def _emit_reference_changed(self, *, turn_id: int, epoch: int) -> None:
        """Report a turn dropped for a reference change instead of losing it silently."""

        if self._stale_reason(turn_id=turn_id, epoch=epoch, revision_independent=True) is not None:
            return
        logger.info("recap turn %d reported reason=%s", turn_id, _REFERENCE_CHANGED)
        self._queue_event(
            self._reference_changed_error(turn_id),
            epoch=epoch,
            turn_id=turn_id,
            revision_independent=True,
        )

    def _queue_event(
        self,
        event: RecapEvent,
        *,
        epoch: int,
        turn_id: int | None = None,
        idle_revision: int | None = None,
        baseline_revision: int | None = None,
        commits_item_feedback: bool = False,
        item_feedback: ItemFeedback | None = None,
        accessory_feedback: AccessoryFeedback | None = None,
        posture_state: BodyPostureState | None = None,
        previous_action_before: str | None = None,
        previous_action_after: str | None = None,
        revision_independent: bool = False,
        accessory_source: _AccessorySource | None = None,
    ) -> None:
        self._event_queue().put_nowait(
            _QueuedEvent(
                event=event,
                epoch=epoch,
                turn_id=turn_id,
                idle_revision=idle_revision,
                baseline_revision=baseline_revision,
                commits_item_feedback=commits_item_feedback,
                item_feedback=item_feedback,
                accessory_feedback=accessory_feedback,
                posture_state=posture_state,
                previous_action_before=previous_action_before,
                previous_action_after=previous_action_after,
                revision_independent=revision_independent,
                accessory_source=accessory_source,
            )
        )

    def _queued_stale_reason(self, queued: _QueuedEvent) -> str | None:
        """Why a queued event can no longer be handed over, or ``None`` while it can."""

        if self._phase is not _RuntimePhase.RUNNING:
            return "closed"
        if queued.epoch != self._epoch:
            return "epoch"
        if queued.idle_revision is not None and queued.idle_revision != self._idle_revision:
            return "idle_revision"
        if queued.turn_id is not None and queued.turn_id != self._latest_observed_turn:
            return "superseded_turn"
        if not queued.revision_independent and not self._baseline_revision_is_current(
            queued.baseline_revision
        ):
            return "baseline_revision"
        return None

    def _cancel_turn_tasks(self) -> list[asyncio.Task[None]]:
        tasks = list(self._tasks)
        for task in tasks:
            task.cancel()
        return tasks

    async def _stop_background_work(self, tasks: list[asyncio.Task[None]]) -> None:
        await self._idle.close()
        if tasks:
            with suppress(asyncio.CancelledError):
                await asyncio.gather(*tasks, return_exceptions=True)
        for task in tasks:
            self._tasks.discard(task)
        sync_engine_tasks = list(self._sync_engine_tasks)
        if sync_engine_tasks:
            with suppress(asyncio.CancelledError):
                await asyncio.gather(*sync_engine_tasks, return_exceptions=True)
        for task in sync_engine_tasks:
            self._sync_engine_tasks.discard(task)

    async def _finish_close(
        self,
        tasks: list[asyncio.Task[None]],
        quiesce_task: asyncio.Task[None] | None,
    ) -> None:
        try:
            if quiesce_task is not None:
                with suppress(asyncio.CancelledError):
                    await asyncio.shield(quiesce_task)
            await self._stop_background_work(tasks)
        finally:
            self._finish_stream()

    def _finish_stream(self) -> None:
        if not self._stream_finished:
            self._stream_finished = True
            self._event_queue().put_nowait(_END)

    def _event_queue(self) -> asyncio.Queue[_QueuedEvent | object]:
        if self._events is None:
            self._events = asyncio.Queue()
        return self._events
