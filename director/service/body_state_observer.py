"""Observe settled post-action video frames after `settle_ms` via an OpenAI-compatible VLM when
`DIRECTOR_BODY_STATE_VLM_ENDPOINT` is set, feeding `director.recap.state.body_observation` into the next turn."""

from __future__ import annotations

import asyncio
import base64
import contextlib
import json
import logging
import math
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Protocol

from director.recap import RejectRedirectHandler
from director.recap.state.body_observation import (
    BODY_STATE_SYSTEM_PROMPT,
    BODY_STATE_USER_PROMPT,
    BodyStateMoment,
    BodyStateObservation,
    parse_body_state_observation,
)

from .vidu_client import ViduMessage

logger = logging.getLogger(__name__)

DEFAULT_SETTLE_MS = 3000
DEFAULT_TIMEOUT_S = 20.0
MAX_TIMEOUT_S = 120.0
MAX_ATTEMPTS_PER_MOMENT = 2
_MAX_ANSWER_TOKENS = 600


@dataclass(frozen=True)
class BodyStateObserverConfig:
    endpoint: str
    model: str
    api_key: str = field(default="", repr=False)
    settle_ms: int = DEFAULT_SETTLE_MS
    timeout_s: float = DEFAULT_TIMEOUT_S

    def __post_init__(self) -> None:
        endpoint = str(self.endpoint or "").strip()
        if not endpoint.startswith(("http://", "https://")):
            raise ValueError("DIRECTOR_BODY_STATE_VLM_ENDPOINT must be an http(s) URL")
        if not str(self.model or "").strip():
            raise ValueError("DIRECTOR_BODY_STATE_VLM_MODEL is required with an endpoint")
        if isinstance(self.settle_ms, bool) or not isinstance(self.settle_ms, int):
            raise ValueError("DIRECTOR_BODY_STATE_VLM_SETTLE_MS must be an integer")
        if self.settle_ms < 0:
            raise ValueError("DIRECTOR_BODY_STATE_VLM_SETTLE_MS must not be negative")
        if not (math.isfinite(self.timeout_s) and 0 < self.timeout_s <= MAX_TIMEOUT_S):
            raise ValueError(
                "DIRECTOR_BODY_STATE_VLM_TIMEOUT_S must be a number of seconds in "
                f"(0, {MAX_TIMEOUT_S:g}]"
            )
        object.__setattr__(self, "endpoint", endpoint)
        object.__setattr__(self, "model", str(self.model).strip())

    @property
    def url(self) -> str:
        base = self.endpoint.rstrip("/")
        return base if base.endswith("/chat/completions") else f"{base}/chat/completions"

    @classmethod
    def from_env(cls, environ: Mapping[str, str]) -> BodyStateObserverConfig | None:
        endpoint = environ.get("DIRECTOR_BODY_STATE_VLM_ENDPOINT", "").strip()
        if not endpoint:
            return None
        try:
            settle_ms = int(environ.get("DIRECTOR_BODY_STATE_VLM_SETTLE_MS", DEFAULT_SETTLE_MS))
            timeout_s = float(environ.get("DIRECTOR_BODY_STATE_VLM_TIMEOUT_S", DEFAULT_TIMEOUT_S))
        except ValueError as exc:
            raise ValueError("DIRECTOR_BODY_STATE_VLM_SETTLE_MS/TIMEOUT_S must be numbers") from exc
        return cls(
            endpoint=endpoint,
            model=environ.get("DIRECTOR_BODY_STATE_VLM_MODEL", ""),
            api_key=environ.get("DIRECTOR_BODY_STATE_VLM_API_KEY", "").strip(),
            settle_ms=settle_ms,
            timeout_s=timeout_s,
        )


class BodyStateVLM:
    """Execute single-frame VLM chat completions on a dedicated client thread so timed-out or cancelled
    observations do not occupy Recap engine workers."""

    def __init__(self, config: BodyStateObserverConfig) -> None:
        self._config = config
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="body-state-vlm")

    async def describe(self, frame: bytes) -> str:
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(self._executor, self._describe_sync, frame)

    def close(self) -> None:
        self._executor.shutdown(wait=False)

    def _describe_sync(self, frame: bytes) -> str:
        image = base64.b64encode(frame).decode("ascii")
        payload = json.dumps(
            {
                "model": self._config.model,
                "temperature": 0,
                "max_tokens": _MAX_ANSWER_TOKENS,
                "response_format": {"type": "json_object"},
                "messages": [
                    {"role": "system", "content": BODY_STATE_SYSTEM_PROMPT},
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": BODY_STATE_USER_PROMPT},
                            {
                                "type": "image_url",
                                "image_url": {"url": f"data:image/jpeg;base64,{image}"},
                            },
                        ],
                    },
                ],
            }
        ).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        if self._config.api_key:
            headers["Authorization"] = f"Bearer {self._config.api_key}"
        request = urllib.request.Request(
            self._config.url, data=payload, headers=headers, method="POST"
        )
        opener = urllib.request.build_opener(RejectRedirectHandler())
        with opener.open(request, timeout=self._config.timeout_s) as response:
            result = json.loads(response.read().decode("utf-8"))
        try:
            content = result["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise RuntimeError("body state VLM response has no message content") from exc
        if isinstance(content, list):
            content = "".join(
                str(part.get("text", "")) for part in content if isinstance(part, Mapping)
            )
        return str(content or "")


class BodyStateTarget(Protocol):
    def body_state_moment(self, message: ViduMessage) -> BodyStateMoment | None: ...

    async def observe_body_state(self, observation: BodyStateObservation) -> bool: ...


class BodyStateDescriber(Protocol):
    async def describe(self, frame: bytes) -> str: ...


class BodyStateObserver:
    """Select one settled frame per `(epoch, queue_revision, body_generation)` `settle_ms` after the
    newest ACK and run at most one VLM description request at a time."""

    def __init__(
        self,
        target: BodyStateTarget,
        config: BodyStateObserverConfig,
        *,
        vlm: BodyStateDescriber | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._target = target
        self._config = config
        self._vlm = vlm if vlm is not None else BodyStateVLM(config)
        self._clock = clock
        self._waiting: tuple[BodyStateMoment, int] | None = None
        self._done: tuple[int, int] | None = None
        self._attempts: tuple[tuple[int, int], int] | None = None
        self._task: asyncio.Task[None] | None = None
        self._closed = False

    def observe_media(self, message: ViduMessage) -> None:
        """Inspect an incoming media message and trigger a due frame observation, disabling the
        observer on failure without interrupting the media stream."""

        if self._closed or message.kind != "video":
            return
        try:
            self._observe_frame(message)
        except Exception:
            self._closed = True
            logger.warning("body state observer disabled after an error", exc_info=True)

    def _observe_frame(self, message: ViduMessage) -> None:
        moment = self._target.body_state_moment(message)
        if moment is None:
            self._waiting = None
            return
        if moment.body == self._done or (self._task is not None and not self._task.done()):
            return
        if self._waiting is None or self._waiting[0] != moment:
            self._waiting = (moment, message.pts_ms)
            return
        if message.pts_ms - self._waiting[1] < self._config.settle_ms:
            return
        self._waiting = None
        attempts = self._attempts[1] if self._attempts and self._attempts[0] == moment.body else 0
        self._attempts = (moment.body, attempts + 1)
        if attempts + 1 >= MAX_ATTEMPTS_PER_MOMENT:
            self._done = moment.body
        self._task = asyncio.create_task(
            self._describe(moment, message.payload, message.pts_ms),
            name="body-state-observation",
        )

    async def _describe(self, moment: BodyStateMoment, frame: bytes, pts_ms: int) -> None:
        started = self._clock()
        try:
            answer = await self._vlm.describe(frame)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.warning("body state observation failed: %s", _failure_summary(exc))
            return
        self._done = moment.body
        latency_ms = int((self._clock() - started) * 1000)
        try:
            observation = parse_body_state_observation(
                answer,
                epoch=moment.epoch,
                queue_revision=moment.queue_revision,
                body_generation=moment.body_generation,
                pts_ms=pts_ms,
                model=self._config.model,
            )
            if observation is None:
                logger.warning(
                    "body state observation had no usable body part (latency_ms=%d)", latency_ms
                )
                return
            kept = await self._target.observe_body_state(observation)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.warning("body state observation was not stored: %s", type(exc).__name__)
            return
        logger.info(
            "body state observed epoch=%d queue_revision=%d body_generation=%d pts_ms=%d "
            "parts=%s kept=%s latency_ms=%d",
            moment.epoch,
            moment.queue_revision,
            moment.body_generation,
            pts_ms,
            ",".join(observation.parts),
            kept,
            latency_ms,
        )

    async def wait_idle(self) -> None:
        """Wait until the request in flight, if any, has been handled."""

        task = self._task
        if task is not None:
            with contextlib.suppress(asyncio.CancelledError):
                await task

    async def close(self) -> None:
        self._closed = True
        task = self._task
        if task is not None and not task.done():
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task
        close = getattr(self._vlm, "close", None)
        if callable(close):
            close()


def _failure_summary(error: BaseException) -> str:
    if isinstance(error, urllib.error.HTTPError):
        return f"HTTP {error.code}"
    if isinstance(error, urllib.error.URLError):
        return f"{type(error).__name__}: {type(error.reason).__name__}"
    return type(error).__name__


__all__ = [
    "DEFAULT_SETTLE_MS",
    "DEFAULT_TIMEOUT_S",
    "MAX_ATTEMPTS_PER_MOMENT",
    "MAX_TIMEOUT_S",
    "BodyStateObserver",
    "BodyStateObserverConfig",
    "BodyStateVLM",
]
