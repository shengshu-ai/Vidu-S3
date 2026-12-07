from __future__ import annotations

import logging
from collections import OrderedDict
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from time import monotonic_ns

from torch import Tensor


log = logging.getLogger(__name__)
_CACHE_SIZE = 4
Embedding = tuple[Tensor, Tensor]


class PromptUpdates:
    """Keep rendering with the active caption while the latest update encodes."""

    def __init__(
        self, executor: ThreadPoolExecutor, encode: Callable[[str], Embedding],
        caption: str, initial: Embedding, revision: int,
    ) -> None:
        self.executor = executor
        self.encode = encode
        self.caption = caption
        self.revision = revision
        self.chunk = 0
        self.cache = OrderedDict([(caption, initial)])
        self.pending: tuple[int, str, dict[str, int] | None] | None = None
        self.job: tuple[str, Future[Embedding]] | None = None
        self.outcomes: list[dict] = []

    def update(self, revision: int, caption: str, timing: dict[str, int] | None = None) -> None:
        if self.pending is not None:
            self._fail(self.pending[0], "superseded")
        self.pending = (revision, caption, timing)
        self._schedule()

    def _schedule(self) -> None:
        if self.job is None and self.pending is not None:
            _, caption, timing = self.pending
            if caption != self.caption and caption not in self.cache:
                self.job = (caption, self.executor.submit(self._encode, caption, timing))

    def _encode(self, caption: str, timing: dict[str, int] | None) -> Embedding:
        if timing is None:
            return self.encode(caption)
        timing["text_started"] = monotonic_ns()
        result = self.encode(caption)
        timing["text_ready"] = monotonic_ns()
        return result

    def _fail(self, revision: int, code: str) -> None:
        self.outcomes.append({
            "kind": "prompt.failed",
            "revision": revision,
            "fallback_revision": self.revision,
            "fallback_chunk_seq": self.chunk,
            "reason": {"code": code},
        })

    def poll(self, chunk: int) -> tuple[Embedding | None, list[dict]]:
        if self.job is not None and self.job[1].done():
            caption, job = self.job
            self.job = None
            try:
                encoded = job.result()
            except Exception:
                log.exception("Avatar prompt encoding failed")
                if self.pending is not None and self.pending[1] == caption:
                    self._fail(self.pending[0], "prompt_encoding_failed")
                    self.pending = None
            else:
                self.cache[caption] = encoded
                self.cache.move_to_end(caption)
                if len(self.cache) > _CACHE_SIZE:
                    self.cache.popitem(last=False)

        embedding = None
        if self.pending is not None:
            revision, caption, timing = self.pending
            if caption == self.caption or caption in self.cache:
                if caption != self.caption:
                    embedding = self.cache[caption]
                if caption in self.cache:
                    self.cache.move_to_end(caption)
                self.caption, self.revision, self.chunk = caption, revision, chunk
                self.pending = None
                outcome = {
                    "kind": "prompt.applied", "revision": revision, "chunk_seq": chunk,
                }
                if timing is not None:
                    timing["chunk_selected"] = monotonic_ns()
                    outcome["timing"] = timing
                self.outcomes.append(outcome)
        self._schedule()
        outcomes, self.outcomes = self.outcomes, []
        return embedding, outcomes

    def close(self) -> None:
        if self.job is not None:
            self.job[1].cancel()
