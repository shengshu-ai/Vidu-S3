"""Recap scheduling process boundary."""

from __future__ import annotations

from director.recap import RecapEngine
from director.recap.runtime import RecapRuntime

from .vidu_client import ViduMessage
from .vidu_integration import ViduIntegration


class RecapSchedulingEngine:
    """Manage the Recap Runtime lifecycle and ingest DiT/VAE media via `observe_media` before optional
    web preview forwarding."""

    def __init__(
        self,
        *,
        runtime: RecapRuntime,
        prompt_engine: RecapEngine,
    ) -> None:
        self.runtime = runtime
        self.prompt_engine = prompt_engine
        self._started = False

    async def start(self) -> None:
        if self._started:
            return
        await self.runtime.start()
        self._started = True

    async def bind_vidu(self, vidu: ViduIntegration, *, image_grounding: bool) -> None:
        if image_grounding:
            self.prompt_engine.set_frame_getter(vidu.get_latest_frame)

    def observe_media(self, message: ViduMessage) -> None:
        """Reserved boundary for media observers; no review stage consumes it."""

    async def close(self) -> None:
        self._started = False
        await self.runtime.close()
