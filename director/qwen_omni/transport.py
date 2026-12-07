from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any, Protocol, runtime_checkable


class TransportClosed(RuntimeError):
    pass


def _as_transport_closed(exc: Exception) -> TransportClosed | None:
    """Translate dead-connection errors into transport-closed exceptions while leaving other exceptions
    unchanged."""
    import websockets

    if isinstance(exc, websockets.ConnectionClosed):
        return TransportClosed(str(exc))
    return None


@runtime_checkable
class QwenTransport(Protocol):
    async def connect(self, url: str, headers: Mapping[str, str]) -> None: ...

    async def send_json(self, payload: Mapping[str, Any]) -> None: ...

    async def receive_json(self) -> Mapping[str, Any]: ...

    async def close(self) -> None: ...


class WebSocketTransport:
    def __init__(self) -> None:
        self._connection: Any = None

    async def connect(self, url: str, headers: Mapping[str, str]) -> None:
        if self._connection is not None:
            raise RuntimeError("transport is already connected")
        import websockets

        self._connection = await websockets.connect(
            url,
            additional_headers=dict(headers),
            max_size=None,
            ping_interval=20,
            ping_timeout=20,
        )

    async def send_json(self, payload: Mapping[str, Any]) -> None:
        if self._connection is None:
            raise RuntimeError("transport is not connected")
        try:
            await self._connection.send(json.dumps(payload, ensure_ascii=False))
        except Exception as exc:
            closed = _as_transport_closed(exc)
            if closed is not None:
                raise closed from exc
            raise

    async def receive_json(self) -> Mapping[str, Any]:
        if self._connection is None:
            raise RuntimeError("transport is not connected")
        try:
            raw = await self._connection.recv()
        except Exception as exc:
            closed = _as_transport_closed(exc)
            if closed is not None:
                raise closed from exc
            raise
        if not isinstance(raw, str):
            raise ValueError("provider sent a non-text WebSocket message")
        decoded = json.loads(raw)
        if not isinstance(decoded, Mapping):
            raise ValueError("provider event must be a JSON object")
        return decoded

    async def close(self) -> None:
        connection, self._connection = self._connection, None
        if connection is not None:
            await connection.close()
