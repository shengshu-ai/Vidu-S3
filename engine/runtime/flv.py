"""HTTP-FLV fanout using the same H.264 access units as browser playback."""
from __future__ import annotations

import asyncio
import base64
from collections import deque
from dataclasses import dataclass, field


def flv_tag(kind: int, timestamp: int, payload: bytes) -> bytes:
    if not 0 <= timestamp <= 0xFFFFFFFF or len(payload) > 0xFFFFFF:
        raise ValueError("FLV tag exceeds format limits")
    header = (
        bytes([kind]) + len(payload).to_bytes(3, "big")
        + (timestamp & 0xFFFFFF).to_bytes(3, "big")
        + bytes([timestamp >> 24]) + b"\0\0\0"
    )
    return header + payload + (11 + len(payload)).to_bytes(4, "big")


@dataclass(eq=False)
class _Subscriber:
    queue: asyncio.Queue = field(default_factory=lambda: asyncio.Queue(maxsize=256))
    size: int = 0


class FlvStream:
    MAX_BUFFER = 8 * 1024 * 1024
    MAX_SUBSCRIBERS = 4
    HEADER = b"FLV\x01\x05\x00\x00\x00\x09\x00\x00\x00\x00"

    def __init__(self, *, has_audio: bool = True) -> None:
        self.header = self.HEADER if has_audio else b"FLV\x01\x01\x00\x00\x00\x09\x00\x00\x00\x00"
        self.required_codecs = ("h264", "aac") if has_audio else ("h264",)
        self.configs: dict[str, bytes] = {}
        self.gop: deque[bytes] = deque()
        self.gop_size = 0
        self.have_keyframe = False
        self.ready = asyncio.Event()
        self.closed = False
        self.subscribers: set[_Subscriber] = set()
        self.last_pts: dict[str, int] = {}

    def feed(self, header: dict, payload: bytes) -> None:
        if self.closed:
            return
        kind = header.get("kind")
        if kind == "config":
            codec = header.get("codec")
            if codec not in ("h264", "aac"):
                return
            description = base64.b64decode(header["description"], validate=True)
            body = b"\x17\x00\x00\x00\x00" + description if codec == "h264" else b"\xaf\x00" + description
            tag = flv_tag(9 if codec == "h264" else 8, 0, body)
            if self.configs.get(codec) != tag:
                self.configs[codec] = tag
                self._publish(tag)
        elif kind in ("video", "audio") and header.get("codec") in ("h264", "aac"):
            codec = header["codec"]
            pts = int(header["pts_ms"])
            if pts < self.last_pts.get(codec, 0):
                raise ValueError("moderation media timestamps moved backwards")
            self.last_pts[codec] = pts
            keyframe = codec == "h264" and bool(header.get("keyframe"))
            if codec == "h264":
                body = bytes([0x17 if keyframe else 0x27]) + b"\x01\x00\x00\x00" + payload
            else:
                body = b"\xaf\x01" + payload
            tag = flv_tag(9 if codec == "h264" else 8, pts, body)
            if keyframe:
                self.gop.clear()
                self.gop_size = 0
                self.have_keyframe = True
            if self.have_keyframe:
                self.gop.append(tag)
                self.gop_size += len(tag)
                if self.gop_size > self.MAX_BUFFER:
                    self.gop.clear()
                    self.gop_size = 0
                    self.have_keyframe = False
                    self.ready.clear()
            self._publish(tag)
        if self.have_keyframe and all(codec in self.configs for codec in self.required_codecs):
            self.ready.set()

    def _publish(self, tag: bytes) -> None:
        for subscriber in tuple(self.subscribers):
            if subscriber.queue.full() or subscriber.size + len(tag) > self.MAX_BUFFER:
                self._drop(subscriber)
                continue
            subscriber.queue.put_nowait(tag)
            subscriber.size += len(tag)

    def _drop(self, subscriber: _Subscriber) -> None:
        self.subscribers.discard(subscriber)
        while not subscriber.queue.empty():
            subscriber.queue.get_nowait()
        subscriber.size = 0
        subscriber.queue.put_nowait(None)

    def subscribe(self) -> _Subscriber:
        if self.closed or not self.ready.is_set():
            raise ValueError("moderation stream is not ready")
        if len(self.subscribers) >= self.MAX_SUBSCRIBERS:
            raise OverflowError("moderation stream subscriber limit reached")
        subscriber = _Subscriber()
        bootstrap = self.header + b"".join(self.configs[codec] for codec in self.required_codecs) + b"".join(self.gop)
        subscriber.queue.put_nowait(bootstrap)
        subscriber.size = len(bootstrap)
        self.subscribers.add(subscriber)
        return subscriber

    async def chunks(self, subscriber: _Subscriber):
        try:
            while True:
                chunk = await subscriber.queue.get()
                if chunk is None:
                    return
                subscriber.size -= len(chunk)
                yield chunk
        finally:
            self.subscribers.discard(subscriber)

    def close(self) -> None:
        self.closed = True
        self.ready.set()
        for subscriber in tuple(self.subscribers):
            self._drop(subscriber)
        self.gop.clear()
        self.gop_size = 0
