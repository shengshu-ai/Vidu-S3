"""Embedded RTMP playback for the application's encoded live streams."""
from __future__ import annotations

import asyncio
import secrets
import struct
from dataclasses import dataclass, field


def amf_encode(value) -> bytes:
    if value is None:
        return b"\x05"
    if isinstance(value, bool):
        return b"\x01" + bytes([value])
    if isinstance(value, (int, float)):
        return b"\x00" + struct.pack("!d", value)
    if isinstance(value, str):
        data = value.encode("utf-8")
        return b"\x02" + len(data).to_bytes(2, "big") + data
    if isinstance(value, dict):
        result = bytearray(b"\x03")
        for key, item in value.items():
            data = key.encode("utf-8")
            result.extend(len(data).to_bytes(2, "big") + data + amf_encode(item))
        return bytes(result) + b"\x00\x00\x09"
    raise ValueError("unsupported AMF value")


def amf_decode(data: bytes) -> list:
    position = 0
    def take(size):
        nonlocal position
        if size < 0 or position + size > len(data):
            raise ValueError("truncated AMF data")
        result = data[position:position + size]
        position += size
        return result
    def value(depth=0):
        if depth > 8:
            raise ValueError("AMF nesting limit")
        kind = take(1)[0]
        if kind == 0:
            return struct.unpack("!d", take(8))[0]
        if kind == 1:
            return bool(take(1)[0])
        if kind in (5, 6):
            return None
        if kind in (2, 12):
            return take(int.from_bytes(take(2 if kind == 2 else 4), "big")).decode("utf-8")
        if kind in (3, 8):
            if kind == 8:
                take(4)
            result = {}
            while True:
                size = int.from_bytes(take(2), "big")
                if not size and data[position:position + 1] == b"\x09":
                    take(1)
                    return result
                if len(result) >= 64:
                    raise ValueError("AMF object limit")
                key = take(size).decode("utf-8")
                result[key] = value(depth + 1)
        if kind == 10:
            count = int.from_bytes(take(4), "big")
            if count > 64:
                raise ValueError("AMF array limit")
            return [value(depth + 1) for _ in range(count)]
        raise ValueError("unsupported AMF type")
    result = []
    while position < len(data):
        if len(result) >= 64:
            raise ValueError("AMF command limit")
        result.append(value())
    return result


@dataclass
class _Chunk:
    timestamp: int
    delta: int
    size: int
    kind: int
    stream_id: int
    extended: bool
    data: bytearray = field(default_factory=bytearray)


class _Connection:
    def __init__(self, reader, writer, get_stream):
        self.reader, self.writer = reader, writer
        self.get_stream = get_stream
        self.chunk_size = 128
        self.output_chunk_size = 4096
        self.states: dict[int, _Chunk] = {}
        self.lock = asyncio.Lock()
        self.app = ""
        self.play_task = None

    async def send(self, kind, body, timestamp=0, stream_id=0, csid=3):
        stamp = min(timestamp, 0xFFFFFF)
        extra = timestamp.to_bytes(4, "big") if stamp == 0xFFFFFF else b""
        first = bytes([csid]) + stamp.to_bytes(3, "big") + len(body).to_bytes(3, "big") + bytes([kind]) + stream_id.to_bytes(4, "little") + extra
        pieces = [first + body[:self.output_chunk_size]]
        for offset in range(self.output_chunk_size, len(body), self.output_chunk_size):
            pieces.append(bytes([0xC0 | csid]) + extra + body[offset:offset + self.output_chunk_size])
        async with self.lock:
            self.writer.write(b"".join(pieces))
            await asyncio.wait_for(self.writer.drain(), 10)

    async def command(self, *values, stream_id=0):
        await self.send(20, b"".join(amf_encode(value) for value in values), stream_id=stream_id)

    async def message(self):
        while True:
            basic = (await self.reader.readexactly(1))[0]
            fmt, csid = basic >> 6, basic & 63
            if csid == 0:
                csid = (await self.reader.readexactly(1))[0] + 64
            elif csid == 1:
                csid = int.from_bytes(await self.reader.readexactly(2), "little") + 64
            previous = self.states.get(csid)
            if fmt == 0:
                header = await self.reader.readexactly(11)
                stamp = int.from_bytes(header[:3], "big")
                extended = stamp == 0xFFFFFF
                if extended:
                    stamp = int.from_bytes(await self.reader.readexactly(4), "big")
                state = _Chunk(stamp, 0, int.from_bytes(header[3:6], "big"), header[6], int.from_bytes(header[7:], "little"), extended)
                if len(self.states) >= 16 and csid not in self.states:
                    raise ValueError("RTMP chunk stream limit")
                self.states[csid] = state
            elif previous is None:
                raise ValueError("missing RTMP chunk header")
            elif fmt in (1, 2):
                header = await self.reader.readexactly(7 if fmt == 1 else 3)
                delta = int.from_bytes(header[:3], "big")
                extended = delta == 0xFFFFFF
                if extended:
                    delta = int.from_bytes(await self.reader.readexactly(4), "big")
                state = _Chunk(previous.timestamp + delta, delta,
                    int.from_bytes(header[3:6], "big") if fmt == 1 else previous.size,
                    header[6] if fmt == 1 else previous.kind, previous.stream_id, extended)
                self.states[csid] = state
            else:
                state = previous
                if state.extended:
                    await self.reader.readexactly(4)
                if len(state.data) == state.size:
                    state.data = bytearray()
                    state.timestamp += state.delta
            if state.size > 65536:
                raise ValueError("RTMP inbound message too large")
            count = min(self.chunk_size, state.size - len(state.data))
            state.data.extend(await self.reader.readexactly(count))
            if len(state.data) == state.size:
                return state.kind, bytes(state.data), state.stream_id

    async def play(self, name):
        stream = self.get_stream(self.app, name)
        if stream is None:
            await self.command("onStatus", 0, None, {"level": "error", "code": "NetStream.Play.StreamNotFound"}, stream_id=1)
            self.writer.close()
            return
        try:
            subscriber = stream.subscribe()
        except (ValueError, OverflowError):
            self.writer.close()
            return
        try:
            await self.send(4, b"\0\0" + (1).to_bytes(4, "big"), csid=2)
            for status in ("NetStream.Play.Reset", "NetStream.Play.Start"):
                await self.command("onStatus", 0, None, {"level": "status", "code": status, "description": "Live stream"}, stream_id=1)
            await self.send(18, amf_encode("|RtmpSampleAccess") + amf_encode(True) + amf_encode(True), stream_id=1, csid=5)
            async for data in stream.chunks(subscriber):
                offset = 13 if data.startswith(b"FLV") else 0
                while offset < len(data):
                    kind = data[offset]
                    size = int.from_bytes(data[offset + 1:offset + 4], "big")
                    stamp = int.from_bytes(data[offset + 4:offset + 7], "big") | (data[offset + 7] << 24)
                    body = data[offset + 11:offset + 11 + size]
                    await self.send(kind, body, stamp, stream_id=1, csid=6 if kind == 9 else 4)
                    offset += 15 + size
        finally:
            stream.subscribers.discard(subscriber)
            self.writer.close()

    async def run(self):
        hello = await asyncio.wait_for(self.reader.readexactly(1537), 5)
        if hello[0] != 3:
            raise ValueError("unsupported RTMP version")
        self.writer.write(b"\x03" + b"\0" * 8 + secrets.token_bytes(1528) + hello[1:])
        await self.writer.drain()
        await asyncio.wait_for(self.reader.readexactly(1536), 5)
        # The chunk-size control message must itself use the original 128-byte chunks.
        await self.send(1, (4096).to_bytes(4, "big"), csid=2)
        while True:
            if self.play_task is None:
                kind, data, stream_id = await asyncio.wait_for(self.message(), 10)
            else:
                kind, data, stream_id = await self.message()
            if kind == 1:
                size = int.from_bytes(data, "big") & 0x7FFFFFFF
                if len(data) != 4 or not 1 <= size <= 65536:
                    raise ValueError("invalid RTMP chunk size")
                self.chunk_size = size
            elif kind == 4 and len(data) >= 6 and data[:2] == b"\0\x06":
                await self.send(4, b"\0\x07" + data[2:6], csid=2)
            elif kind in (20, 17):
                values = amf_decode(data[1:] if kind == 17 else data)
                if len(values) < 2:
                    raise ValueError("invalid RTMP command")
                command, transaction = values[:2]
                if command == "connect":
                    options = values[2] if len(values) > 2 else {}
                    self.app = str(options.get("app", "")).split("?", 1)[0]
                    await self.send(5, (2500000).to_bytes(4, "big"), csid=2)
                    await self.send(6, (2500000).to_bytes(4, "big") + b"\x02", csid=2)
                    await self.command("_result", transaction, {"fmsVer": "FMS/3,5,7,7009", "capabilities": 31}, {"level": "status", "code": "NetConnection.Connect.Success", "objectEncoding": 0})
                elif command == "createStream":
                    await self.command("_result", transaction, None, 1)
                elif command == "getStreamLength":
                    await self.command("_result", transaction, None, 0)
                elif command == "play" and len(values) >= 4:
                    if self.play_task is not None:
                        raise ValueError("RTMP connection already playing")
                    self.play_task = asyncio.create_task(self.play(str(values[3])))
                elif command in ("closeStream", "deleteStream"):
                    return
                elif command == "publish":
                    await self.command("onStatus", 0, None, {"level": "error", "code": "NetStream.Publish.BadName"}, stream_id=stream_id)
                    return


class RtmpServer:
    def __init__(self, get_stream, *, host="0.0.0.0", port=1935):
        self.get_stream, self.host, self.port = get_stream, host, port
        self.server = None
        self.connections: set[asyncio.Task] = set()

    async def start(self):
        self.server = await asyncio.start_server(self.handle, self.host, self.port)
        self.port = self.server.sockets[0].getsockname()[1]

    async def handle(self, reader, writer):
        task = asyncio.current_task()
        if len(self.connections) >= 16:
            writer.close()
            return
        self.connections.add(task)
        connection = _Connection(reader, writer, self.get_stream)
        try:
            await connection.run()
        except (asyncio.IncompleteReadError, ConnectionError, TimeoutError, ValueError, UnicodeError, TypeError, AttributeError):
            pass
        finally:
            if connection.play_task is not None:
                connection.play_task.cancel()
                await asyncio.gather(connection.play_task, return_exceptions=True)
            writer.close()
            try:
                await writer.wait_closed()
            except ConnectionError:
                pass
            self.connections.discard(task)

    async def close(self):
        if self.server is not None:
            self.server.close()
            await self.server.wait_closed()
        tasks = tuple(self.connections)
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
