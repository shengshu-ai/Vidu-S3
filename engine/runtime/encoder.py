from __future__ import annotations

import queue
import struct
import subprocess
import threading
from contextlib import suppress
from dataclasses import dataclass

from imageio_ffmpeg import get_ffmpeg_exe


def watermark_filter(width: int) -> str:
    return (
        "drawtext=text='AI-generated'"
        f":fontcolor=white@0.15:fontsize={max(18, width // 32)}"
        ":x=w-tw-10:y=h-th-10:shadowcolor=black@0.10:shadowx=1:shadowy=1"
    )


@dataclass(frozen=True)
class Packet:
    kind: str
    codec: str
    pts_ms: int
    data: bytes
    keyframe: bool = False
    description: bytes | None = None
    codec_string: str | None = None
    frame_index: int | None = None
    package_index: int = 0
    package_start_ms: int = 0


def _start_code(buf: bytes, pos: int) -> tuple[int, int] | None:
    index = buf.find(b"\x00\x00\x01", pos)
    if index < 0:
        return None
    if index > 0 and buf[index - 1] == 0:
        return index - 1, 4
    return index, 3


class H264Encoder:
    def __init__(self, width: int, height: int, fps: float, *, flush_frames: bool = False) -> None:
        self.width = width
        self.height = height
        self.fps = fps
        self.packets: queue.Queue[Packet] = queue.Queue()
        self._pts: queue.Queue[tuple[int, int, int, int]] = queue.Queue()
        self._buffer = bytearray()
        self._current: list[bytes] = []
        self._sps: bytes | None = None
        self._pps: bytes | None = None
        self._description: bytes | None = None
        self._codec_string: str | None = None
        # FLV delimits the access unit without waiting for the next frame's AUD.
        output = ["-f", "h264"]
        if flush_frames:
            output = ["-filter_threads", "1", "-threads", "2",
                      "-flush_packets", "1", "-flvflags", "no_duration_filesize", "-f", "flv"]
        self.proc = subprocess.Popen(
            [
                get_ffmpeg_exe(), "-hide_banner", "-loglevel", "error",
                "-f", "rawvideo", "-pix_fmt", "rgb24",
                "-s", f"{width}x{height}", "-r", str(fps), "-i", "pipe:0",
                "-vf", watermark_filter(width),
                "-an", "-c:v", "libx264",
                "-preset", "ultrafast", "-tune", "zerolatency",
                "-profile:v", "baseline", "-level:v", "4.0",
                "-bf", "0", "-g", "24", "-keyint_min", "24", "-sc_threshold", "0",
                "-pix_fmt", "yuv420p",
                "-x264-params", "aud=1:repeat-headers=1",
                *output, "pipe:1",
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
        )
        self._reader = threading.Thread(target=self._read_flv if flush_frames else self._read, daemon=True)
        self._reader.start()

    def write_frame(
        self,
        frame: bytes | memoryview,
        *,
        pts_ms: int,
        frame_index: int,
        package_index: int = 0,
        package_start_ms: int = 0,
    ) -> None:
        assert self.proc.stdin is not None
        self._pts.put(
            (
                int(pts_ms),
                int(frame_index),
                int(package_index),
                int(package_start_ms),
            )
        )
        self.proc.stdin.write(frame)
        self.proc.stdin.flush()

    def _read_flv(self) -> None:
        assert self.proc.stdout is not None
        stream = self.proc.stdout
        header = stream.read(9)
        if len(header) != 9 or header[:3] != b"FLV":
            return
        stream.read(int.from_bytes(header[5:9], "big") - 9 + 4)
        while len(tag := stream.read(11)) == 11:
            payload = stream.read(int.from_bytes(tag[1:4], "big"))
            stream.read(4)
            if tag[0] != 9 or len(payload) < 5 or payload[0] & 0x0F != 7:
                continue
            if payload[1] == 0 and len(payload) >= 9:
                self._description = payload[5:]
                self._codec_string = f"avc1.{self._description[1:4].hex().upper()}"
            elif payload[1] == 1:
                self._emit(payload[5:], keyframe=payload[0] >> 4 == 1)

    def _read(self) -> None:
        assert self.proc.stdout is not None
        while True:
            chunk = self.proc.stdout.read1(65536)
            if not chunk:
                break
            self._buffer.extend(chunk)
            self._consume()
        self._consume(final=True)
        self._finalize()

    def _consume(self, final: bool = False) -> None:
        while True:
            first = _start_code(self._buffer, 0)
            if first is None:
                if final:
                    self._buffer.clear()
                return
            start, size = first
            second = _start_code(self._buffer, start + size)
            if second is None:
                if final:
                    nal = bytes(self._buffer[start + size:])
                    self._buffer.clear()
                    if nal:
                        self._on_nal(nal)
                return
            end, _ = second
            nal = bytes(self._buffer[start + size:end])
            del self._buffer[:end]
            self._on_nal(nal)

    def _on_nal(self, nal: bytes) -> None:
        if not nal:
            return
        kind = nal[0] & 0x1F
        if kind == 9:
            self._finalize()
            return
        if kind == 7:
            self._sps = nal
            self._build_description()
            return
        if kind == 8:
            self._pps = nal
            self._build_description()
            return
        self._current.append(nal)

    def _build_description(self) -> None:
        if self._sps is None or self._pps is None:
            return
        sps, pps = self._sps, self._pps
        self._description = (
            bytes([1, sps[1], sps[2], sps[3], 0xFF, 0xE1])
            + len(sps).to_bytes(2, "big") + sps
            + b"\x01" + len(pps).to_bytes(2, "big") + pps
        )
        self._codec_string = f"avc1.{sps[1]:02X}{sps[2]:02X}{sps[3]:02X}"

    def _finalize(self) -> None:
        if not self._current:
            return
        if not any((nal[0] & 0x1F) in (1, 5) for nal in self._current):
            self._current.clear()
            return
        data = b"".join(
            struct.pack("!I", len(nal)) + nal for nal in self._current
        )
        keyframe = any((nal[0] & 0x1F) == 5 for nal in self._current)
        self._current.clear()
        self._emit(data, keyframe=keyframe)

    def _emit(self, data: bytes, *, keyframe: bool) -> None:
        try:
            pts_ms, frame_index, package_index, package_start_ms = self._pts.get_nowait()
        except queue.Empty:
            return
        self.packets.put(
            Packet(
                kind="video",
                codec="h264",
                pts_ms=pts_ms,
                data=data,
                keyframe=keyframe,
                description=self._description,
                codec_string=self._codec_string,
                frame_index=frame_index,
                package_index=package_index,
                package_start_ms=package_start_ms,
            )
        )

    def close(self) -> None:
        if self.proc.stdin is not None:
            with suppress(BrokenPipeError):
                self.proc.stdin.close()
        self.proc.wait()
        self._reader.join(timeout=5)
        if self.proc.stdout is not None and not self._reader.is_alive():
            self.proc.stdout.close()


class OpusEncoder:
    def __init__(self, sample_rate: int = 48000, channels: int = 2) -> None:
        self.sample_rate = sample_rate
        self.channels = channels
        self.packets: queue.Queue[Packet] = queue.Queue()
        self.description: bytes | None = None
        self._buffer = bytearray()
        self._packet = bytearray()
        self._samples = 0
        self._input_samples = 0
        self._segments: list[tuple[int, int, int, int]] = []
        self.proc = subprocess.Popen(
            [
                get_ffmpeg_exe(), "-hide_banner", "-loglevel", "error",
                "-f", "s16le", "-ar", str(sample_rate), "-ac", str(channels),
                "-i", "pipe:0",
                "-c:a", "libopus", "-b:a", "64k",
                "-frame_duration", "20", "-application", "lowdelay",
                "-f", "ogg", "-page_duration", "20000",
                "-flush_packets", "1", "pipe:1",
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        )
        self._reader = threading.Thread(target=self._read, daemon=True)
        self._reader.start()

    def write_audio(
        self,
        pcm: bytes,
        *,
        package_index: int = 0,
        package_start_ms: int = 0,
    ) -> None:
        assert self.proc.stdin is not None
        frames = len(pcm) // 4
        if frames:
            start = self._input_samples
            self._input_samples = start + frames
            self._segments.append(
                (
                    start,
                    self._input_samples,
                    int(package_index),
                    int(package_start_ms),
                )
            )
        self.proc.stdin.write(pcm)
        self.proc.stdin.flush()

    def _read(self) -> None:
        assert self.proc.stdout is not None
        while True:
            chunk = self.proc.stdout.read1(65536)
            if not chunk:
                break
            self._buffer.extend(chunk)
            self._consume()
        self._consume(final=True)

    def _consume(self, final: bool = False) -> None:
        while True:
            index = self._buffer.find(b"OggS")
            if index < 0:
                if final:
                    self._buffer.clear()
                return
            if index:
                del self._buffer[:index]
            if len(self._buffer) < 27:
                return
            segments = self._buffer[26]
            header = 27 + segments
            if len(self._buffer) < header:
                return
            sizes = self._buffer[27:header]
            payload_size = sum(sizes)
            if len(self._buffer) < header + payload_size:
                return
            payload = bytes(self._buffer[header:header + payload_size])
            del self._buffer[:header + payload_size]
            offset = 0
            for size in sizes:
                self._packet.extend(payload[offset:offset + size])
                offset += size
                if size < 255:
                    self._on_packet(bytes(self._packet))
                    self._packet.clear()

    def _on_packet(self, packet: bytes) -> None:
        if packet.startswith(b"OpusHead"):
            self.description = packet
            return
        if packet.startswith(b"OpusTags"):
            return
        sample = self._samples
        while len(self._segments) > 1 and sample >= self._segments[0][1]:
            self._segments.pop(0)
        if self._segments:
            start, _end, package_index, package_start_ms = self._segments[0]
            pts_ms = package_start_ms + (sample - start) * 1000 // self.sample_rate
        else:
            package_index = 0
            package_start_ms = 0
            pts_ms = sample * 1000 // self.sample_rate
        self._samples += 960
        self.packets.put(
            Packet(
                kind="audio",
                codec="opus",
                pts_ms=pts_ms,
                data=packet,
                description=self.description,
                codec_string="opus",
                package_index=package_index,
                package_start_ms=package_start_ms,
            )
        )

    def close(self) -> None:
        if self.proc.stdin is not None:
            self.proc.stdin.close()
        self.proc.wait()
        self._reader.join(timeout=5)
        if self.proc.stdout is not None and not self._reader.is_alive():
            self.proc.stdout.close()


class AACEncoder(OpusEncoder):
    """Software AAC-LC encoder; emits raw access units and AudioSpecificConfig."""

    def __init__(self, sample_rate: int = 48000, channels: int = 2) -> None:
        if sample_rate != 48000 or channels != 2:
            raise ValueError("AAC moderation output requires 48 kHz stereo PCM")
        self.sample_rate = sample_rate
        self.channels = channels
        self.packets: queue.Queue[Packet] = queue.Queue()
        self.description: bytes | None = None
        self._buffer = bytearray()
        # FFmpeg's native AAC encoder has one 1024-sample priming frame.
        self._samples = -1024
        self._input_samples = 0
        self._segments: list[tuple[int, int, int, int]] = []
        self.proc = subprocess.Popen(
            [
                get_ffmpeg_exe(), "-hide_banner", "-loglevel", "error",
                "-probesize", "32", "-analyzeduration", "0",
                "-f", "s16le", "-ar", str(sample_rate), "-ac", str(channels),
                "-i", "pipe:0", "-c:a", "aac", "-profile:a", "aac_low",
                "-b:a", "96k", "-f", "adts", "-flush_packets", "1", "pipe:1",
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        )
        self._reader = threading.Thread(target=self._read, daemon=True)
        self._reader.start()

    def _consume(self, final: bool = False) -> None:
        while len(self._buffer) >= 7:
            if self._buffer[0] != 0xFF or self._buffer[1] & 0xF6 != 0xF0:
                raise ValueError("invalid ADTS stream from AAC encoder")
            header = self._buffer
            header_size = 7 if header[1] & 1 else 9
            size = ((header[3] & 3) << 11) | (header[4] << 3) | (header[5] >> 5)
            if size < header_size:
                raise ValueError("invalid ADTS frame length")
            if len(header) < size:
                return
            object_type = (header[2] >> 6) + 1
            frequency_index = (header[2] >> 2) & 15
            channels = ((header[2] & 1) << 2) | (header[3] >> 6)
            self.description = bytes([
                (object_type << 3) | (frequency_index >> 1),
                ((frequency_index & 1) << 7) | (channels << 3),
            ])
            samples = 1024 * ((header[6] & 3) + 1)
            packet = bytes(header[header_size:size])
            del self._buffer[:size]
            sample = max(0, self._samples)
            while len(self._segments) > 1 and sample >= self._segments[0][1]:
                self._segments.pop(0)
            if self._segments:
                start, _end, package_index, package_start_ms = self._segments[0]
                pts_ms = package_start_ms + (sample - start) * 1000 // self.sample_rate
            else:
                package_index, package_start_ms = 0, 0
                pts_ms = sample * 1000 // self.sample_rate
            self._samples += samples
            self.packets.put(Packet(
                kind="audio", codec="aac", pts_ms=max(0, pts_ms), data=packet,
                description=self.description, package_index=package_index,
                package_start_ms=package_start_ms,
            ))

    def close(self) -> None:
        if self.proc.stdin is not None:
            self.proc.stdin.close()
        try:
            self.proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait()
        self._reader.join(timeout=5)
        if self.proc.stdout is not None and not self._reader.is_alive():
            self.proc.stdout.close()
        if self.proc.returncode:
            raise RuntimeError("AAC encoder failed")
