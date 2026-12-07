from __future__ import annotations

import base64
import queue as thread_queue
import socket
import threading
import time

import numpy as np

from .encoder import AACEncoder, H264Encoder, OpusEncoder
from .ipc import send_frame


class PackageEncoder:
    """Encode packages on CPU while rank0 resumes GPU decode."""

    def __init__(
        self,
        media: socket.socket,
        media_lock: threading.Lock,
        *,
        width: int,
        height: int,
        fps: float,
        audio_aac: bool = False,
    ) -> None:
        self.media = media
        self.media_lock = media_lock
        self.width = width
        self.height = height
        self.fps = fps
        self.video = H264Encoder(width, height, fps)
        self.audio = OpusEncoder()
        self.aac = AACEncoder() if audio_aac else None
        self.video_jobs: thread_queue.Queue = thread_queue.Queue(maxsize=2)
        self.audio_jobs: thread_queue.Queue = thread_queue.Queue(maxsize=4)
        self.stop = threading.Event()
        self.video_config_sent = False
        self.audio_configs_sent: set[str] = set()
        self.video_worker = threading.Thread(
            target=self._video_loop, name="package-video-encode", daemon=True
        )
        self.audio_worker = threading.Thread(
            target=self._audio_loop, name="package-audio-encode", daemon=True
        )
        self.sender = threading.Thread(
            target=self._send_loop, name="package-egress", daemon=True
        )
        self.video_worker.start()
        self.audio_worker.start()
        self.sender.start()

    def submit_video(
        self,
        frames: np.ndarray,
        frame_index: int,
        package_index: int,
        package_start_ms: int,
    ) -> None:
        self.video_jobs.put(
            (
                [np.ascontiguousarray(frame) for frame in frames],
                frame_index,
                package_index,
                package_start_ms,
            )
        )

    def submit_audio(
        self,
        pcm: bytes,
        package_index: int,
        package_start_ms: int,
    ) -> None:
        if pcm:
            self.audio_jobs.put((pcm, package_index, package_start_ms))

    def _video_loop(self) -> None:
        while True:
            job = self.video_jobs.get()
            if job is None:
                return
            frames, frame_index, package_index, package_start_ms = job
            for offset, frame in enumerate(frames):
                self.video.write_frame(
                    frame.tobytes(),
                    pts_ms=package_start_ms + round(offset * 1000.0 / self.fps),
                    frame_index=frame_index + offset,
                    package_index=package_index,
                    package_start_ms=package_start_ms,
                )

    def _audio_loop(self) -> None:
        while True:
            job = self.audio_jobs.get()
            if job is None:
                return
            pcm, package_index, package_start_ms = job
            self.audio.write_audio(
                pcm,
                package_index=package_index,
                package_start_ms=package_start_ms,
            )
            if self.aac is not None:
                self.aac.write_audio(
                    pcm, package_index=package_index, package_start_ms=package_start_ms,
                )

    def _send_config(self, packet) -> None:
        if packet.kind == "video":
            if self.video_config_sent or packet.description is None:
                return
            self.video_config_sent = True
            self._send(
                {
                    "kind": "config",
                    "media": "video",
                    "codec": packet.codec,
                    "codec_string": packet.codec_string,
                    "description": base64.b64encode(packet.description).decode(),
                    "width": self.width,
                    "height": self.height,
                    "fps": self.fps,
                }
            )
        else:
            if packet.codec in self.audio_configs_sent or packet.description is None:
                return
            self.audio_configs_sent.add(packet.codec)
            self._send(
                {
                    "kind": "config",
                    "media": "audio",
                    "codec": packet.codec,
                    "description": base64.b64encode(packet.description).decode(),
                    "sample_rate": 48000,
                    "channels": 2,
                }
            )

    def _send(self, header: dict, payload: bytes | None = None) -> None:
        with self.media_lock:
            send_frame(self.media, header, payload)

    def _send_loop(self) -> None:
        while True:
            sent = False
            for encoder in (self.video, self.audio, self.aac):
                if encoder is None:
                    continue
                try:
                    packet = encoder.packets.get_nowait()
                except thread_queue.Empty:
                    continue
                sent = True
                self._send_config(packet)
                if packet.kind == "video":
                    self._send(
                        {
                            "kind": "video",
                            "codec": packet.codec,
                            "pts_ms": packet.pts_ms,
                            "keyframe": packet.keyframe,
                            "frame_index": packet.frame_index,
                            "width": self.width,
                            "height": self.height,
                            "byte_length": len(packet.data),
                        },
                        packet.data,
                    )
                else:
                    self._send(
                        {
                            "kind": "audio",
                            "codec": packet.codec,
                            "pts_ms": packet.pts_ms,
                            "byte_length": len(packet.data),
                        },
                        packet.data,
                    )
            if self.stop.is_set() and not sent:
                return
            if not sent:
                time.sleep(0.002)

    def close(self) -> None:
        self.video_jobs.put(None)
        self.audio_jobs.put(None)
        self.video_worker.join()
        self.audio_worker.join()
        self.video.close()
        self.audio.close()
        if self.aac is not None:
            self.aac.close()
        self.stop.set()
        self.sender.join(timeout=5)
