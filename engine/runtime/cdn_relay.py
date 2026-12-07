"""Remux encoded video and optional audio to an operator-configured RTMP endpoint."""
from __future__ import annotations

import asyncio
from contextlib import suppress

from imageio_ffmpeg import get_ffmpeg_exe


class CdnRelay:
    def __init__(self, stream, push_url: str):
        self.stream, self.push_url = stream, push_url
        self.process = None
        self.writer_task = None
        self.progress_task = None
        self.started = asyncio.Event()
        self.subscriber = None
        self.closed = False

    async def start(self):
        self.subscriber = self.stream.subscribe()
        try:
            self.process = await asyncio.create_subprocess_exec(
                get_ffmpeg_exe(), "-hide_banner", "-loglevel", "error",
                "-probesize", "32768", "-analyzeduration", "100000",
                "-f", "flv", "-i", "pipe:0", "-map", "0:v:0", "-map", "0:a:0?",
                "-progress", "pipe:1", "-nostats",
                "-c", "copy", "-f", "flv", "-flvflags", "no_duration_filesize", self.push_url,
                stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.DEVNULL,  # FFmpeg may include signed URLs in errors.
            )
            if self.closed:
                with suppress(ProcessLookupError):
                    self.process.kill()
                await self.process.wait()
                raise RuntimeError("CDN relay closed during startup")
        except BaseException:
            self.stream.subscribers.discard(self.subscriber)
            raise
        self.writer_task = asyncio.create_task(self._write())
        self.progress_task = asyncio.create_task(self._read_progress())

    async def _read_progress(self):
        while line := await self.process.stdout.readline():
            if line.startswith(b"frame="):
                try:
                    if int(line.partition(b"=")[2]) > 0:
                        self.started.set()
                except ValueError:
                    pass

    async def wait_started(self, timeout=10):
        ready = asyncio.create_task(self.started.wait())
        exited = asyncio.create_task(self.process.wait())
        try:
            done, _ = await asyncio.wait((ready, exited), timeout=timeout, return_when=asyncio.FIRST_COMPLETED)
            if ready not in done or exited in done:
                raise RuntimeError("CDN publisher did not start")
        finally:
            for task in (ready, exited):
                task.cancel()
            await asyncio.gather(ready, exited, return_exceptions=True)

    async def _write(self):
        try:
            async for data in self.stream.chunks(self.subscriber):
                if self.closed:
                    return
                self.process.stdin.write(data)
                await asyncio.wait_for(self.process.stdin.drain(), 10)
        except (BrokenPipeError, ConnectionError, TimeoutError):
            pass
        finally:
            self.stream.subscribers.discard(self.subscriber)
            self.process.stdin.close()

    async def wait(self):
        exited = asyncio.create_task(self.process.wait())
        try:
            await asyncio.wait((exited, self.writer_task), return_when=asyncio.FIRST_COMPLETED)
            if not self.closed and not self.stream.closed:
                raise RuntimeError("CDN relay stopped unexpectedly")
        finally:
            exited.cancel()
            await asyncio.gather(exited, return_exceptions=True)

    async def close(self):
        if self.closed:
            return
        self.closed = True
        if self.writer_task is not None:
            self.writer_task.cancel()
            await asyncio.gather(self.writer_task, return_exceptions=True)
        if self.process is not None and self.process.returncode is None:
            with suppress(ProcessLookupError):
                self.process.terminate()
            try:
                await asyncio.wait_for(self.process.wait(), 3)
            except TimeoutError:
                with suppress(ProcessLookupError):
                    self.process.kill()
                await self.process.wait()
        if self.progress_task is not None:
            await asyncio.gather(self.progress_task, return_exceptions=True)
