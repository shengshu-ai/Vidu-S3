from __future__ import annotations

import io
import struct
import sys
from multiprocessing.shared_memory import SharedMemory

import numpy as np
import torch


class SharedChunkQueue:
    """Host shared-memory slots for pickled chunk dicts; acks travel on the control socket."""

    def __init__(self, slots: int, slot_size: int, name: str | None = None, create: bool = False):
        self.slots = slots
        self.slot_size = slot_size
        if create:
            self.shm = SharedMemory(name=name, create=True, size=slots * slot_size)
        else:
            # The worker that created the slots owns their lifetime.
            options = {"track": False} if sys.version_info >= (3, 13) else {}
            self.shm = SharedMemory(name=name, **options)
        self.buf = np.ndarray((slots * slot_size,), dtype=np.uint8, buffer=self.shm.buf)

    def put(self, slot: int, obj) -> None:
        bio = io.BytesIO()
        torch.save(obj, bio)
        data = bio.getvalue()
        if len(data) + 8 > self.slot_size:
            raise ValueError(f"chunk {len(data)}B does not fit slot {self.slot_size}B")
        off = slot * self.slot_size
        self.buf[off:off + 8] = np.frombuffer(struct.pack("!Q", len(data)), dtype=np.uint8)
        self.buf[off + 8:off + 8 + len(data)] = np.frombuffer(data, dtype=np.uint8)

    def get(self, slot: int):
        off = slot * self.slot_size
        size = struct.unpack("!Q", self.buf[off:off + 8].tobytes())[0]
        data = self.buf[off + 8:off + 8 + size].tobytes()
        return torch.load(io.BytesIO(data), weights_only=False)

    def close(self, unlink: bool = False) -> None:
        self.shm.close()
        if unlink:
            self.shm.unlink()
