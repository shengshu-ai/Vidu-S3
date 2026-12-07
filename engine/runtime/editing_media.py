"""Raw RGB and latent storage shared by the local Editing processes."""

import mmap
import os
from math import prod
from pathlib import Path


DEPTH = 3
MAX_PRESET = 512
# Under the 4:1 aspect limit, rounding both dimensions to 16 pixels adds
# less area than increasing the nominal side by 16 pixels.
MAX_SOURCE_BYTES = 4 * 3 * (MAX_PRESET + 16) ** 2
MAX_LATENT_BYTES = 1 << 20
PLANES = {
    "source": (0, MAX_SOURCE_BYTES),
    "encoded": (MAX_SOURCE_BYTES, MAX_LATENT_BYTES),
    "generated": (MAX_SOURCE_BYTES + MAX_LATENT_BYTES, MAX_LATENT_BYTES),
    "output": (MAX_SOURCE_BYTES + 2 * MAX_LATENT_BYTES, 4 * MAX_SOURCE_BYTES),
}
SLOT_BYTES = 5 * MAX_SOURCE_BYTES + 2 * MAX_LATENT_BYTES


class EditingMedia:
    """Each in-flight chunk owns one slot until its output is detached."""

    def __init__(self, path: Path, *, create=False):
        size = DEPTH * SLOT_BYTES
        with path.open("x+b" if create else "r+b") as file:
            if create:
                os.posix_fallocate(file.fileno(), 0, size)
            elif os.fstat(file.fileno()).st_size != size:
                raise ValueError("Invalid Editing shared buffer size")
            self.mapping = mmap.mmap(file.fileno(), size)

    def close(self):
        self.mapping.close()

    @staticmethod
    def _offset(slot, plane, size):
        start, capacity = PLANES[plane]
        if not 0 <= slot < DEPTH or not 0 < size <= capacity:
            raise ValueError("Editing chunk exceeds its shared buffer")
        return slot * SLOT_BYTES + start

    def view(self, slot, plane, size):
        start = self._offset(slot, plane, size)
        return memoryview(self.mapping)[start:start + size]

    def _tensor(self, slot, plane, shape, dtype):
        import torch

        count = prod(shape)
        start = self._offset(slot, plane, count * dtype.itemsize)
        return torch.frombuffer(self.mapping, dtype=dtype, count=count, offset=start).reshape(shape)

    def put_tensor(self, slot, plane, tensor):
        shape = tuple(tensor.shape)
        self._tensor(slot, plane, shape, tensor.dtype).copy_(tensor)
        return shape, tensor.dtype

    def to_device(self, slot, plane, metadata, device):
        # A blocking copy keeps the slot reusable after the worker replies.
        return self._tensor(slot, plane, *metadata).to(device, copy=True)
