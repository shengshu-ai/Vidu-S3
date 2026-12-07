from __future__ import annotations

import io
import json
import socket
import struct
import time

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch


def connect(path: str, timeout_s: float = 600.0) -> socket.socket:
    deadline = time.monotonic() + timeout_s
    while True:
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            sock.connect(path)
            return sock
        except OSError:
            sock.close()
            if time.monotonic() >= deadline:
                raise
            time.sleep(0.2)


def broadcast_tensors(
    device: torch.device, *values: torch.Tensor | None,
) -> tuple[torch.Tensor | None, ...]:
    """Send rank 0's optional tensors to the local NCCL group.

    The source defines both the number and shape of values.
    """
    import torch
    import torch.distributed as dist

    source = dist.get_rank() == 0
    metadata = [
        [(value.shape, value.dtype) if value is not None else None for value in values]
        if source else None
    ]
    dist.broadcast_object_list(metadata, src=0, device=device)
    tensors = []
    for index, spec in enumerate(metadata[0]):
        if spec is None:
            tensors.append(None)
            continue
        shape, dtype = spec
        tensor = values[index].to(device).contiguous() if source else torch.empty(shape, dtype=dtype, device=device)
        dist.broadcast(tensor, src=0)
        tensors.append(tensor)
    return tuple(tensors)


def send_frame(sock: socket.socket, header: dict, payload: bytes | None = None) -> None:
    head = json.dumps(header, separators=(",", ":")).encode()
    data = payload or b""
    sock.sendall(struct.pack("!II", len(head), len(data)) + head + data)


def recv_frame(sock: socket.socket) -> tuple[dict, bytes] | None:
    head = _recv_exact(sock, 8)
    if head is None:
        return None
    head_len, data_len = struct.unpack("!II", head)
    raw = _recv_exact(sock, head_len)
    data = _recv_exact(sock, data_len) if data_len else b""
    if raw is None or data is None:
        return None
    return json.loads(raw), data


def send_msg(sock: socket.socket, obj) -> None:
    import torch

    buf = io.BytesIO()
    torch.save(obj, buf)
    data = buf.getvalue()
    sock.sendall(struct.pack("!Q", len(data)) + data)


def recv_msg(sock: socket.socket):
    import torch

    head = _recv_exact(sock, 8)
    if head is None:
        return None
    size = struct.unpack("!Q", head)[0]
    body = _recv_exact(sock, size)
    if body is None:
        return None
    return torch.load(io.BytesIO(body), weights_only=False)


def _recv_exact(sock: socket.socket, size: int) -> bytes | None:
    buf = bytearray()
    while len(buf) < size:
        part = sock.recv(size - len(buf))
        if not part:
            return None
        buf.extend(part)
    return bytes(buf)
