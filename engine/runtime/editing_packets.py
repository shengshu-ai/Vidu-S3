"""Length-prefixed H.264 Annex B access units for browser Editing."""

import struct

import av
import numpy as np

LENGTH = struct.Struct("!I")
MAX_FRAME_BYTES = 2 * 1024 * 1024


def unpack_h264(payload, count):
    view = memoryview(payload)
    offset = 0
    frames = []
    for _ in range(count):
        if offset + LENGTH.size > len(view):
            raise ValueError("Incomplete Editing H.264 packet")
        size, = LENGTH.unpack_from(view, offset)
        offset += LENGTH.size
        if not 0 < size <= MAX_FRAME_BYTES or offset + size > len(view):
            raise ValueError("Invalid Editing H.264 frame size")
        frame = view[offset:offset + size]
        if frame[:3] != b"\x00\x00\x01" and frame[:4] != b"\x00\x00\x00\x01":
            raise ValueError("Editing source frames require H.264 Annex B")
        frames.append(frame)
        offset += size
    if offset != len(view):
        raise ValueError("Unexpected trailing bytes in Editing H.264 packet")
    return frames


class EditingInputDecoder:
    def __init__(self, source_size, model_size):
        self.source_size = source_size
        self.model_size = model_size
        self.codec = av.CodecContext.create("h264", "r")
        self.codec.thread_count = 1
        width, height = source_size
        # FFmpeg may allocate padded codec buffers before returning the visible frame.
        padded_width = ((width + 127) // 128) * 128
        padded_height = ((height + 63) // 64) * 64
        self.codec.options = {"max_pixels": str(padded_width * padded_height)}
        self.started = False

    def decode(self, frames, *, out=None):
        decoded = []
        stride = self.model_size[0] * self.model_size[1] * 3
        try:
            for index, frame in enumerate(frames):
                images = self.codec.decode(av.Packet(frame))
                if len(images) != 1 or images[0].is_corrupt:
                    raise ValueError("Each Editing H.264 access unit must decode to one complete frame")
                image = images[0]
                if (image.width, image.height) != self.source_size:
                    raise ValueError("Editing H.264 dimensions must match the negotiated source size")
                if not self.started and not image.key_frame:
                    raise ValueError("Editing H.264 input must start with a keyframe")
                self.started = True
                pixels = image.to_ndarray(width=self.model_size[0], height=self.model_size[1], format="rgb24")
                if out is None:
                    decoded.append(pixels.tobytes())
                else:
                    target = np.frombuffer(out, dtype=np.uint8, count=stride, offset=index * stride)
                    target.reshape(pixels.shape)[...] = pixels
        except av.FFmpegError as exc:
            raise ValueError("Could not decode an Editing H.264 frame") from exc
        return b"".join(decoded) if out is None else None
