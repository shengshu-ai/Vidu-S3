"""Bounded, ordered overlap of the two Editing GPU groups and egress."""

import asyncio
import time

from .editing_media import DEPTH
from .editing_packets import EditingInputDecoder


def milliseconds(start):
    return round((time.perf_counter() - start) * 1000, 3)


class EditingPipeline:
    def __init__(self, supervisor, source_size, model_size, publish, complete):
        self.supervisor = supervisor
        self.media = supervisor.media
        self.model_size = model_size
        self.decoder = EditingInputDecoder(source_size, model_size)
        self.depth = DEPTH
        self.publish = publish
        self.complete = complete
        self.error = asyncio.get_running_loop().create_future()
        self.jobs = set()
        self.tail = None
        self.closed = False
        self.inflight = 0

    def submit(self, index, count, payload, arrived):
        self.inflight += 1
        signals = tuple(asyncio.Event() for _ in range(5))
        job = asyncio.create_task(self._chunk(index, count, payload, arrived, self.tail, signals))
        self.jobs.add(job)
        job.add_done_callback(self.jobs.discard)
        self.tail = signals

    def prepare_source(self, slot, count, payload):
        if self.media is None:
            return self.decoder.decode(payload)
        size = count * self.model_size[0] * self.model_size[1] * 3
        with self.media.view(slot, "source", size) as target:
            self.decoder.decode(payload, out=target)
        return size

    def output_pixels(self, slot, count, output):
        size = count * self.model_size[0] * self.model_size[1] * 12
        if self.media is None:
            pixels = output["pixels"]
            if len(pixels) != size:
                raise RuntimeError("Editing output geometry does not match the source chunk")
            return memoryview(pixels)
        if output["output_size"] != size:
            raise RuntimeError("Editing output geometry does not match the source chunk")
        return self.media.view(slot, "output", size)

    async def _chunk(self, index, count, payload, arrived, previous, signals):
        async def stage(order, function, *args):
            if previous:
                await previous[order].wait()
            if self.closed or self.error.done():
                return None
            start = time.perf_counter()
            result = await asyncio.to_thread(function, *args)
            signals[order].set()
            return result, milliseconds(start)

        try:
            slot = index % self.depth
            decoded = await stage(0, self.prepare_source, slot, count, payload)
            if decoded is None:
                return
            raw, input_decode = decoded
            encoded = await stage(1, self.supervisor.encode, raw, slot)
            if encoded is None:
                return
            source, source_rpc = encoded
            generated = await stage(2, self.supervisor.generate, source["latent"], slot)
            if generated is None:
                return
            backbone, backbone_rpc = generated
            refined = await stage(3, self.supervisor.refine, backbone["latent"], slot)
            if refined is None:
                return
            output, refiner_rpc = refined
            if previous:
                await previous[4].wait()
            if self.closed or self.error.done():
                return
            with self.output_pixels(slot, count, output) as pixels:
                output_encode, send_ms, output_bytes = await self.publish(index, count, pixels)
            total = milliseconds(arrived)
            queue_wait = max(0, total - (source_rpc + backbone_rpc + refiner_rpc + input_decode + output_encode + send_ms))
            timing = {
                **source["timing"], **backbone["timing"], **output["timing"],
                "source_rpc": source_rpc, "backbone_rpc": backbone_rpc, "refiner_rpc": refiner_rpc,
                "input_decode": input_decode, "output_encode": output_encode,
                "queue_wait": round(queue_wait, 3), "total": total,
                "graph": backbone["graph"],
            }
            for name, stage_metrics in (("source", source), ("backbone", backbone), ("refiner", output)):
                if "role_service_ms" in stage_metrics:
                    timing[f"{name}_role"] = stage_metrics["role_service_ms"]
                    timing[f"{name}_role_wait"] = stage_metrics["role_wait_ms"]
            self.inflight -= 1
            await self.complete(index, count, timing, send_ms, output_bytes)
        except Exception as exc:
            if not self.error.done():
                self.error.set_result(exc)
        finally:
            for signal in signals:
                signal.set()

    async def drain(self):
        if self.jobs:
            await asyncio.gather(*self.jobs)
        if self.error.done():
            raise self.error.result()

    async def close(self):
        self.closed = True
        if self.jobs:
            await asyncio.gather(*self.jobs)
