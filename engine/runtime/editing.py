"""Persistent Editing workers for the Backbone and Refiner GPU groups."""

from __future__ import annotations

import argparse
import os
import select
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import yaml

from ..transformer import ViduS3EditingBackboneRequest, ViduS3EditingRefinerRequest, build_vidu_s3_model
from ..video_vae.wvae import WVAEProcessor
from .editing_media import EditingMedia
from .front import _resolve
from .ipc import broadcast_tensors, connect, recv_msg, send_msg
from .worker_lifecycle import wait_for_gpu_load


class ChunkTiming:
    def __init__(self) -> None:
        self.events = []
        if dist.get_rank() == 0:
            self.mark("start")

    def mark(self, stage: str) -> None:
        if stage == "start" or self.events:
            event = torch.cuda.Event(enable_timing=True)
            event.record()
            self.events.append((stage, event))

    def read(self) -> dict[str, float]:
        self.events[-1][1].synchronize()
        return {name: round(previous.elapsed_time(event), 3)
                for (_, previous), (name, event) in zip(self.events, self.events[1:])}


class EditingFront:
    def __init__(self, cfg: dict, device: torch.device, media: EditingMedia | None) -> None:
        video = cfg["video_vae"]
        light = cfg["lightvae"]
        weights = _resolve(video["path"], video.get("filename"))
        self.source_vae = WVAEProcessor(weights, encoder_only=True, dtype=video["dtype"])
        self.output_vae = WVAEProcessor(
            weights, decoder_only=False, use_light_decoder=True,
            studentPath=_resolve(light["path"], light.get("filename"), light.get("subfolder")),
            pruning_rate=light["pruning_rate"], use_ema=light["use_ema"], dtype=light["dtype"],
        )
        self.source_vae.initialize()
        self.output_vae.initialize()
        self.model = build_vidu_s3_model(
            dict(cfg["refiner"], role="refiner", device=device, cp_group=dist.group.WORLD), task="editing",
        )
        self.device = device
        self.media = media
        self.seed = int(cfg.get("seed", 0))
        self.warmup_graph = bool(cfg.get("warmup_graph", False))
        self.reference_latent = None
        self.latent_start = 0

    def reset(self) -> None:
        self.source_vae.model.streaming_encode_finish()
        self.output_vae.streaming_decode_finish()
        self.model.reset()
        self.reference_latent = None
        self.latent_start = 0

    def _pixels(self, rgb: bytes | memoryview, width: int, height: int) -> torch.Tensor:
        frames = np.frombuffer(rgb, dtype=np.uint8).reshape(-1, height, width, 3)
        if not frames.flags.writeable:
            frames = frames.copy()
        return torch.from_numpy(frames).to(self.device).permute(3, 0, 1, 2).unsqueeze(0).float() / 127.5 - 1

    def execute(self, message: dict) -> dict:
        kind = message["kind"]
        if kind == "start":
            self.reset()
            self.width, self.height = message["width"], message["height"]
            self.source_vae.model.streaming_encode_init()
            geometry = (self.height // 8, self.width // 8)
            if self.warmup_graph and message.get("warmup") and (
                geometry != self.model.graph_geometry or len(self.model.forward_graphs) < 2
            ):
                self.warm_refiner()
            return {}
        if kind == "reference":
            pixels = self._pixels(message["pixels"], message["width"], message["height"])
            latent = self.output_vae.encode_single_image(pixels).transpose(1, 2)
            return {"latent": latent.cpu() if dist.get_rank() == 0 else None}
        if kind == "encode":
            timing = ChunkTiming()
            if self.media is not None:
                slot = message["slot"]
                with self.media.view(slot, "source", message["source_size"]) as source:
                    pixels = self._pixels(source, self.width, self.height)
            else:
                pixels = self._pixels(message["pixels"], self.width, self.height)
            timing.mark("source_upload")
            latent = self.source_vae.model.streaming_encode_chunk(pixels).unsqueeze(0)
            timing.mark("source_vae")
            if dist.get_rank() == 0:
                data = self.media.put_tensor(slot, "encoded", latent) if self.media is not None else latent.cpu()
                return {"latent": data, "timing": timing.read()}
            return {}
        if kind == "refine":
            timing = ChunkTiming()
            if self.media is not None:
                slot = message["slot"]
                latent = self.media.to_device(slot, "generated", message["latent"], self.device)
            else:
                latent, = broadcast_tensors(self.device, message.get("latent"))
            timing.mark("refiner_input")
            refined = self.model.infer(
                ViduS3EditingRefinerRequest(latent, self.reference_latent, self.latent_start, self.seed),
            ).video_latent
            timing.mark("refiner")
            frames = self.output_vae.streaming_decode_chunk(refined[0])
            timing.mark("decode_vae")
            if frames.shape[0] != (4 if self.latent_start else 1):
                raise RuntimeError("Editing VAE returned an unexpected number of frames")
            self.reference_latent = self.output_vae.encode_single_image(frames[-1:]).transpose(1, 2)
            timing.mark("feedback_vae")
            self.latent_start += 1
            if dist.get_rank() == 0:
                if self.media is not None:
                    size = frames.numel()
                    with self.media.view(slot, "output", size) as destination:
                        self.output_vae.diff_to_uint8_pixels(frames, out=destination)
                    output = {"output_size": size}
                else:
                    output = {"pixels": self.output_vae.diff_to_uint8_pixels(frames).tobytes()}
                timing.mark("output_copy")
                return {**output, "timing": timing.read()}
            return {}
        raise RuntimeError(f"Unknown Editing front action: {kind}")

    def warm_refiner(self) -> None:
        channels = self.model.patch_embed[0].in_features
        height, width = self.height // 16, self.width // 16
        latent = torch.zeros(1, channels, 1, height, width, device=self.device)
        reference = torch.zeros(1, channels, 1, height * 2, width * 2, device=self.device)
        self.model.infer(ViduS3EditingRefinerRequest(latent, None, 0, self.seed))
        self.model.infer(ViduS3EditingRefinerRequest(latent, reference, 1, self.seed))
        self.model.reset()


class EditingBackbone:
    def __init__(self, cfg: dict, device: torch.device, media: EditingMedia | None) -> None:
        options = dict(cfg["transformer"], role="backbone", device=device)
        options.setdefault("timesteps", cfg.get("timesteps"))
        self.pro = options.get("variant", "pro") == "pro"
        options["tp_group" if self.pro else "cp_group"] = dist.group.WORLD
        self.model = build_vidu_s3_model(options, task="editing")
        self.cache_depth = self.model.cache_frames if self.pro else self.model.sink_chunks + self.model.window_chunks
        self.device = device
        self.media = media
        self.seed = int(cfg.get("seed", 0))
        self.warmup_graph = bool(cfg.get("warmup_graph", False))
        self.condition = None

    def reset(self) -> None:
        self.model.reset()
        self.condition = None

    def execute(self, message: dict) -> dict:
        kind = message["kind"]
        if kind == "start":
            self.reset()
            self.condition = broadcast_tensors(self.device, *message.get("condition", ()))
            if self.warmup_graph and message.get("warmup"):
                self.warm_backbone(message["height"], message["width"])
            return {}
        if kind == "generate":
            timing = ChunkTiming()
            if self.media is not None:
                slot = message["slot"]
                source = self.media.to_device(slot, "encoded", message["latent"], self.device)
            else:
                source, = broadcast_tensors(self.device, message.get("latent"))
            timing.mark("backbone_input")
            if self.condition is None:
                request = ViduS3EditingBackboneRequest(source_latent=source, seed=self.seed, mode="decode")
            else:
                hidden, mask, *refs = self.condition
                # Editing checkpoints require a reference token stream for text-only editing as well.
                request = ViduS3EditingBackboneRequest(
                    source_latent=source, prompt=hidden, prompt_mask=mask,
                    reference_latents=tuple(refs) or (source,), seed=self.seed, mode="prefill",
                )
            history = self.model.history[0] if self.pro else self.model.editing_cache
            graph = request.mode == "decode" and len(history) == self.cache_depth
            output = self.model.infer(request)
            timing.mark("backbone")
            self.condition = None
            if dist.get_rank() == 0:
                latent = output.video_latent
                data = self.media.put_tensor(slot, "generated", latent) if self.media is not None else latent.cpu()
                return {"latent": data, "timing": timing.read(), "graph": graph}
            return {}
        raise RuntimeError(f"Unknown Editing backbone action: {kind}")

    def warm_backbone(self, height: int, width: int) -> None:
        channels = self.model.patch_embed[0].in_features
        source = torch.zeros(1, channels, 1, height // 16, width // 16, device=self.device)
        hidden, mask, *refs = self.condition
        self.model.infer(ViduS3EditingBackboneRequest(
            source_latent=source, prompt=hidden, prompt_mask=mask,
            reference_latents=tuple(refs) or (source,), seed=self.seed, mode="prefill",
        ))
        if self.model.editing_graph is None:
            for _ in range(self.cache_depth):
                self.model.infer(ViduS3EditingBackboneRequest(source_latent=source, seed=self.seed, mode="decode"))
        self.model.reset()

def _run(args, cfg: dict, device: torch.device, media: EditingMedia | None) -> None:
    main_rank = dist.get_rank() == 0
    commands = dist.new_group(backend="gloo")
    worker = (EditingFront if args.role == "front" else EditingBackbone)(cfg, device, media)
    dist.barrier(group=commands)
    channel = connect(args.socket) if main_rank else None
    try:
        if channel is not None:
            send_msg(channel, {"kind": "ready"})
        while True:
            message = None
            dispatch = [None]
            if channel is not None:
                # Periodically release peers from the control collective on idle sessions.
                if select.select([channel], [], [], 5)[0]:
                    message = recv_msg(channel) or {"kind": "shutdown"}
                else:
                    message = {"kind": "idle"}
                kind = message["kind"]
                if args.role == "front" and kind in {"start", "encode", "reference"}:
                    dispatch[0] = message
                elif kind == "backbone.reload":
                    dispatch[0] = message
                elif media is not None and kind in {"generate", "refine"}:
                    dispatch[0] = message
                elif kind == "start":
                    dispatch[0] = {key: value for key, value in message.items() if key != "condition"}
                else:
                    dispatch[0] = {"kind": kind}
            dist.broadcast_object_list(dispatch, src=0, group=commands)
            kind = dispatch[0]["kind"]
            if kind == "shutdown":
                break
            if kind == "idle":
                continue
            if kind == "finish":
                worker.reset()
                response = {}
            elif kind == "backbone.reload" and args.role == "backbone":
                worker.model.release()
                del worker
                torch.cuda.empty_cache()
                cfg = {**cfg, "transformer": dispatch[0]["transformer"]}
                worker = EditingBackbone(cfg, device, media)
                dist.barrier(group=commands)
                response = {"kind": "backbone.ready"}
            else:
                response = worker.execute(message if channel is not None else dispatch[0])
            if media is not None and kind in {"encode", "generate", "refine"}:
                # The reply publishes the result and retires all peer reads.
                dist.barrier(group=commands)
            if channel is not None:
                send_msg(channel, response)
    finally:
        if channel is not None:
            channel.close()


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--role", choices=("front", "backbone"), required=True)
    parser.add_argument("--socket", required=True)
    parser.add_argument("--media-buffer", type=Path)
    args = parser.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    wait_for_gpu_load()
    index = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(index)
    device = torch.device("cuda", index)
    dist.init_process_group("nccl", device_id=device)
    media = None
    try:
        if args.media_buffer is not None:
            media = EditingMedia(args.media_buffer)
        _run(args, cfg, device, media)
    finally:
        if media is not None:
            media.close()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
