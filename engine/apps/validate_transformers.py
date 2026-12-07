"""Real offline Avatar/Editing validation, launched with torchrun on four GPUs."""

from __future__ import annotations

import argparse
from collections import Counter
from contextlib import contextmanager
from dataclasses import replace
import gc
import hashlib
import importlib.metadata
from io import BytesIO
import json
import math
import os
from pathlib import Path
import subprocess
import tempfile
import time

import av
from imageio_ffmpeg import get_ffmpeg_exe
from PIL import Image
import soundfile as sf
import torch
import torch.distributed as dist

from .checkpoint_manifest import read_export_manifest
from .media import (
    _build_avatar_audio, editing_resolution, frames_for_duration, frames_from_video, load_audio, load_avatar_reference,
    load_editing_reference, load_image, resolve_resolution, save_video,
)
from ..audio_vae import DacAudioVAE
from ..text_encoder import T5GemmaTextEncoder
from ..timeline import AvatarReferenceChange, load_avatar_reference_timeline, parse_prompt_timeline
from ..transformer import (
    ViduS3AvatarBackboneRequest, ViduS3AvatarRefinerRequest,
    ViduS3EditingBackboneRequest, ViduS3EditingRefinerRequest, build_vidu_s3_model,
)
from ..video_vae.wvae.wvae_processor import WVAEProcessor
from ..wav2vec import Wav2Vec2Encoder


@contextmanager
def stage(report: dict, name: str):
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    print(json.dumps({"rank": dist.get_rank(), "stage_start": name}), flush=True)
    yield
    torch.cuda.synchronize()
    result = {"name": name, "seconds": time.perf_counter() - start,
              "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
              "peak_reserved_bytes": torch.cuda.max_memory_reserved()}
    report["stages"].append(result)
    print(json.dumps({"rank": dist.get_rank(), "stage_complete": result}), flush=True)


def inspect_tensor(report: dict, name: str, value: torch.Tensor) -> None:
    if not torch.isfinite(value).all().item():
        raise ValueError(f"{name} contains non-finite values")
    data = value.float()
    record = {"name": name, "shape": list(value.shape), "dtype": str(value.dtype),
              "min": data.min().item(), "max": data.max().item(),
              "mean": data.mean().item(), "std": data.std().item()}
    report["tensors"].append(record)
    print(json.dumps({"rank": dist.get_rank(), "tensor": record}), flush=True)


def load_editing_video(video: Path, resolution: str, frame_limit: int | None) -> torch.Tensor:
    ffmpeg = get_ffmpeg_exe()
    first_png = subprocess.check_output([
        ffmpeg, "-v", "error", "-i", str(video), "-an", "-frames:v", "1",
        "-f", "image2pipe", "-c:v", "png", "pipe:1",
    ])
    with Image.open(BytesIO(first_png)) as image:
        source_width, source_height = image.size
    height, width = editing_resolution(resolution, source_width, source_height)
    # Pick the source frame at or before each output timestamp.
    command = [ffmpeg, "-v", "error", "-xerror", "-i", str(video), "-an", "-vf", "fps=24:round=up"]
    if frame_limit is not None:
        command.extend(["-frames:v", str(frame_limit)])
    command.extend(["-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"])
    frame_bytes = source_height * source_width * 3
    batches = []
    with subprocess.Popen(command, stdout=subprocess.PIPE) as decoder:
        while data := decoder.stdout.read(8 * frame_bytes):
            if len(data) % frame_bytes:
                raise ValueError("Editing source did not produce complete frames at 24 fps")
            frames = torch.frombuffer(bytearray(data), dtype=torch.uint8).reshape(-1, source_height, source_width, 3)
            frames = frames.permute(0, 3, 1, 2).float()
            frames = torch.nn.functional.interpolate(
                frames, size=(height, width), mode="bilinear", align_corners=False, antialias=True,
            )
            batches.append(frames.div_(127.5).sub_(1))
        if returncode := decoder.wait():
            raise subprocess.CalledProcessError(returncode, command)
    if not batches:
        raise ValueError("Editing source did not produce complete frames at 24 fps")
    return torch.cat(batches).permute(1, 0, 2, 3).unsqueeze(0)


def prepare_inputs(args, avatar_reference_timeline: tuple[AvatarReferenceChange, ...] = ()) -> dict:
    root = args.model_root
    if args.task == "avatar":
        duration = args.duration
    else:
        frame_limit = args.frames
        if args.duration is not None:
            frame_limit = max(1, round(args.duration * 24))
        pixels = load_editing_video(args.video, args.resolution, frame_limit)
        frame_count, height, width = pixels.shape[-3:]
        if args.frames is not None and frame_count != args.frames:
            raise ValueError(f"Editing source has {frame_count} frames at 24 fps, expected {args.frames}")
        duration = frame_count / 24
    if args.prompt_file is None:
        timeline = parse_prompt_timeline([{"start": 0, "end": duration, "prompt": args.prompt}], duration)
    else:
        prompt = args.prompt_file.read_text(encoding="utf-8")
        if args.task == "editing" and len(parse_prompt_timeline(prompt)) != 1:
            raise ValueError("Editing uses one static prompt; multi-segment timelines are supported for Avatar")
        timeline = parse_prompt_timeline(prompt, duration=duration)
    text = T5GemmaTextEncoder(str(args.text_encoder), device="cuda", dtype="bf16", pipeline_parallel=True)
    prompts = [segment.prompt for segment in timeline]
    hidden, mask = text.encode(prompts[0] if len(prompts) == 1 else prompts, return_attention_mask=True)
    hidden, mask = hidden.cpu(), mask.cpu()
    captions = []
    for index, segment in enumerate(timeline):
        tokens = int(mask[index].sum().item())
        captions.append({"start": segment.start, "end": segment.end,
                         "hidden": hidden[index:index + 1, :tokens].clone(),
                         "mask": mask[index:index + 1, :tokens].clone(),
                         "sha256": hashlib.sha256(segment.prompt.encode("utf-8")).hexdigest()})
    del hidden, mask
    text.release()
    audio_inputs = {}
    if args.task == "avatar":
        height, width = resolve_resolution(args.resolution, args.image)
        pixels = load_image(args.image, height, width)
        hr_image = load_image(args.image, 2 * height, 2 * width)
        reference_paths = dict.fromkeys(path for change in avatar_reference_timeline for path in change.images)
        reference_pixels = {path: load_avatar_reference(path, args.resolution) for path in reference_paths}
        audio = load_audio(args.audio)
        samples = round(48000 * args.duration)
        if audio.shape[-1] < samples:
            raise ValueError("Avatar fixture must cover the requested duration without padding")
        audio = audio[..., :samples]
        dac = DacAudioVAE.from_config({"path": str(root / "audio_vae"), "device": "cpu", "dtype": "fp32"})
        speech = Wav2Vec2Encoder(str(args.wav2vec), device="cpu", dtype="bf16")
        features = _build_avatar_audio(audio, args.duration, dac, speech, torch.device("cpu"))
        dac.release()
        speech.release()
        audio_ref, speech_cond = features[:, :64], features[:, 64:]
        audio_inputs = {"audio": audio, "audio_ref": audio_ref, "speech_cond": speech_cond}
        expected_frames = frames_for_duration(args.duration)
        inference_frames = expected_frames
    else:
        expected_frames = pixels.shape[2]
        # The causal VAE needs a head frame followed by groups of four frames.
        inference_frames = max(9, expected_frames)
        inference_frames += (1 - inference_frames) % 4
        if padding := inference_frames - expected_frames:
            last_frame = pixels[:, :, -1:].expand(-1, -1, padding, -1, -1)
            pixels = torch.cat((pixels, last_frame), dim=2)
        reference_pixels = tuple(load_editing_reference(path, args.resolution) for path in args.reference_images or ())
        hr_image = None
    return {"captions": captions, "pixels": pixels, "hr_image": hr_image, "reference_pixels": reference_pixels,
            "height": height, "width": width, "expected_frames": expected_frames,
            "inference_frames": inference_frames, "avatar_reference_timeline": avatar_reference_timeline, **audio_inputs}


def encode_pixels(args, data: dict, device: torch.device, report: dict) -> None:
    vae = WVAEProcessor(str(args.video_vae),
                        encoder_only=True, parallel=True, dtype="bf16")
    vae.initialize()
    if args.task == "avatar":
        data["source_latent"] = vae.encode_single_image(data["pixels"].to(device)).transpose(1, 2).cpu()
        data["hr_reference"] = vae.encode_single_image(data["hr_image"].to(device)).transpose(1, 2).cpu()
        inspect_tensor(report, "initial_hr_reference", data["hr_reference"])
        references = {}
        for index, (path, pixels) in enumerate(data["reference_pixels"].items()):
            latent = vae.encode_single_image(pixels.to(device)).transpose(1, 2)
            inspect_tensor(report, f"avatar_reference_latent_{index}", latent)
            references[path] = latent
        data["reference_latents"] = references
    else:
        data["source_latent"] = vae.encode_only(data["pixels"]).transpose(1, 2).cpu()
        references = []
        for index, pixels in enumerate(data["reference_pixels"]):
            reference = vae.encode_single_image(pixels.to(device)).transpose(1, 2).cpu()
            name = "editing_reference_latent"
            if len(data["reference_pixels"]) > 1:
                name = f"{name}_{index}"
            inspect_tensor(report, name, reference)
            references.append(reference)
        data["reference_latents"] = tuple(references)
    inspect_tensor(report, "source_latent", data["source_latent"])
    vae.release()
    del data["pixels"], data["hr_image"], data["reference_pixels"]


def generate_low_res(args, data: dict, device: torch.device, report: dict) -> list[torch.Tensor]:
    options = {"role": "backbone", "variant": args.variant, "path": str(args.backbone),
               "device": device, "dtype": "bf16", "gemm_backend": args.backbone_gemm_backend}
    options["tp_group" if args.variant == "pro" else "cp_group"] = dist.group.WORLD
    model = build_vidu_s3_model(options, task=args.task)
    caption = data["captions"][0]
    if args.task == "avatar":
        request = ViduS3AvatarBackboneRequest(
            prompt=caption["hidden"], prompt_mask=caption["mask"], audio_ref=data["audio_ref"], speech_cond=data["speech_cond"],
            resolution=(data["height"], data["width"]), duration=args.duration, seed=args.seed,
            cond_video_latent=data["source_latent"], mode="prefill", cache_references=True,
        )
        chunks = 1 + round(args.duration * 2)
    else:
        source = data["source_latent"]
        request = ViduS3EditingBackboneRequest(
            source_latent=source, prompt=caption["hidden"], prompt_mask=caption["mask"],
            reference_latents=data["reference_latents"] or (source[:, :, :1],), seed=args.seed,
            video_latent_size=(data["height"] // 16, data["width"] // 16),
            mode="prefill",
        )
        chunks = source.shape[2]
    results = []
    caption_index = 0
    previous_caption = None
    reference_changes = iter(data["avatar_reference_timeline"])
    next_reference = next(reference_changes, None)
    for index in range(chunks):
        prompt_time = max(0, index - 1) * 0.5 if args.task == "avatar" else 0.0
        while caption_index + 1 < len(data["captions"]) and data["captions"][caption_index + 1]["start"] <= prompt_time:
            caption_index += 1
        caption = data["captions"][caption_index]
        if not caption["start"] <= prompt_time < caption["end"]:
            raise ValueError(f"Prompt timeline does not cover body time {prompt_time}")
        if args.task == "avatar" and caption_index == previous_caption:
            request = replace(request, prompt=None, prompt_mask=None)
        else:
            request = replace(request, prompt=caption["hidden"], prompt_mask=caption["mask"])
        reference_change = None
        while next_reference is not None and next_reference.start <= prompt_time:
            reference_change = next_reference
            next_reference = next(reference_changes, None)
        if reference_change is not None:
            references = tuple(data["reference_latents"][path] for path in reference_change.images)
            request = replace(request, references=references)
            change = {"chunk": index, "body_seconds": prompt_time, "start": reference_change.start,
                      "images": [str(path) for path in reference_change.images]}
            report.setdefault("reference_changes", []).append(change)
            print(json.dumps({"rank": dist.get_rank(), "reference_change": change}), flush=True)
        if caption_index != previous_caption:
            change = {"chunk": index, "body_seconds": prompt_time, "segment": caption_index,
                      "start": caption["start"], "end": caption["end"], "sha256": caption["sha256"]}
            report["prompt_changes"].append(change)
            print(json.dumps({"rank": dist.get_rank(), "prompt_change": change}), flush=True)
            previous_caption = caption_index
        output = model.infer(request)
        inspect_tensor(report, f"backbone_{index}", output.video_latent)
        results.append(output.video_latent.cpu())
        request = replace(request, mode="decode")
    model.release()
    del model, output
    gc.collect()
    torch.cuda.empty_cache()
    return results


def refine_decode(args, data: dict, low_res: list[torch.Tensor], device: torch.device, report: dict):
    vae = WVAEProcessor(str(args.video_vae), parallel=True,
                        use_light_decoder=True, studentPath=str(args.model_root / "lightvae/decoder.safetensors"),
                        pruning_rate=0.75, use_ema=True, decoder_only=False, dtype="bf16")
    vae.initialize()
    model = build_vidu_s3_model({
        "role": "refiner", "path": str(args.refiner), "gemm_backend": args.refiner_gemm_backend,
        "device": device, "dtype": "bf16", "cp_group": dist.group.WORLD,
    }, task=args.task)
    avatar = args.task == "avatar"
    windows = [torch.cat(low_res[:2], dim=2), *low_res[2:]] if avatar else low_res
    reference = data["hr_reference"] if avatar else None
    start = 0
    decoded = []
    for index, window in enumerate(windows):
        if avatar:
            audio_start = 8 + index * 25
            request = ViduS3AvatarRefinerRequest(
                video_latent=window, audio_ref=data["audio_ref"][..., audio_start:audio_start + 25],
                reference_latent=reference, latent_start=start, seed=args.seed,
            )
        else:
            request = ViduS3EditingRefinerRequest(window, reference, start, args.seed)
        refined = model.infer(request).video_latent
        inspect_tensor(report, f"refiner_{index}_start_{start}", refined)
        frames = vae.streaming_decode_chunk(refined[0])
        inspect_tensor(report, f"decoded_{index}", frames)
        expected = 1 + 4 * (refined.shape[2] - 1) if index == 0 else 4 * refined.shape[2]
        if frames.shape[0] != expected:
            raise ValueError(f"VAE chunk {index}: got {frames.shape[0]} frames, expected {expected}")
        if index + 1 < len(windows):
            reference = vae.encode_single_image(frames[-1:]).transpose(1, 2)
            inspect_tensor(report, f"feedback_{index}", reference)
        if dist.get_rank() == 0:
            decoded.append(frames.cpu())
        start += window.shape[2]
    vae.streaming_decode_finish()
    vae.release()
    model.release()
    del model, refined, frames, reference
    gc.collect()
    torch.cuda.empty_cache()
    return torch.cat(decoded) if decoded else None


def probe_output(path: Path) -> dict:
    with av.open(str(path)) as container:
        frame_counts = Counter()
        for packet in container.demux():
            frame_counts[packet.stream.index] += len(packet.decode())

        streams = []
        for stream in container.streams:
            info = {"codec_name": stream.codec_context.name, "codec_type": stream.type,
                    "avg_frame_rate": "0/0"}
            if stream.type == "video":
                info.update(width=stream.width, height=stream.height)
                if (rate := stream.average_rate) is not None:
                    info["avg_frame_rate"] = f"{rate.numerator}/{rate.denominator}"
            elif stream.type == "audio":
                info["sample_rate"] = str(stream.codec_context.sample_rate)
            if stream.time_base is not None:
                for field in ("start_time", "duration"):
                    if (timestamp := getattr(stream, field)) is not None:
                        info[field] = f"{float(timestamp * stream.time_base):.6f}"
            if (count := frame_counts[stream.index]):
                info["nb_read_frames"] = str(count)
            streams.append(info)

        format_info = {"size": str(container.size)}
        if container.duration is not None:
            format_info["duration"] = f"{container.duration / av.time_base:.6f}"
        return {"programs": [], "streams": streams, "format": format_info}


def save_result(args, data: dict, frames: torch.Tensor) -> dict:
    expected_shape = (data["inference_frames"], 3, data["height"] * 2, data["width"] * 2)
    if tuple(frames.shape) != expected_shape:
        raise ValueError(f"Decoded shape {tuple(frames.shape)} != expected {expected_shape}")
    frames = frames[:data["expected_frames"]]
    generated = frames[1:] if args.task == "avatar" else frames
    if generated.std().item() == 0:
        raise ValueError("Generated frames are constant")
    delta = (generated[1:] - generated[:-1]).abs().mean().item() if len(generated) > 1 else None
    if delta == 0:
        raise ValueError("Generated frames have no temporal variation")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    video_frames = frames_from_video(frames.permute(1, 0, 2, 3).unsqueeze(0))
    audio_report = {}
    if args.task == "avatar":
        audio = data["audio"]
        audio = torch.cat((audio.new_zeros(1, 2, 2000), audio), dim=-1)
        audio = audio[..., :data["expected_frames"] * 2000]
        if audio.shape[-1] != data["expected_frames"] * 2000:
            raise ValueError("Mux audio does not cover the output timeline")
        with tempfile.TemporaryDirectory(prefix="mux-", dir=args.output.parent) as temporary:
            temporary = Path(temporary)
            save_video(video_frames, temporary / "video.mp4")
            sf.write(temporary / "audio.wav", audio[0].T.numpy(), 48000, subtype="PCM_16")
            subprocess.run([
                get_ffmpeg_exe(), "-v", "error", "-n", "-i", str(temporary / "video.mp4"), "-i", str(temporary / "audio.wav"),
                "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy", "-c:a", "aac",
                "-t", str(data["expected_frames"] / 24), "-movflags", "+faststart", str(args.output),
            ], check=True)
        audio_report = {"mux_audio_samples": audio.shape[-1], "mux_audio_lead_frames": 1}
    else:
        save_video(video_frames, args.output)
    probe = probe_output(args.output)
    video = next(stream for stream in probe["streams"] if stream["codec_type"] == "video")
    if (int(video.get("nb_read_frames", 0)) != data["expected_frames"] or video["avg_frame_rate"] != "24/1"
            or video["height"] != expected_shape[2] or video["width"] != expected_shape[3]):
        raise ValueError(f"Encoded video does not match decoded output: {video}")
    if args.task == "avatar" and not any(stream["codec_type"] == "audio" for stream in probe["streams"]):
        raise ValueError("Output is missing its audio stream")
    return {"probe": probe, "generated_frame_mean_abs_delta": delta, **audio_report,
            "file_sha256": hashlib.sha256(args.output.read_bytes()).hexdigest()}


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=("avatar", "editing"), required=True)
    parser.add_argument("--variant", choices=("pro", "mini"), required=True)
    parser.add_argument("--backbone", type=Path, required=True)
    parser.add_argument("--refiner", type=Path, required=True)
    parser.add_argument("--model-root", type=Path, required=True)
    parser.add_argument("--text-encoder", type=Path)
    parser.add_argument("--video-vae", type=Path)
    parser.add_argument("--wav2vec", type=Path)
    parser.add_argument("--image", type=Path)
    parser.add_argument("--audio", type=Path, help="Avatar input audio")
    parser.add_argument("--video", type=Path)
    parser.add_argument("--reference-image", dest="reference_images", type=Path, action="append",
                        help="Optional Editing reference image (repeat for a second, in order)")
    parser.add_argument("--reference-timeline", type=Path, help="Avatar reference image changes as a JSON file")
    prompts = parser.add_mutually_exclusive_group(required=True)
    prompts.add_argument("--prompt", help="Literal single prompt")
    prompts.add_argument("--prompt-file", type=Path, help="Prompt timeline JSON; multiple segments require Avatar")
    parser.add_argument("--output", type=Path, required=True)
    length = parser.add_mutually_exclusive_group()
    length.add_argument("--duration", type=float, help="Seconds to generate (default: 1 for Avatar, full video for Editing)")
    length.add_argument("--frames", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--resolution", default="512", help="Backbone area preset (default: 512)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cpu-threads", type=int, default=16)
    parser.add_argument("--backbone-gemm-backend", choices=("w4a8", "int8", "bf16"))
    parser.add_argument("--refiner-gemm-backend", choices=("int8", "bf16"), default="int8")
    args = parser.parse_args()
    args.text_encoder = args.text_encoder or args.model_root / "local/text_encoder"
    args.video_vae = args.video_vae or args.model_root / "local/video_vae/Wan2.2_VAE.pth"
    args.wav2vec = args.wav2vec or args.model_root / "local/wav2vec"
    if args.output.exists() or args.output.with_suffix(".json").exists():
        raise FileExistsError(args.output)
    if args.duration is not None and (not math.isfinite(args.duration) or args.duration <= 0):
        parser.error("--duration must be a finite, positive number of seconds")
    avatar_reference_timeline = ()
    if args.task == "avatar":
        if args.duration is None:
            args.duration = 1.0
        if args.reference_images is not None:
            parser.error("--reference-image is an Editing input")
        if args.image is None or args.audio is None or args.duration < 1:
            parser.error("Avatar validation needs --image, --audio, and at least 1 second for two refiner windows")
        frames_for_duration(args.duration)
        if args.reference_timeline is not None:
            try:
                avatar_reference_timeline = load_avatar_reference_timeline(args.reference_timeline, args.duration)
            except (OSError, ValueError) as err:
                parser.error(f"--reference-timeline: {err}")
    elif args.reference_timeline is not None:
        parser.error("--reference-timeline is an Avatar input")
    elif args.video is None:
        parser.error("Editing validation needs --video")
    elif args.frames is not None and (args.frames < 9 or (args.frames - 1) % 4):
        parser.error("--frames must be at least 9 and on a 1+4N grid")
    elif len(args.reference_images or ()) > 2:
        parser.error("Editing accepts at most two --reference-image options")
    args.backbone_gemm_backend = args.backbone_gemm_backend or ("w4a8" if args.variant == "pro" else "int8")
    checkpoints = {}
    for name, path, kind in (("backbone", args.backbone, args.variant), ("refiner", args.refiner, "refiner")):
        try:
            checkpoints[name] = read_export_manifest(path, args.task, kind)
        except (OSError, ValueError) as err:
            parser.error(f"--{name}: {err}")
    torch.set_num_threads(args.cpu_threads)
    local_rank = int(os.environ["LOCAL_RANK"])
    device = torch.device("cuda", local_rank)
    torch.cuda.set_device(device)
    dist.init_process_group("nccl", device_id=device)
    if dist.get_world_size() != 4:
        raise ValueError("Validation requires exactly four torchrun ranks")
    started = time.perf_counter()
    report = {"rank": dist.get_rank(), "stages": [], "tensors": [], "prompt_changes": [], "torch": torch.__version__,
              "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(device),
              "libraries": {name: importlib.metadata.version(name)
                            for name in ("triton", "sageattention", "flash-attn", "transformers", "safetensors")}}
    preprocess_group = dist.new_group(backend="gloo")
    with stage(report, "prepare_inputs"):
        payload = [prepare_inputs(args, avatar_reference_timeline) if dist.get_rank() == 0 else None]
        # Leave all four GPUs available to rank zero while T5Gemma runs.
        dist.barrier(group=preprocess_group)
        dist.broadcast_object_list(payload, src=0, device=device)
        data = payload[0]
    dist.destroy_process_group(preprocess_group)
    with stage(report, "encode_pixels"):
        encode_pixels(args, data, device, report)
    with stage(report, "backbone"):
        low_res = generate_low_res(args, data, device, report)
    with stage(report, "refiner_decode_feedback"):
        frames = refine_decode(args, data, low_res, device, report)
    reports = [None] * dist.get_world_size()
    dist.all_gather_object(reports, report)
    if dist.get_rank() == 0:
        media = save_result(args, data, frames)
        source_root = Path(__file__).resolve().parents[1]
        source_hashes = {str(path.relative_to(source_root)): hashlib.sha256(path.read_bytes()).hexdigest()
                         for path in sorted(source_root.rglob("*.py"))}
        arguments = {name: str(value) if isinstance(value, Path) else value for name, value in vars(args).items()
                     if args.task == "avatar" or name != "audio"}
        inputs_sha256 = {name: hashlib.sha256(path.read_bytes()).hexdigest()
                         for name, path in (("image", args.image),
                                            ("audio", args.audio if args.task == "avatar" else None),
                                            ("video", args.video), ("prompt_file", args.prompt_file),
                                            ("reference_timeline", args.reference_timeline))
                         if path is not None}
        if args.reference_timeline is not None:
            inputs_sha256["avatar_reference_images"] = {
                str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in data["reference_latents"]
            }
        if args.reference_images:
            arguments["reference_images"] = [str(path) for path in args.reference_images]
            reference_hashes = [hashlib.sha256(path.read_bytes()).hexdigest() for path in args.reference_images]
            if len(reference_hashes) == 1:
                inputs_sha256["reference_image"] = reference_hashes[0]
            else:
                inputs_sha256["reference_images"] = reference_hashes
        result = {"status": "passed", "arguments": arguments,
                  "seconds_after_process_group_init": time.perf_counter() - started,
                  "ranks": reports, "media": media, "source_sha256": source_hashes,
                  "checkpoints": checkpoints,
                  "prompt_timeline": [{"start": caption["start"], "end": caption["end"],
                                       "tokens": caption["mask"].shape[-1], "sha256": caption["sha256"]}
                                      for caption in data["captions"]],
                   "inputs_sha256": inputs_sha256}
        args.output.with_suffix(".json").write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps({"status": "passed", "output": str(args.output), "report": str(args.output.with_suffix('.json'))}), flush=True)
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
