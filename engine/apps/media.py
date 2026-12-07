from __future__ import annotations

import math
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps

from ..runtime.contracts import model_resolution
from ..runtime.encoder import watermark_filter

if TYPE_CHECKING:
    from ..audio_vae import DacAudioVAE
    from ..wav2vec import Wav2Vec2Encoder

RESOLUTION_PRESETS = {
    "384": 384,
    "512": 512,
    "768": 768,
    "360p": 480,
    "480p": 640,
    "540p": 720,
    "720p": 960,
    "1080p": 1440,
}


def resolve_resolution(preset: str, image: Any = None) -> tuple[int, int]:
    side = RESOLUTION_PRESETS[preset]
    if image is None:
        return side, side
    if isinstance(image, (str, Path)):
        with Image.open(image) as img:
            width, height = img.size
    else:
        width, height = image.size
    ratio = width / height
    height = math.sqrt(side * side / ratio)
    width = height * ratio
    return max(16, round(height / 16) * 16), max(16, round(width / 16) * 16)


def editing_resolution(preset: str, width: int, height: int) -> tuple[int, int]:
    side = RESOLUTION_PRESETS[preset]
    scale = math.sqrt(side * side / (width * height))
    return max(1, int(height * scale / 16)) * 16, max(1, int(width * scale / 16)) * 16


def frames_for_duration(duration: float, fps: int = 24) -> int:
    frames = round(duration * fps)
    if frames <= 0 or frames % (fps // 2):
        raise ValueError("duration must be a positive multiple of 0.5 s")
    return frames + 1


def load_image(
    image: Any, height: int, width: int, *, resample: Image.Resampling = Image.Resampling.BICUBIC,
) -> torch.Tensor:
    if isinstance(image, (str, Path)):
        image = Image.open(image)
    image = image.convert("RGB").resize((width, height), resample)
    array = np.asarray(image, dtype=np.float32) / 127.5 - 1.0
    tensor = torch.from_numpy(array).permute(2, 0, 1)
    return tensor.unsqueeze(0).unsqueeze(2)


def load_editing_reference(path: Path, preset: str) -> torch.Tensor:
    with Image.open(path) as source:
        image = ImageOps.exif_transpose(source)
        if image.mode == "RGBA":
            background = Image.new("RGB", image.size, "white")
            background.paste(image, mask=image.getchannel("A"))
            image = background
        height, width = editing_resolution(preset, image.width, image.height)
        return load_image(image, height, width, resample=Image.Resampling.BILINEAR)


def load_avatar_reference(path: Path, preset: str) -> torch.Tensor:
    with Image.open(path) as source:
        image = ImageOps.exif_transpose(source)
        side = RESOLUTION_PRESETS[preset]
        height, width = model_resolution(image.width, image.height, side)
        if height * width > 2 * side ** 2:
            raise ValueError(f"Avatar reference image aspect ratio cannot fit the Backbone grid: {path}")
        return load_image(image, height, width, resample=Image.Resampling.BILINEAR)


def frames_from_video(video: torch.Tensor) -> np.ndarray:
    if video.ndim == 5:
        video = video[0]
    video = video.detach().float().cpu().clamp(-1, 1)
    frames = video.permute(1, 2, 3, 0).numpy()
    return ((frames + 1.0) * 127.5).round().astype(np.uint8)


def save_video(frames: np.ndarray, path: str | Path, fps: int = 24) -> Path:
    import imageio.v2 as imageio

    frames = np.asarray(frames)
    width = frames.shape[2]
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimsave(
        path,
        list(frames),
        fps=fps,
        codec="libx264",
        macro_block_size=1,
        ffmpeg_params=["-vf", watermark_filter(width), "-crf", "18"],
    )
    return path


def resample_audio(audio: torch.Tensor, sr: int, target_sr: int) -> torch.Tensor:
    if sr == target_sr:
        return audio
    target_length = int(round(audio.shape[-1] * target_sr / sr))
    return torch.nn.functional.interpolate(
        audio, size=target_length, mode="linear", align_corners=False
    )


def load_audio(path: str | Path, sample_rate: int = 48000) -> torch.Tensor:
    import soundfile as sf

    data, sr = sf.read(str(path), always_2d=True, dtype="float32")
    audio = torch.from_numpy(data).transpose(0, 1).unsqueeze(0)
    if audio.shape[1] == 1:
        audio = audio.repeat(1, 2, 1)
    return resample_audio(audio, sr, sample_rate)


_HEAD_SECONDS = 1 / 6
_AUDIO_SAMPLE_RATE = 48000
_CHUNK_SAMPLES = 24000
_CHUNK_TOKENS = 25


def _fit_audio(audio: torch.Tensor, duration: float) -> torch.Tensor:
    """Trim/pad source audio to whole 0.5 s chunks covering ``duration``."""
    if audio.ndim != 3 or audio.shape[0] != 1:
        raise ValueError(f"audio must be [1, C, T], got {tuple(audio.shape)}")
    if audio.shape[1] == 1:
        audio = audio.repeat(1, 2, 1)
    elif audio.shape[1] > 2:
        audio = audio[:, :2]
    target = max(1, int(duration * _AUDIO_SAMPLE_RATE))
    target = -(-target // _CHUNK_SAMPLES) * _CHUNK_SAMPLES
    audio = audio.clamp(-1, 1)[..., :target]
    return F.pad(audio, (0, max(0, target - audio.shape[-1])))


def _encode_audio_chunks(
    audio_vae: DacAudioVAE,
    waveform: torch.Tensor,
    token_boundaries: Sequence[int],
    *,
    overlap_tokens: int = 0,
) -> torch.Tensor:
    """Encode token intervals independently, cropping any added overlap context."""
    stride = audio_vae.downsampling_ratio
    pieces = []
    for start, stop in zip(token_boundaries, token_boundaries[1:]):
        left = max(0, (start - overlap_tokens) * stride)
        right = min(waveform.shape[-1], (stop + overlap_tokens) * stride)
        latent = audio_vae.encode(waveform[..., left:right])
        drop = start - left // stride
        pieces.append(latent[..., drop : drop + stop - start])
    return torch.cat(pieces, dim=2)


def _build_avatar_audio(
    audio: torch.Tensor,
    duration: float,
    audio_vae: DacAudioVAE,
    wav2vec: Wav2Vec2Encoder,
    device: torch.device,
) -> torch.Tensor:
    """Build ``[1, 832, 8 + 50 * duration]`` avatar audio conditioning (fp32)."""
    if abs(duration * 2 - round(duration * 2)) > 1e-6:
        raise ValueError("avatar audio requires duration in 0.5 s steps")
    if (audio_vae.sample_rate, audio_vae.downsampling_ratio) != (48000, 960):
        raise ValueError("avatar audio requires the 48 kHz / 960 DAC grid")
    body = _fit_audio(audio, duration)
    head = body.new_zeros(1, body.shape[1], round(_AUDIO_SAMPLE_RATE * _HEAD_SECONDS))
    boundaries = range(0, body.shape[-1] // audio_vae.downsampling_ratio + 1, _CHUNK_TOKENS)
    latents = torch.cat(
        [audio_vae.encode(head), _encode_audio_chunks(audio_vae, body, boundaries, overlap_tokens=5)], dim=2
    )
    speech = wav2vec.encode(torch.cat([head, body], dim=-1)).transpose(1, 2)
    if latents.shape[-1] != speech.shape[-1]:
        raise ValueError(
            f"audio condition length mismatch: {latents.shape[-1]} != {speech.shape[-1]}"
        )
    return torch.cat([latents.to(device), speech.to(device)], dim=1)
