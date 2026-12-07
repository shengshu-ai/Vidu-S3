from __future__ import annotations

import logging
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download

from .wan2_2 import Wan2_2_VAE as _OfficialWan22VAE

logger = logging.getLogger(__name__)

_DTYPES = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}


class Wan22VideoVAE:
    """Wan2.2 TI2V-5B VAE backed by the official Wan implementation."""

    scale_factor_spatial = 16
    scale_factor_temporal = 4

    def __init__(
        self,
        path: str,
        device: str | int | list[int] = "cuda",
        dtype: str | torch.dtype = "bf16",
        filename: str | None = None,
    ) -> None:
        if isinstance(device, (list, tuple)):
            device = device[0]
        self.device = (
            torch.device("cuda", device) if isinstance(device, int) else torch.device(device)
        )
        self.dtype = _DTYPES[dtype.lower()] if isinstance(dtype, str) else dtype

        checkpoint = _resolve_checkpoint(path, filename)
        self.vae = _OfficialWan22VAE(
            z_dim=48,
            c_dim=160,
            vae_pth=str(checkpoint),
            dim_mult=[1, 2, 4, 4],
            temperal_downsample=[False, True, True],
            dtype=self.dtype,
            device=str(self.device),
        )
        self.vae.model.to(device=self.device, dtype=self.dtype)
        self.vae.model.eval().requires_grad_(False)

    @property
    def latent_channels(self) -> int:
        return 48

    @torch.inference_mode()
    def encode(self, video: torch.Tensor) -> torch.Tensor:
        video = video.to(self.device, self.dtype)
        latents = self.vae.encode([video[i] for i in range(video.shape[0])])
        return torch.stack(latents, dim=0).to(self.device, self.dtype)

    @torch.inference_mode()
    def decode(self, latents: torch.Tensor) -> torch.Tensor:
        latents = latents.to(self.device, self.dtype)
        videos = self.vae.decode([latents[i] for i in range(latents.shape[0])])
        return torch.stack(videos, dim=0)

    def release(self) -> None:
        self.vae = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    @classmethod
    def from_config(cls, config: dict) -> Wan22VideoVAE:
        config = dict(config)
        devices = config.pop("devices", None)
        if devices:
            if len(devices) > 1:
                logger.warning(
                    "Wan22VideoVAE: multi-GPU not implemented; using cuda:%s",
                    devices[0],
                )
            config.setdefault("device", devices[0])
        return cls(config.pop("path"), **config)


def _resolve_checkpoint(path: str, filename: str | None) -> Path:
    candidate = Path(path).expanduser()
    if candidate.is_file():
        return candidate
    if candidate.is_dir():
        for name in (filename, "Wan2.2_VAE.pth", "Wan2.2_VAE.safetensors"):
            if name and (candidate / name).is_file():
                return candidate / name
        raise FileNotFoundError(f"Wan2.2 VAE checkpoint not found under {candidate}")
    return Path(hf_hub_download(repo_id=str(path), filename=filename or "Wan2.2_VAE.pth"))
