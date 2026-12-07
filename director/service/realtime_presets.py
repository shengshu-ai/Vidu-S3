"""Bounded, startup-frozen preset assets; session construction keeps the baseline contract."""

from __future__ import annotations

import base64
import hashlib
import io
import json
import os
import stat
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from PIL import Image
from pydantic import BaseModel, ConfigDict, Field
from director.recap import normalize_baseline_input

MAX_TOTAL_BYTES = 48 * 1024 * 1024
MAX_IMAGE_BYTES = 5 * 1024 * 1024
MAX_DOCUMENT_BYTES = 256 * 1024
INVALID_CONFIGURATION = "Presets are unavailable: invalid configuration."
_IDENTIFIER = r"^[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}$"


class _AssetSpec(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    path: str = Field(min_length=1, max_length=4096)
    sha256: str = Field(pattern=r"^[a-f0-9]{64}$")


class _ReferenceSpec(_AssetSpec):
    id: str = Field(pattern=_IDENTIFIER)
    label: str = Field(min_length=1, max_length=120)
    kind: Literal["auto", "object", "garment", "background"] = "auto"


class _PresetSpec(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    id: str = Field(pattern=_IDENTIFIER)
    label: str = Field(min_length=1, max_length=120)
    first_frame: _AssetSpec
    visual_baseline: _AssetSpec
    references: list[_ReferenceSpec] = Field(default_factory=list, max_length=32)


class _Manifest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    schema_version: Literal["vidu-s3.director.presets/v1"]
    presets: list[_PresetSpec] = Field(max_length=32)


@dataclass(frozen=True)
class PresetImage:
    id: str
    label: str
    data: bytes
    sha256: str
    content_type: str
    kind: Literal["auto", "object", "garment", "background"] = "auto"

    def metadata(self, preset_id: str) -> dict[str, str]:
        return {
            "id": self.id,
            "label": self.label,
            "url": f"/api/v1/realtime-presets/{preset_id}/images/{self.id}?sha256={self.sha256}",
            "sha256": self.sha256,
            "content_type": self.content_type,
            "kind": self.kind,
        }


@dataclass(frozen=True)
class RealtimePreset:
    id: str
    label: str
    first_frame: PresetImage
    baseline_json: bytes
    baseline_sha256: str
    references: tuple[PresetImage, ...]

    def metadata(self) -> dict[str, object]:
        return {
            "id": self.id,
            "label": self.label,
            "first_frame": self.first_frame.metadata(self.id),
            "baseline_sha256": self.baseline_sha256,
            "references": [image.metadata(self.id) for image in self.references],
        }

    def selection(self) -> dict[str, object]:
        return {
            "id": self.id,
            "control": {
                "reference_image": {
                    "content_type": self.first_frame.content_type,
                    "data_base64": base64.b64encode(self.first_frame.data).decode("ascii"),
                },
                "visual_baseline": json.loads(self.baseline_json),
            },
            "first_frame_sha256": self.first_frame.sha256,
            "baseline_sha256": self.baseline_sha256,
        }

    def image(self, image_id: str) -> PresetImage:
        for image in (self.first_frame, *self.references):
            if image.id == image_id:
                return image
        raise KeyError(image_id)


@dataclass(frozen=True)
class RealtimePresets:
    presets: tuple[RealtimePreset, ...] = ()
    error: str = ""

    def get(self, preset_id: str) -> RealtimePreset:
        for preset in self.presets:
            if preset.id == preset_id:
                return preset
        raise KeyError(preset_id)


class _AssetReader:
    def __init__(self) -> None:
        self.total = 0
        self.assets: dict[tuple[str, str], bytes] = {}

    def read(self, path: str, limit: int, sha256: str | None = None) -> bytes:
        if not Path(path).is_absolute():
            raise ValueError("Asset paths must be absolute")
        key = (path, sha256) if sha256 is not None else None
        if key in self.assets:
            data = self.assets[key]
            if len(data) > limit:
                raise ValueError("Asset size is invalid")
            return data
        descriptor = os.open(path, os.O_RDONLY | os.O_NONBLOCK)
        with os.fdopen(descriptor, "rb") as stream:
            info = os.fstat(stream.fileno())
            if not stat.S_ISREG(info.st_mode) or not 0 < info.st_size <= limit:
                raise ValueError("Asset size or type is invalid")
            if self.total + info.st_size > MAX_TOTAL_BYTES:
                raise ValueError("Preset byte budget exceeded")
            data = stream.read(limit + 1)
        self.total += len(data)
        if len(data) > limit or self.total > MAX_TOTAL_BYTES:
            raise ValueError("Preset byte budget exceeded")
        if sha256 is not None and hashlib.sha256(data).hexdigest() != sha256:
            raise ValueError("Asset digest mismatch")
        if key is not None:
            self.assets[key] = data
        return data

    def image(self, spec: _AssetSpec, image_id: str, label: str) -> PresetImage:
        data = self.read(spec.path, MAX_IMAGE_BYTES, spec.sha256)
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(data)) as image:
                content_type = {"JPEG": "image/jpeg", "PNG": "image/png", "WEBP": "image/webp"}.get(
                    image.format
                )
                if content_type is None or image.width * image.height > 16_000_000:
                    raise ValueError("Unsupported image")
                image.verify()
        kind = spec.kind if isinstance(spec, _ReferenceSpec) else "auto"
        return PresetImage(image_id, label, data, spec.sha256, content_type, kind)


def load_realtime_presets(manifest_path: str | None) -> RealtimePresets:
    """Load only configured assets; reject a broken catalog atomically without leaking paths."""
    if not manifest_path:
        return RealtimePresets()
    try:
        reader = _AssetReader()
        manifest = _Manifest.model_validate_json(reader.read(manifest_path, MAX_DOCUMENT_BYTES))
        presets = []
        ids = set()
        for spec in manifest.presets:
            if spec.id in ids:
                raise ValueError("Duplicate preset identifier")
            ids.add(spec.id)
            reference_ids = [reference.id for reference in spec.references]
            if "first-frame" in reference_ids or len(set(reference_ids)) != len(reference_ids):
                raise ValueError("Duplicate or reserved reference identifier")
            baseline = reader.read(
                spec.visual_baseline.path, MAX_DOCUMENT_BYTES, spec.visual_baseline.sha256
            )
            baseline_dict = json.loads(baseline)
            if not isinstance(baseline_dict, dict) or not all(
                isinstance(value, str) for value in baseline_dict.values()
            ):
                raise ValueError("Baseline must contain string fields")
            normalize_baseline_input(visual_baseline=baseline_dict)
            presets.append(
                RealtimePreset(
                    spec.id,
                    spec.label,
                    reader.image(spec.first_frame, "first-frame", spec.label),
                    baseline,
                    spec.visual_baseline.sha256,
                    tuple(reader.image(ref, ref.id, ref.label) for ref in spec.references),
                )
            )
        return RealtimePresets(tuple(presets))
    except (
        OSError,
        ValueError,
        TypeError,
        EOFError,
        SyntaxError,
        RecursionError,
        Image.DecompressionBombError,
        Warning,
    ):
        return RealtimePresets(error=INVALID_CONFIGURATION)
