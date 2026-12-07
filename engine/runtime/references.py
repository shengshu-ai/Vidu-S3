"""Validate an Avatar reference batch before staging it for inference."""

from __future__ import annotations

import io
from dataclasses import dataclass

from PIL import Image, ImageOps

from .contracts import model_resolution


MAX_REFERENCES = 3
IMAGE_FORMATS = {"image/jpeg": "JPEG", "image/png": "PNG", "image/webp": "WEBP"}


@dataclass(frozen=True)
class ReferenceBatch:
    revision: int
    queue_revision: int
    active_ids: tuple[str, ...]
    removed_ids: tuple[str, ...]
    images: dict[str, tuple[str, bytes]]
    prompt: str | dict


def plan_reference_batch(
    header: dict,
    payload: bytes,
    active_ids: tuple[str, ...],
    queue_revision: int,
) -> ReferenceBatch:
    revision = header.get("revision")
    if type(revision) is not int or revision <= 0:
        raise ValueError("reference revision must be a positive integer")
    base = header.get("base_queue_revision", queue_revision)
    target = header.get("expected_queue_revision", queue_revision + 1)
    if type(base) is not int or type(target) is not int or base != queue_revision or target != base + 1:
        raise ValueError(f"reference batch must advance queue revision {queue_revision} by one")
    if header.get("main_cache_policy", "preserve_main") != "preserve_main":
        raise ValueError("reference batch requires preserve_main")
    prompt = header.get("prompt")
    if not isinstance(prompt, (dict, str)) or not prompt:
        raise ValueError("reference batch requires its caption")
    mutations = header.get("mutations")
    if not isinstance(mutations, list) or not mutations:
        raise ValueError("reference batch requires at least one mutation")

    proposed = dict.fromkeys(active_ids)
    removed = set()
    offset = 0
    for mutation in mutations:
        if not isinstance(mutation, dict):
            raise ValueError("reference mutation must be an object")
        kind = mutation.get("type")
        if kind == "reference.pop":
            ref_id = mutation.get("reference_id")
            if not isinstance(ref_id, str) or ref_id not in proposed:
                raise ValueError("reference.pop requires an active reference ID")
            del proposed[ref_id]
            removed.add(ref_id)
        elif kind == "reference.append":
            reference = mutation.get("reference")
            if not isinstance(reference, dict):
                raise ValueError("reference.append requires a reference object")
            ref_id = reference.get("id")
            if not isinstance(ref_id, str) or not ref_id.strip() or ref_id in proposed:
                raise ValueError("reference.append requires a new nonempty reference ID")
            image = reference.get("image")
            if not isinstance(image, dict):
                raise ValueError("reference.append requires an image")
            content_type = image.get("content_type")
            start, length = image.get("byte_offset"), image.get("byte_length")
            if (
                not isinstance(content_type, str) or content_type not in IMAGE_FORMATS
                or type(start) is not int or type(length) is not int
                or start != offset or length <= 0 or offset + length > len(payload)
            ):
                raise ValueError("reference image type or binary range is invalid")
            if len(proposed) == MAX_REFERENCES:
                oldest = next(iter(proposed))
                del proposed[oldest]
                removed.add(oldest)
            proposed[ref_id] = (content_type, payload[offset:offset + length])
            offset += length
        else:
            raise ValueError("reference batch supports reference.append and reference.pop")
    if offset != len(payload):
        raise ValueError("reference batch payload does not match its image ranges")
    return ReferenceBatch(
        revision, target, tuple(proposed),
        tuple(ref_id for ref_id in active_ids if ref_id in removed),
        {ref_id: image for ref_id, image in proposed.items() if image is not None},
        prompt,
    )


def reference_pixels(content_type: str, payload: bytes, preset: int) -> tuple[int, int, bytes]:
    """Fit the image to the Backbone's area while keeping its own aspect ratio."""
    try:
        with Image.open(io.BytesIO(payload)) as source:
            if source.format != IMAGE_FORMATS[content_type]:
                raise ValueError("reference image format does not match content_type")
            image = ImageOps.exif_transpose(source)
            height, width = model_resolution(image.width, image.height, preset)
            if height * width > 2 * preset ** 2:
                raise ValueError("reference image aspect ratio cannot fit the Backbone grid")
            fitted = image.convert("RGB").resize((width, height), Image.Resampling.BILINEAR)
            return width, height, fitted.tobytes()
    except (OSError, Image.DecompressionBombError) as exc:
        raise ValueError("reference image could not be decoded") from exc
