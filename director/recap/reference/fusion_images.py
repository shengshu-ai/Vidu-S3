"""Image cropping, scaling, grid alignment, and encoding utilities for preparing fusion edit inputs and
restoring output aspect ratios."""

from __future__ import annotations

import base64
import math
from io import BytesIO
from math import gcd

from PIL import Image, ImageOps

DEFAULT_MAX_EDGE = 1024
DEFAULT_JPEG_QUALITY = 92
DEFAULT_SIZE_ALIGNMENT = 32

_LOSSLESS_FORMATS = {"image/png": "PNG", "image/webp": "WEBP"}
_FORMAT_CONTENT_TYPES = {
    "JPEG": "image/jpeg",
    "PNG": "image/png",
    "WEBP": "image/webp",
}


def image_dimensions(image: bytes) -> tuple[int, int]:
    """Return an image's display size after EXIF orientation."""

    if not image:
        raise ValueError("image cannot be empty")
    with Image.open(BytesIO(image)) as source:
        return ImageOps.exif_transpose(source).size


def image_aspect(image: bytes) -> float:
    """Return an image's display aspect ratio after EXIF orientation."""

    width, height = image_dimensions(image)
    return width / height


def image_format_content_type(image: bytes) -> str:
    """Detect the image format from raw bytes and return its MIME content type."""

    if not image:
        raise ValueError("image cannot be empty")
    return _format_content_type_of_bytes(image)


def fit_image_to_aspect(
    image: bytes,
    target_aspect: float,
    *,
    content_type: str | None = None,
) -> tuple[bytes, str]:
    """Centre-crop an image to ``target_aspect`` and re-encode it as lossless PNG/WebP or JPEG,
    returning ``(bytes, content_type)``."""

    _require_positive_aspect(target_aspect)
    if not image:
        raise ValueError("image cannot be empty")

    with Image.open(BytesIO(image)) as source:
        prepared = _centre_crop(ImageOps.exif_transpose(source), target_aspect)
        return _encode(prepared, content_type)


def normalize_for_edit(
    image: bytes,
    *,
    target_aspect: float | None = None,
    max_edge: int = DEFAULT_MAX_EDGE,
    size_alignment: int = DEFAULT_SIZE_ALIGNMENT,
    content_type: str | None = None,
) -> tuple[bytes, str]:
    """Prepare an image for an edit request by optionally centre-cropping to ``target_aspect``, scaling
    to ``max_edge``, aligning to ``size_alignment``, and re-encoding."""

    if not image:
        raise ValueError("image cannot be empty")
    if max_edge < 64:
        raise ValueError("max_edge must be at least 64")
    if size_alignment < 1:
        raise ValueError("size_alignment must be at least 1")
    if target_aspect is not None:
        _require_positive_aspect(target_aspect)

    with Image.open(BytesIO(image)) as source:
        resolved_content_type = content_type or _format_content_type(source)
        working = ImageOps.exif_transpose(source)
        if target_aspect is not None:
            working = _centre_crop(working, target_aspect)
        working = _rescale(working, max_edge, size_alignment, target_aspect)
        return _encode(working, resolved_content_type)


def restore_aspect(
    image: bytes,
    target_aspect: float,
    *,
    content_type: str | None = None,
) -> tuple[bytes, str]:
    """Centre-crop an edited image back to the base frame's aspect ratio."""

    return fit_image_to_aspect(image, target_aspect, content_type=content_type)


def encode_data_url(image: bytes, content_type: str) -> str:
    """Encode one image as a data URL for a JSON image-edit request."""

    if not image:
        raise ValueError("image cannot be empty")
    _require_image_content_type(content_type)
    encoded = base64.b64encode(image).decode("ascii")
    return f"data:{content_type};base64,{encoded}"


def _centre_crop(image: Image.Image, target_aspect: float) -> Image.Image:
    """Crop centrally to ``target_aspect``, leaving an already-matching image alone."""

    width, height = image.size
    source_aspect = width / height
    if math.isclose(source_aspect, float(target_aspect), rel_tol=1e-4):
        return image
    if source_aspect > target_aspect:
        crop_width = max(1, min(width, round(height * target_aspect)))
        left = (width - crop_width) // 2
        box = (left, 0, left + crop_width, height)
    else:
        crop_height = max(1, min(height, round(width / target_aspect)))
        top = (height - crop_height) // 2
        box = (0, top, width, top + crop_height)
    return image.crop(box)


def _rescale(
    image: Image.Image,
    max_edge: int,
    size_alignment: int,
    target_aspect: float | None = None,
) -> Image.Image:
    """Scale an image down to ``max_edge`` and round its short edge to ``size_alignment`` while
    deriving the long edge to preserve aspect ratio."""

    width, height = image.size
    longest = max(width, height)
    if longest > max_edge:
        ratio = max_edge / longest
        width = max(1, int(width * ratio))
        height = max(1, int(height * ratio))
    if target_aspect is not None:
        anchor_alignment = _anchor_alignment(size_alignment)
        if width >= height:
            height = _align(height, anchor_alignment)
            width = max(anchor_alignment, int(round(height * target_aspect)))
        else:
            width = _align(width, anchor_alignment)
            height = max(anchor_alignment, int(round(width / target_aspect)))
    else:
        width = _align(width, size_alignment)
        height = _align(height, size_alignment)
    if (width, height) == image.size:
        return image
    return image.resize((width, height), Image.Resampling.LANCZOS)


def _align(value: int, alignment: int) -> int:
    aligned = max(alignment, int(round(value / alignment)) * alignment)
    return aligned


_EDIT_PATCH = 16
_SEQUENCE_PARALLEL_WIDTH = 4


def _anchor_alignment(size_alignment: int) -> int:
    """Compute the short-edge alignment multiple needed for patch divisibility without rounding the
    aspect-derived edge, leaving alignments below one patch unchanged."""

    if size_alignment < _EDIT_PATCH:
        return size_alignment
    group = _EDIT_PATCH * _SEQUENCE_PARALLEL_WIDTH
    return size_alignment * (group // gcd(size_alignment, group))


def _encode(image: Image.Image, content_type: str | None):
    """Encode an image using the caller's declared lossless content type or the detected input format."""

    normalized = str(content_type or "").strip().lower()
    if not normalized:
        normalized = _format_content_type(image)
    if normalized in _LOSSLESS_FORMATS:
        output_format = _LOSSLESS_FORMATS[normalized]
        prepared = image
        if normalized == "image/png" and prepared.mode == "P":
            prepared = prepared.convert("RGBA")
        save_kwargs = {"optimize": True}
    else:
        output_format = "JPEG"
        prepared = _flatten(image)
        normalized = "image/jpeg"
        save_kwargs = {
            "quality": DEFAULT_JPEG_QUALITY,
            "subsampling": 0,
            "optimize": True,
        }
    output = BytesIO()
    prepared.save(output, format=output_format, **save_kwargs)
    return output.getvalue(), normalized


def _format_content_type(image: Image.Image) -> str:
    """Return the content type of a format name, or JPEG for anything unlisted."""

    image_format = str(getattr(image, "format", "") or "").strip().upper()
    return _FORMAT_CONTENT_TYPES.get(image_format, "image/jpeg")


def _format_content_type_of_bytes(image: bytes) -> str:
    """Return the content type of encoded bytes, rejecting an unknown format."""

    with Image.open(BytesIO(image)) as source:
        image_format = str(source.format or "").strip().upper()
    if image_format not in _FORMAT_CONTENT_TYPES:
        raise ValueError(f"unsupported edited image format: {image_format or 'unknown'}")
    return _FORMAT_CONTENT_TYPES[image_format]


def _flatten(image: Image.Image) -> Image.Image:
    """Convert any mode to RGB on a white ground, safely for alpha modes."""

    if image.mode in {"RGBA", "LA"} or (image.mode == "P" and "transparency" in image.info):
        rgba = image.convert("RGBA")
        background = Image.new("RGB", rgba.size, "white")
        background.paste(rgba, mask=rgba.getchannel("A"))
        return background
    return image.convert("RGB")


def _require_positive_aspect(value: float) -> None:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value <= 0
    ):
        raise ValueError("target_aspect must be a positive finite number")


def _require_image_content_type(content_type: str) -> None:
    if not str(content_type or "").startswith("image/"):
        raise ValueError("content_type must start with image/")


__all__ = [
    "DEFAULT_JPEG_QUALITY",
    "DEFAULT_MAX_EDGE",
    "DEFAULT_SIZE_ALIGNMENT",
    "encode_data_url",
    "fit_image_to_aspect",
    "image_aspect",
    "image_dimensions",
    "image_format_content_type",
    "normalize_for_edit",
    "restore_aspect",
]
