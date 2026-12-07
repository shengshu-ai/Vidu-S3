"""Image-edit client interface and OpenAI-compatible ``/v1/images/edits`` multipart HTTP transport for
reference-to-first-frame fusion."""

from __future__ import annotations

import base64
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import requests

DEFAULT_IMAGE_EDIT_TIMEOUT_S = 420.0


class FusionImageEditError(RuntimeError):
    """The image-edit provider could not return an edited image."""


@dataclass(frozen=True)
class ImageEditInput:
    """Single input image for an edit request, where list position defines the provider's 1-based image
    index."""

    image: bytes
    content_type: str = "image/jpeg"
    filename: str = "image.jpg"

    def __post_init__(self) -> None:
        if not self.image:
            raise ValueError("image edit input cannot be empty")
        content_type = str(self.content_type or "").strip().lower()
        if not content_type.startswith("image/"):
            raise ValueError("image edit input content_type must start with image/")
        filename = str(self.filename or "").strip()
        if not filename:
            raise ValueError("image edit input filename cannot be blank")
        object.__setattr__(self, "content_type", content_type)
        object.__setattr__(self, "filename", filename)


class FusionImageClient:
    """Interface for fusion image-edit providers that take an instruction and ordered input images and
    return ``(image_bytes, content_type)``."""

    def edit_image(
        self,
        images: Sequence[ImageEditInput],
        prompt: str,
    ) -> tuple[bytes, str]:
        raise NotImplementedError


class HttpImageEditClient(FusionImageClient):
    """Multipart HTTP client for OpenAI-compatible ``/v1/images/edits`` endpoints that derives output
    size tier from the base image orientation when unpinned."""

    def __init__(
        self,
        *,
        endpoint: str,
        model: str,
        api_key: str | None = None,
        headers: Mapping[str, str] | None = None,
        session: Any = None,
        timeout: float = DEFAULT_IMAGE_EDIT_TIMEOUT_S,
        size: str | None = None,
        response_format: str = "b64_json",
        extra_fields: Mapping[str, Any] | None = None,
    ) -> None:
        if not endpoint:
            raise ValueError("HttpImageEditClient requires endpoint")
        if not model:
            raise ValueError("HttpImageEditClient requires model")
        if timeout <= 0:
            raise ValueError("timeout must be positive")
        self.endpoint = endpoint
        self.model = model
        self.timeout = timeout
        self.size = size
        self.response_format = response_format
        self.session = session or requests.Session()
        request_headers = dict(headers or {})
        if api_key:
            request_headers.setdefault("Authorization", f"Bearer {api_key}")
        self.request_headers = request_headers
        self.extra_fields = dict(extra_fields or {})

    def edit_image(
        self,
        images: Sequence[ImageEditInput],
        prompt: str,
    ) -> tuple[bytes, str]:
        inputs = _require_edit_inputs(images)
        instruction = str(prompt or "").strip()
        if not instruction:
            raise ValueError("image edit prompt cannot be blank")

        fields = dict(self.extra_fields)
        fields.update(
            {
                "model": self.model,
                "prompt": instruction,
                "n": "1",
                "response_format": self.response_format,
                "size": self.size or _default_size(inputs[0]),
            }
        )
        files = [("image[]", (item.filename, item.image, item.content_type)) for item in inputs]

        try:
            response = self.session.post(
                self.endpoint,
                data=fields,
                files=files,
                headers=dict(self.request_headers) or None,
                timeout=self.timeout,
                allow_redirects=False,
            )
        except requests.RequestException as exc:
            raise FusionImageEditError(
                f"image edit request failed: {type(exc).__name__}"
            ) from exc
        if response.status_code != 200:
            raise FusionImageEditError(f"image edit failed: HTTP {response.status_code}")
        return _decode_edit_response(response)


def _require_edit_inputs(images: Sequence[ImageEditInput]) -> list:
    inputs = list(images)
    if not inputs:
        raise ValueError("image edit requires at least one input image")
    if len(inputs) > 4:
        raise ValueError("image edit accepts at most four input images")
    for item in inputs:
        if not isinstance(item, ImageEditInput):
            raise TypeError("images must contain ImageEditInput values")
    return inputs


def _default_size(base: ImageEditInput) -> str:
    """Pick the portrait or landscape tier that matches the base image."""

    from ..reference.fusion_images import image_dimensions

    try:
        width, height = image_dimensions(base.image)
    except Exception:  # noqa: BLE001 - a size guess is not worth failing on
        return "1024x1536"
    return "1024x1536" if height >= width else "1536x1024"


def _decode_edit_response(response: Any) -> tuple[bytes, str]:
    try:
        payload = response.json()
    except (ValueError, json.JSONDecodeError) as exc:
        raise FusionImageEditError("image edit response was not JSON") from exc
    if not isinstance(payload, dict):
        raise FusionImageEditError("image edit response must be a JSON object")
    entries = payload.get("data")
    if not isinstance(entries, list) or not entries:
        raise FusionImageEditError("image edit response carried no data entry")
    entry = entries[0]
    if not isinstance(entry, dict):
        raise FusionImageEditError("image edit response data entry must be an object")

    encoded = entry.get("b64_json")
    if encoded:
        try:
            image = base64.b64decode(encoded)
        except (ValueError, TypeError) as exc:
            raise FusionImageEditError("image edit response carried invalid base64") from exc
        if not image:
            raise FusionImageEditError("image edit response decoded to an empty image")
        return image, _content_type_of(image)

    url = entry.get("url")
    if url:
        try:
            downloaded = requests.get(str(url), timeout=180, allow_redirects=True)
            downloaded.raise_for_status()
        except requests.RequestException as exc:
            raise FusionImageEditError(
                f"image edit download failed: {type(exc).__name__}"
            ) from exc
        image = bytes(downloaded.content)
        if not image:
            raise FusionImageEditError("image edit download was empty")
        return image, _content_type_of(image)

    raise FusionImageEditError("image edit response carried neither b64_json nor url")


def _content_type_of(image: bytes) -> str:
    """Read the format back from the bytes rather than trusting the provider."""

    from ..reference.fusion_images import image_format_content_type

    return image_format_content_type(image)


__all__ = [
    "DEFAULT_IMAGE_EDIT_TIMEOUT_S",
    "FusionImageClient",
    "FusionImageEditError",
    "HttpImageEditClient",
    "ImageEditInput",
]
