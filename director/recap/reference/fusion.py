"""Fuse reference images into the base frame locally via a caller-supplied `FusionImageClient` so the
result serves as both the I2V first frame and R2V reference. Supports `object` (requires product
phrase, grip prior, and wrist inventory), `garment` (requires garment phrase, wearing prior, and
outfit inventory), and `background` (requires environment phrase)."""

from __future__ import annotations

import base64
import binascii
import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from ..clients.image_edit import FusionImageClient, ImageEditInput
from .fusion_images import (
    DEFAULT_MAX_EDGE,
    image_aspect,
    normalize_for_edit,
    restore_aspect,
)
import re
from ..prompts.library import _collapse_prompt_paragraphs, _load_prompt_resource


FUSION_KINDS = ("object", "garment", "background")

FUSION_EDIT_ASSETS = {
    "object": "fusion_object_edit.md",
    "garment": "fusion_garment_edit.md",
    "background": "fusion_background_edit.md",
}

FUSION_INSTRUCTION_REWRITER_ASSET = "fusion_instruction_rewriter.md"

EDIT_REQUEST_FIELD_RE = r"\{\{([a-z_]+)\}\}"


def load_fusion_edit_asset(kind: str) -> str:
    """Load the raw edit-request template for one fusion kind."""

    name = _asset_name(kind)
    return _load_prompt_resource(name)


def load_fusion_edit_template(kind: str) -> str:
    """Load one edit request with paragraphs unwrapped to single lines."""

    return _collapse_prompt_paragraphs(load_fusion_edit_asset(kind))


def load_fusion_instruction_rewriter_prompt(edit_request: str = "") -> str:
    """Load the optional image-edit instruction-rewriter system prompt, optionally appending a
    rendered edit request."""

    template = _collapse_prompt_paragraphs(_load_prompt_resource(FUSION_INSTRUCTION_REWRITER_ASSET))
    if edit_request:
        return template.replace("{{edit_request}}", edit_request.strip())
    return template


def _template_fields(template: str) -> tuple:
    """Placeholder names in one already-loaded template, in first-appearance order."""

    return tuple(dict.fromkeys(re.findall(EDIT_REQUEST_FIELD_RE, template)))


def render_fusion_edit_request(kind: str, fields: Mapping[str, str]) -> str:
    """Render a fusion edit request template for the given reference kind, raising an error if any
    required field for that kind is missing."""

    template = load_fusion_edit_template(kind)
    names = _template_fields(template)
    expected = set(names)
    provided = {str(key).strip() for key in fields}
    unknown = provided - expected
    if unknown:
        raise ValueError(
            f"unsupported fusion field(s) for {kind!r}: {sorted(unknown)}; "
            f"expected {sorted(expected)}"
        )
    missing = expected - provided
    if missing:
        raise ValueError(f"missing fusion field(s) for {kind!r}: {sorted(missing)}")
    rendered = template
    for name in names:
        value = str(fields[name]).strip()
        if not value:
            raise ValueError(f"fusion field {name!r} cannot be blank")
        rendered = rendered.replace("{{" + name + "}}", value)
    return rendered


def edit_request_fields(kind: str) -> tuple:
    """Return the placeholder names one kind's edit request requires."""

    return _template_fields(load_fusion_edit_template(kind))


def _asset_name(kind: str) -> str:
    normalized = str(kind or "").strip().lower()
    if normalized not in FUSION_EDIT_ASSETS:
        raise ValueError(f"unsupported fusion kind: {kind!r}")
    return FUSION_EDIT_ASSETS[normalized]


FUSION_STATE_VERSION = 1

_BASE_FILENAME_STEM = "base-image-1"
_REFERENCE_FILENAME_STEM = "reference-image-2"
_CONTENT_TYPE_EXTENSIONS = {
    "image/png": "png",
    "image/jpeg": "jpg",
    "image/webp": "webp",
}


def _edit_filename(stem: str, content_type: str) -> str:
    extension = _CONTENT_TYPE_EXTENSIONS.get(
        str(content_type or "").strip().lower(),
        "img",
    )
    return f"{stem}.{extension}"


_OBJECT_REQUIRED_EVIDENCE = (
    "hold_clause",
    "object_phrase",
    "grip_hint",
    "wrist_clause",
)
_GARMENT_REQUIRED_EVIDENCE = (
    "garment_phrase",
    "wear_clause",
    "base_outfit_clause",
)
_BACKGROUND_REQUIRED_EVIDENCE = ("environment_clause",)

REQUIRED_EVIDENCE = {
    "object": _OBJECT_REQUIRED_EVIDENCE,
    "garment": _GARMENT_REQUIRED_EVIDENCE,
    "background": _BACKGROUND_REQUIRED_EVIDENCE,
}


class FusionError(RuntimeError):
    """Base class for reference-to-first-frame fusion failures."""


class FusionEvidenceError(FusionError):
    """One or more required pieces of edit evidence were missing or blank."""


@dataclass(frozen=True)
class FusionRequest:
    """Validated string parameters for a single fusion edit, requiring all keys defined in
    :data:`REQUIRED_EVIDENCE` for the selected ``kind``."""

    kind: str
    base_image: bytes
    evidence: Mapping[str, str] = field(default_factory=dict)
    base_content_type: str = "image/png"
    reference_image: bytes | None = None
    reference_id: str | None = None
    target_aspect: float | None = None
    max_edge: int = DEFAULT_MAX_EDGE

    def __post_init__(self) -> None:
        kind = str(self.kind or "").strip().lower()
        if kind not in FUSION_KINDS:
            raise ValueError(f"unsupported fusion kind: {self.kind!r}")
        if not self.base_image:
            raise ValueError("fusion base image cannot be empty")
        if self.reference_image is not None and not self.reference_image:
            raise ValueError("fusion reference image cannot be empty")
        if self.reference_id is not None:
            reference_id = str(self.reference_id).strip()
            if not reference_id:
                raise ValueError("fusion reference_id cannot be blank; omit it instead")
            if len(reference_id) > 128:
                raise ValueError("fusion reference_id cannot exceed 128 characters")
            object.__setattr__(self, "reference_id", reference_id)
        if self.target_aspect is not None and (
            isinstance(self.target_aspect, bool)
            or not isinstance(self.target_aspect, (int, float))
            or self.target_aspect <= 0
        ):
            raise ValueError("target_aspect must be a positive number or None")
        object.__setattr__(self, "kind", kind)
        object.__setattr__(self, "base_image", bytes(self.base_image))
        if self.reference_image is not None:
            object.__setattr__(self, "reference_image", bytes(self.reference_image))
        object.__setattr__(
            self,
            "evidence",
            {str(key).strip(): str(value) for key, value in dict(self.evidence).items()},
        )

    def resolved_target_aspect(self) -> float:
        """Return the framing the fused frame must keep."""

        if self.target_aspect is not None:
            return float(self.target_aspect)
        return image_aspect(self.base_image)


@dataclass(frozen=True)
class FusionResult:
    """One fused first frame plus everything needed to audit it."""

    kind: str
    image: bytes
    content_type: str
    prompt: str
    base_sha256: str
    reference_sha256: str | None
    reference_id: str | None
    target_aspect: float

    def __post_init__(self) -> None:
        if not self.image:
            raise ValueError("fused image cannot be empty")
        if not str(self.content_type or "").startswith("image/"):
            raise ValueError("fused content_type must start with image/")

    def as_dict(self) -> dict:
        """Return the JSON-safe summary of this result (image bytes excluded)."""

        return {
            "kind": self.kind,
            "content_type": self.content_type,
            "base_sha256": self.base_sha256,
            "reference_sha256": self.reference_sha256,
            "reference_id": self.reference_id,
            "target_aspect": self.target_aspect,
            "prompt": self.prompt,
        }

    def dump(self) -> str:
        """Serialize this result, image bytes included, for a caller-held cache."""

        return json.dumps(
            {
                "version": FUSION_STATE_VERSION,
                **self.as_dict(),
                "image_base64": _encode_image(self.image),
            },
            ensure_ascii=False,
            sort_keys=True,
        )

    @classmethod
    def restore(cls, payload: str) -> FusionResult:
        """Rebuild a result written by :meth:`dump`."""

        try:
            data = json.loads(payload)
        except (TypeError, json.JSONDecodeError) as exc:
            raise ValueError("fusion state is not valid JSON") from exc
        if not isinstance(data, dict):
            raise ValueError("fusion state must be a JSON object")
        if data.get("version") != FUSION_STATE_VERSION:
            raise ValueError(f"unsupported fusion state version: {data.get('version')!r}")
        image = _decode_image(data.get("image_base64"))
        return cls(
            kind=data.get("kind", ""),
            image=image,
            content_type=data.get("content_type", ""),
            prompt=data.get("prompt", ""),
            base_sha256=data.get("base_sha256", ""),
            reference_sha256=data.get("reference_sha256"),
            reference_id=data.get("reference_id"),
            target_aspect=data.get("target_aspect", 1.0),
        )


def fuse_first_frame(
    request: FusionRequest,
    client: FusionImageClient,
) -> FusionResult:
    """Fuse a reference image into the center-cropped base frame and crop the result back to the
    display aspect ratio. Background references are cropped to match the base aspect, while object
    and garment donors are passed uncropped."""

    if not isinstance(request, FusionRequest):
        raise TypeError("request must be a FusionRequest")
    if client is None or not hasattr(client, "edit_image"):
        raise TypeError("client must implement edit_image(images, prompt)")

    required = REQUIRED_EVIDENCE[request.kind]
    missing = [name for name in required if not _evidence(request, name)]
    if missing:
        raise FusionEvidenceError(
            f"fusion kind {request.kind!r} requires non-blank evidence: {sorted(missing)}"
        )
    if request.kind in {"object", "garment"} and not request.reference_image:
        raise FusionEvidenceError(f"fusion kind {request.kind!r} requires the reference image")

    prompt = render_fusion_edit_request(
        request.kind,
        {name: _evidence(request, name) for name in required},
    )
    target_aspect = request.resolved_target_aspect()

    prepared_base, base_content_type = normalize_for_edit(
        request.base_image,
        target_aspect=target_aspect,
        max_edge=request.max_edge,
        content_type=request.base_content_type,
    )
    images = [
        ImageEditInput(
            image=prepared_base,
            content_type=base_content_type,
            filename=_edit_filename(_BASE_FILENAME_STEM, base_content_type),
        )
    ]
    if request.reference_image:
        prepared_reference, reference_content_type = _prepare_reference(
            request,
            target_aspect,
        )
        images.append(
            ImageEditInput(
                image=prepared_reference,
                content_type=reference_content_type,
                filename=_edit_filename(
                    _REFERENCE_FILENAME_STEM,
                    reference_content_type,
                ),
            )
        )

    edited, _reported_content_type = client.edit_image(images, prompt)
    fused, content_type = restore_aspect(edited, target_aspect)

    return FusionResult(
        kind=request.kind,
        image=fused,
        content_type=content_type,
        prompt=prompt,
        base_sha256=_sha256(request.base_image),
        reference_sha256=(_sha256(request.reference_image) if request.reference_image else None),
        reference_id=request.reference_id,
        target_aspect=target_aspect,
    )


def _prepare_reference(
    request: FusionRequest,
    target_aspect: float,
) -> tuple[bytes, str]:
    """Prepare a donor image for fusion by center-cropping background donors to the base frame's aspect
    ratio and leaving object and garment donors uncropped."""

    assert request.reference_image is not None
    reference = request.reference_image
    if request.kind != "background":
        return normalize_for_edit(
            reference,
            max_edge=request.max_edge,
        )
    return normalize_for_edit(
        reference,
        target_aspect=target_aspect,
        max_edge=request.max_edge,
    )


def _evidence(request: FusionRequest, name: str) -> str:
    return str(request.evidence.get(name, "")).strip()


def _sha256(payload: bytes | None) -> str:
    return hashlib.sha256(bytes(payload or b"")).hexdigest()


def _encode_image(image: bytes) -> str:
    return base64.b64encode(image).decode("ascii")


def _decode_image(encoded: Any) -> bytes:
    if not isinstance(encoded, str) or not encoded:
        raise ValueError("fusion state is missing its image")
    try:
        return base64.b64decode(encoded, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ValueError("fusion state image is not valid base64") from exc


def object_fusion_evidence(
    *,
    object_phrase: str,
    grip_hint: str,
    wrist_clause: str,
    hold_clause: str = "the host",
) -> dict:
    """Build the evidence mapping for an object fusion using ``hold_clause`` as the subject noun
    phrase."""

    return {
        "hold_clause": hold_clause,
        "object_phrase": object_phrase,
        "grip_hint": grip_hint,
        "wrist_clause": wrist_clause,
    }


def garment_fusion_evidence(
    *,
    garment_phrase: str,
    wear_clause: str,
    base_outfit_clause: str,
) -> dict:
    """Build the evidence mapping for a garment fusion."""

    return {
        "garment_phrase": garment_phrase,
        "wear_clause": wear_clause,
        "base_outfit_clause": base_outfit_clause,
    }


def background_fusion_evidence(*, environment_clause: str) -> dict:
    """Build the evidence mapping for a background fusion."""

    return {"environment_clause": environment_clause}


_SLOT_GRIP_HINTS = {
    "left-hand": "held in the left hand at chest height",
    "right-hand": "held in the right hand at chest height",
    "hands": "held in both hands at chest centre",
    "both-hands": "held in both hands at chest centre",
    "left-hand-overhead": "held in the raised left hand above the head",
    "right-hand-overhead": "held in the raised right hand above the head",
    "head-top": "resting level on the crown of the head, not touched by either hand",
}
_SLOT_WEAR_CLAUSES = {
    "apron": "worn over the existing clothing with the straps over the shoulders",
    "outerwear": "worn as an open outer layer over the existing clothing",
    "upper-body-garment": "worn on the upper body in place of the existing top",
    "lower-body-garment": "worn on the lower body in place of the existing bottoms",
    "full-body-garment": "worn as a single full-body garment",
    "footwear": "worn on both feet in place of the existing shoes",
    "headwear": "worn on the head over the existing hair",
}
_FUSIBLE_SLOTS = frozenset(_SLOT_GRIP_HINTS) | frozenset(_SLOT_WEAR_CLAUSES) | {"background"}


def is_fusible_slot(semantic_slot: str) -> bool:
    """Report whether a committed slot has a defined first-frame edit."""

    return semantic_slot in _FUSIBLE_SLOTS


def fusion_request_for_slot(
    *,
    semantic_slot: str,
    description: str,
    base_image: bytes,
    reference_image: bytes,
    reference_id: str,
    base_outfit_clause: str,
    base_content_type: str = "image/png",
) -> FusionRequest:
    """Build a :class:`FusionRequest` from a committed queue layer so the first-frame edit matches the
    prompt's target slot."""

    slot = semantic_slot.strip()
    phrase = " ".join(description.split())
    if not phrase:
        raise FusionEvidenceError("a fusion request needs a described reference")
    if slot == "background":
        evidence = background_fusion_evidence(environment_clause=phrase)
        kind = "background"
    elif slot in _SLOT_GRIP_HINTS:
        evidence = object_fusion_evidence(
            object_phrase=phrase,
            grip_hint=_SLOT_GRIP_HINTS[slot],
            wrist_clause="the wrists and forearms keep whatever image 1 already shows",
        )
        kind = "object"
    elif slot in _SLOT_WEAR_CLAUSES:
        evidence = garment_fusion_evidence(
            garment_phrase=phrase,
            wear_clause=_SLOT_WEAR_CLAUSES[slot],
            base_outfit_clause=base_outfit_clause,
        )
        kind = "garment"
    else:
        raise FusionEvidenceError(f"slot {semantic_slot!r} has no first-frame edit")
    return FusionRequest(
        kind=kind,
        base_image=base_image,
        base_content_type=base_content_type,
        reference_image=reference_image,
        reference_id=reference_id,
        evidence=evidence,
    )


__all__ = [
    "FUSION_STATE_VERSION",
    "FusionError",
    "FusionEvidenceError",
    "FusionRequest",
    "FusionResult",
    "REQUIRED_EVIDENCE",
    "background_fusion_evidence",
    "fuse_first_frame",
    "fusion_request_for_slot",
    "garment_fusion_evidence",
    "is_fusible_slot",
    "object_fusion_evidence",
    "FUSION_INSTRUCTION_REWRITER_ASSET",
    "FUSION_EDIT_ASSETS",
    "FUSION_KINDS",
    "edit_request_fields",
    "load_fusion_instruction_rewriter_prompt",
    "load_fusion_edit_asset",
    "load_fusion_edit_template",
    "render_fusion_edit_request",
]
