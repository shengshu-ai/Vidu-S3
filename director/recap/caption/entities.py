"""Keep per-caption entities separate from input-image and queue-image indices."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..reference.queue import R2VReferenceLayer

_QUEUE_IMAGE = re.compile(r"(?<![\w<])(?:<Image(?P<tag>\d+)>|Image(?P<plain>\d+)\b)")


@dataclass(frozen=True, init=False)
class CaptionEntityMap:
    """Map visible entities, including the avatar, worn or outgoing garments, and reference or
    source-frame items, to canonical queue and input image names."""

    _entities: Mapping[str, str]
    _images: Mapping[str, str]
    _queue_images: Mapping[int, str]

    def __init__(
        self,
        queue_layers: Sequence[R2VReferenceLayer],
        visible_layers: Sequence[R2VReferenceLayer],
        *,
        extra_subject_keys: Sequence[str] = (),
    ) -> None:
        queue = tuple(queue_layers)
        visible = tuple(visible_layers)
        if len({layer.id for layer in queue}) != len(queue):
            raise ValueError("duplicate reference id in caption queue")
        if len({layer.id for layer in visible}) != len(visible):
            raise ValueError("duplicate visible caption reference id")
        entities: dict[str, str] = {}
        images: dict[str, str] = {}
        subject_number = 2
        for image_number, layer in enumerate(visible, 1):
            images[layer.id] = f"<Image{image_number}>"
            if layer.application_kind == "background":
                entities[layer.id] = "<Scene1>"
            else:
                entities[layer.id] = f"<Subject{subject_number}>"
                subject_number += 1
        for key in extra_subject_keys:
            if not isinstance(key, str) or not key:
                raise ValueError("extra caption subject key must be a nonempty string")
            if key in entities:
                raise ValueError(f"duplicate caption entity key: {key!r}")
            entities[key] = f"<Subject{subject_number}>"
            subject_number += 1
        queue_images = {
            index: entities[layer.id]
            for index, layer in enumerate(queue, 2)
            if layer.id in entities
        }
        object.__setattr__(self, "_entities", MappingProxyType(entities))
        object.__setattr__(self, "_images", MappingProxyType(images))
        object.__setattr__(
            self, "_queue_images", MappingProxyType({1: "<Subject1>", **queue_images})
        )

    def entity(self, reference_id: str) -> str:
        try:
            return self._entities[reference_id]
        except KeyError:
            raise ValueError(f"caption entity is undefined: {reference_id!r}") from None

    def image(self, reference_id: str) -> str:
        try:
            return self._images[reference_id]
        except KeyError:
            raise ValueError(f"caption entity has no input image: {reference_id!r}") from None

    def rewrite_queue_images(self, text: str) -> str:
        """Resolve internal labels once, without recycling a compact input index."""

        def replacement(match: re.Match[str]) -> str:
            number = int(match["tag"] or match["plain"])
            try:
                return self._queue_images[number]
            except KeyError:
                raise ValueError(
                    f"caption references unavailable queue image Image{number}"
                ) from None

        return _QUEUE_IMAGE.sub(replacement, text)
