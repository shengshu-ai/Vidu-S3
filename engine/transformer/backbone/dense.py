from __future__ import annotations

from ..models.dense_backbone import ViduS3DenseBackbone
from .base import ViduS3BackboneProcessor


class ViduS3AvatarMiniBackbone(ViduS3BackboneProcessor):
    MODEL_CLS = ViduS3DenseBackbone


class ViduS3EditingMiniBackbone(ViduS3BackboneProcessor):
    MODEL_CLS = ViduS3DenseBackbone
