from __future__ import annotations

from ..models.moe_backbone import ViduS3MoEBackbone
from .base import ViduS3BackboneProcessor


class ViduS3AvatarProBackbone(ViduS3BackboneProcessor):
    MODEL_CLS = ViduS3MoEBackbone


class ViduS3EditingProBackbone(ViduS3BackboneProcessor):
    MODEL_CLS = ViduS3MoEBackbone
