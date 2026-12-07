from __future__ import annotations

from ..models.dense_refiner import ViduS3DenseRefiner
from .base import ViduS3RefinerProcessor


class ViduS3AvatarRefiner(ViduS3RefinerProcessor):
    MODEL_CLS = ViduS3DenseRefiner


class ViduS3EditingRefiner(ViduS3RefinerProcessor):
    MODEL_CLS = ViduS3DenseRefiner
