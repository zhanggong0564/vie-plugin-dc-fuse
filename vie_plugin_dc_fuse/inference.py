"""dc-fuse tiled detector built on framework TiledDetector and YoloDetector."""

from collections.abc import Sequence

import numpy as np

from services.base import DetectionResult, Region, TiledDetector
from services.inference import InferenceRunner, YoloDetector, YoloOutputSpec

from .config import DcFuseConfig
from .rules import DC_FUSE_CLASS_NAMES, filter_class_confidence, filter_detections


class DCFuseDetector(TiledDetector):
    """Ten-class tiled detector applying dc-fuse confidence and geometric filters."""

    def __init__(
        self,
        runner: InferenceRunner,
        config: DcFuseConfig | None = None,
    ) -> None:
        self.config = config or DcFuseConfig()
        base = YoloDetector(
            runner=runner,
            class_names=DC_FUSE_CLASS_NAMES,
            output_spec=YoloOutputSpec(class_count=len(DC_FUSE_CLASS_NAMES)),
            confidence_threshold=self.config.effective_conf_threshold,
            iou_threshold=self.config.nms_threshold,
            output_layout="BCN",
        )
        super().__init__(base, tile_overlap=self.config.tile_overlap)

    def merge_results(
        self,
        tiles: Sequence[tuple[Region, DetectionResult]],
        source_image: np.ndarray,
    ) -> DetectionResult:
        """Drop sub-threshold per-class boxes before cross-tile deduplication."""
        filtered_tiles = [
            (region, filter_class_confidence(result, self.config))
            for region, result in tiles
        ]
        return super().merge_results(filtered_tiles, source_image)

    def infer(self, image: np.ndarray) -> DetectionResult:
        raw = super().infer(image)
        return filter_detections(raw, self.config, image_height=int(image.shape[0]))
