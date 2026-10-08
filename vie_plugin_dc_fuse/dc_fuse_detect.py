"""直流熔丝检测器。"""

from collections.abc import Mapping
from math import isfinite

import numpy as np

from schemas.data_base import DetectResult
from schemas.inference_context import PreprocMeta
from services.inference import InferenceRunner
from services.tiled_yolo import TiledPreprocMeta, TiledYoloInfer


class DCFuseDetector(TiledYoloInfer):
    def __init__(
        self,
        runner: InferenceRunner,
        confThreshold=0.5,
        nmsThreshold=0.5,
        task="det",
        *,
        tile_overlap: int = 400,
        class_conf_thresholds: Mapping[str, float] | None = None,
        copper_max_aspect_ratio: float | None = None,
        crossbeam_top_exclusion_ratio: float | None = None,
    ):
        super().__init__(
            nc=10,
            runner=runner,
            confThreshold=confThreshold,
            nmsThreshold=nmsThreshold,
            task=task,
            tiled_inference=True,
            tile_overlap=tile_overlap,
        )
        self.id2name = {
            0: "brass_plate_6", 1: "crossbeam_screw", 2: "metal_piece_4",
            3: "no_crossbeam_screw", 4: "no_nut2", 5: "no_screw_1",
            6: "no_small_screw_8", 7: "nut_2", 8: "screw_1", 9: "small_screw_8",
        }

        self.class_conf_thresholds = dict(class_conf_thresholds or {})
        unknown = self.class_conf_thresholds.keys() - self.id2name.values()
        if unknown:
            raise ValueError(f"unknown dc_fuse classes: {sorted(unknown)}")
        if any(not isfinite(value) or not 0 <= value <= 1
               for value in self.class_conf_thresholds.values()):
            raise ValueError("class confidence thresholds must be finite and within [0, 1]")
        if copper_max_aspect_ratio is not None and (
            not isfinite(copper_max_aspect_ratio) or copper_max_aspect_ratio <= 0
        ):
            raise ValueError("copper maximum aspect ratio must be positive and finite")
        if crossbeam_top_exclusion_ratio is not None and (
            not isfinite(crossbeam_top_exclusion_ratio)
            or not 0 <= crossbeam_top_exclusion_ratio <= 1
        ):
            raise ValueError("crossbeam top exclusion ratio must be finite and within [0, 1]")
        self.copper_max_aspect_ratio = copper_max_aspect_ratio
        self.crossbeam_top_exclusion_ratio = crossbeam_top_exclusion_ratio
        self._class_thresholds = np.asarray([
            self.class_conf_thresholds.get(self.id2name[index], confThreshold)
            for index in range(self.nc)
        ], dtype=np.float32)
        if self.class_conf_thresholds:
            # NMS 的统一预筛阈值不得提前删掉阈值较低的类别。
            self.confThreshold = min(confThreshold, *self.class_conf_thresholds.values())

    def _filter_class_confidence(self, prediction: np.ndarray) -> np.ndarray:
        """按原始最高分类筛选；不将被拒绝的框降级为第二类别。"""
        if prediction.ndim != 3 or prediction.shape[1] != 4 + self.nc:
            raise ValueError(f"dc_fuse requires YOLO box outputs with {self.nc} classes")
        filtered = prediction.copy()
        scores = filtered[:, 4:, :]
        best_class = scores.argmax(axis=1)
        rejected = scores.max(axis=1) <= self._class_thresholds[best_class]
        scores *= (~rejected)[:, None, :]
        return filtered

    def post_process(
        self,
        outputs: list[np.ndarray] | list[list[np.ndarray]],
        meta: PreprocMeta | TiledPreprocMeta,
    ) -> DetectResult:
        if self.class_conf_thresholds:
            outputs = [
                [self._filter_class_confidence(tile[0]), *tile[1:]]
                for tile in outputs
            ]
        result = super().post_process(outputs, meta)
        if self.copper_max_aspect_ratio is None and self.crossbeam_top_exclusion_ratio is None:
            return result
        keep = []
        for index, (box, name) in enumerate(zip(result.boxes, result.class_names)):
            if (name == "crossbeam_screw" and self.crossbeam_top_exclusion_ratio is not None
                    and box[3] <= meta.src_shape[0] * self.crossbeam_top_exclusion_ratio):
                continue
            if name == "brass_plate_6" and self.copper_max_aspect_ratio is not None:
                x1, y1, x2, y2 = box
                if (x2 - x1) / (y2 - y1) > self.copper_max_aspect_ratio:
                    continue
            keep.append(index)
        return DetectResult(
            boxes=[result.boxes[index] for index in keep],
            scores=[result.scores[index] for index in keep],
            class_ids=[result.class_ids[index] for index in keep],
            class_names=[result.class_names[index] for index in keep],
            ori_img=result.ori_img,
        )
