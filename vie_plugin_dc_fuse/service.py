"""dc-fuse scenario business orchestration on 2.0 local ONNX Runtime."""

from schemas.data_base import DetectionItem, MoMResult
from schemas.exceptions import ModelInferenceError
from schemas.inference_context import InferenceContext
from services.base import (
    BusinessLogicBase,
    DetectionResult,
    InspectionVerdict,
    region_box,
)
from services.scenario_registry import scenario_registry
from utils import vision_logger

from .config import DcFuseConfig
from .inference import DCFuseDetector
from .rules import LABEL_MAPPING, judge_product


@scenario_registry.register("dc_fuse")
class DCFuseService(BusinessLogicBase):
    """Load the local ONNX runner via ScenarioBase and apply dc-fuse judgement rules."""

    def _initialize_model(self, settings) -> None:
        cfg = DcFuseConfig()
        try:
            runners = self.load_runners("dc_fuse", cfg.runner_models())
            self.detector = DCFuseDetector(runners["merged_crossbeam"], cfg)
        except Exception as exc:
            vision_logger.error("dc_fuse 模型初始化失败: {}", exc)
            raise ModelInferenceError(
                "dc_fuse 模型加载失败",
                scenario="dc_fuse",
                original_error=str(exc),
            ) from exc

    def business_post_process(self, ctx: InferenceContext) -> None:
        raw_result: DetectionResult = ctx.raw_result
        judgement = judge_product(ctx.product_type, raw_result.detections)
        mom_result = MoMResult(
            status=judgement.verdict is InspectionVerdict.PASS,
            message="检测成功",
        )
        for item_key, item_verdict in judgement.item_verdicts.items():
            item_pass = item_verdict is InspectionVerdict.PASS
            for class_name in LABEL_MAPPING.get(item_key, ()):
                for det in judgement.detections_by_class.get(class_name, ()):
                    x1, y1, x2, y2 = region_box(det.region)
                    mom_result.detailList.append(
                        DetectionItem(
                            status=item_pass,
                            scene=class_name,
                            coordinate=[x1, y1, x2, y2],
                            accuracy=det.score,
                        )
                    )
        ctx.result = mom_result
