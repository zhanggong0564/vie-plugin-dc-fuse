"""直流熔丝10类切图模型的型号数量判定和响应组装。"""

from collections import defaultdict

from services.base import BusinessLogicBase
from services.inference import (
    OnnxRuntimeOptions,
    RunnerSpec,
    create_inference_runner,
)
from services.scenario_registry import scenario_registry
from schemas.data_base import MoMResult, DetectionItem, MessageType
from schemas.exceptions import ProductNotRegisteredError, ModelInferenceError
from schemas.inference_context import InferenceContext
from utils import vision_logger
from .dc_fuse_detect import DCFuseDetector


class ResultJudge:
    def __init__(
        self,
        ways=5,
        is_detect_metal_piece=True,
        crossbeam_screw_count=0,
        is_detect_nut=False,
        is_detectscrew=True,
        is_small_screw=False,
        metal_piece_counts=(4,),
    ):
        self.ways = ways
        self.is_detect_metal_piece = is_detect_metal_piece
        self.crossbeam_screw_count = crossbeam_screw_count
        self.is_detect_nut = is_detect_nut
        self.is_detectscrew = is_detectscrew
        self.is_small_screw = is_small_screw
        self.metal_piece_counts = frozenset(metal_piece_counts)

    def __call__(self, det_info):
        results = {}
        if self.is_detectscrew:
            results["screw"] = (
                len(det_info.get("screw_1", [])) == self.ways * 2
                and not det_info.get("no_screw_1")
            )
        if self.is_detect_nut:
            results["nut"] = (
                len(det_info.get("nut_2", [])) == self.ways * 2
                and not det_info.get("no_nut2")
            )
        if self.is_detect_metal_piece:
            results["metal_piece"] = (
                len(det_info.get("metal_piece_4", [])) in self.metal_piece_counts
            )
        results["brass_plate"] = len(det_info.get("brass_plate_6", [])) == self.ways
        if self.is_small_screw:
            results["small_screw"] = (
                len(det_info.get("small_screw_8", [])) == self.ways
                and not det_info.get("no_small_screw_8")
            )
        if self.crossbeam_screw_count:
            results["crossbeam_screw"] = (
                len(det_info.get("crossbeam_screw", [])) == self.crossbeam_screw_count
                and not det_info.get("no_crossbeam_screw")
            )
        return results


@scenario_registry.register("dc_fuse")
class DCFuseDetectorAPI(BusinessLogicBase):
    SUPPORTED_TYPES = {
        "五路有熔丝盒有磁环": ResultJudge(
            ways=5,
            is_detectscrew=True,
            is_small_screw=True,
            is_detect_metal_piece=True,
            crossbeam_screw_count=4,
        ),
        "五路有熔丝盒无磁环": ResultJudge(
            ways=5,
            is_detectscrew=True,
            is_detect_nut=True,
            is_detect_metal_piece=True,
        ),
        "六路无熔丝盒无磁环": ResultJudge(
            ways=6,
            is_detectscrew=False,
            is_detect_metal_piece=True,
            is_detect_nut=True,
        ),
        "六路有熔丝盒无磁环": ResultJudge(
            ways=6,
            is_detectscrew=True,
            is_detect_nut=True,
            is_detect_metal_piece=True,
        ),
        "七路无熔丝盒无磁环": ResultJudge(ways=7, is_detectscrew=False, is_detect_nut=True),
        "七路有熔丝盒无磁环": ResultJudge(
            ways=7,
            is_detect_metal_piece=True,
            is_detectscrew=True,
            is_detect_nut=True,
            metal_piece_counts=(2,),
        ),
        "双层五路有熔丝盒无磁环": ResultJudge(
            ways=5,
            is_detectscrew=True,
            is_detect_metal_piece=True,
            crossbeam_screw_count=2,
            metal_piece_counts=(6,),
        ),
        "双层六路无熔丝盒无磁环": ResultJudge(
            ways=6,
            is_detectscrew=True,
            is_detect_metal_piece=True,
            crossbeam_screw_count=2,
            metal_piece_counts=(6,),
        ),
        "双层六路有熔丝盒无磁环": ResultJudge(
            ways=6,
            is_detectscrew=True,
            is_detect_metal_piece=True,
            crossbeam_screw_count=2,
            metal_piece_counts=(6,),
        ),
        "双层七路无熔丝盒无磁环": ResultJudge(
            ways=7,
            is_detectscrew=True,
            is_detect_metal_piece=True,
            crossbeam_screw_count=2,
            metal_piece_counts=(4, 6),
        ),
        "双层七路有熔丝盒无磁环": ResultJudge(
            ways=7,
            is_detectscrew=True,
            is_detect_metal_piece=True,
            crossbeam_screw_count=2,
            metal_piece_counts=(4, 6),
        ),
    }

    # 判定项 -> 该项对应的检测标签（含 no_ 前缀），用于回填 detailList，无每请求状态故置类属性
    label_mapping = {
        "crossbeam_screw": ["crossbeam_screw", "no_crossbeam_screw"],
        "screw": ["screw_1", "no_screw_1"],
        "nut": ["nut_2", "no_nut2"],
        "small_screw": ["small_screw_8", "no_small_screw_8"],
        "brass_plate": ["brass_plate_6"],
        "metal_piece": ["metal_piece_4"],
    }

    def _initialize_model(self, settings):
        from .config import DcFuseConfig

        cfg = DcFuseConfig()
        runner = None
        try:
            runner = create_inference_runner(
                RunnerSpec(scenario="dc_fuse", onnx_path=cfg.model_path, model_role="merged_crossbeam"),
                OnnxRuntimeOptions.from_settings(settings),
            )
            self.detector = DCFuseDetector(
                runner, cfg.conf_threshold, tile_overlap=cfg.tile_overlap,
                class_conf_thresholds=cfg.class_conf_thresholds.model_dump(),
                copper_max_aspect_ratio=cfg.copper_max_aspect_ratio,
                crossbeam_top_exclusion_ratio=cfg.crossbeam_top_exclusion_ratio,
            )
        except Exception as e:
            if runner is not None:
                try:
                    runner.close()
                except Exception as close_error:
                    vision_logger.warning(
                        f"dc_fuse 初始化回滚清理失败: {close_error}"
                    )
            vision_logger.error(f"initialize model failed, error: {e}")
            raise ModelInferenceError(
                "dc_fuse 模型加载失败",
                scenario="dc_fuse",
                original_error=e,
            ) from e

    def business_post_process(self, ctx: InferenceContext) -> None:
        product_type = ctx.product_type
        if product_type not in self.SUPPORTED_TYPES:
            raise ProductNotRegisteredError(
                f"产品型号 '{product_type}' 未在 dc_fuse SUPPORTED_TYPES 中注册",
                product_type=product_type,
                scenario="dc_fuse",
            )
        result = ctx.raw_result  # DetectResult
        result_judge = self.SUPPORTED_TYPES[product_type]
        det_info = defaultdict(list)
        for bbox, score, name in zip(
            result.boxes,
            result.scores,
            result.class_names,
        ):
            det_info[name].append({"bbox": bbox, "score": score})
        judge_result = result_judge(det_info)
        # 坐标输出像素 xyxy，归一化由基类 normalize_hook 统一处理（NORMALIZE 默认 True）
        mom_result = MoMResult(status=True, message=MessageType.SUCCESS.value)
        for label, is_pass in judge_result.items():
            if not is_pass:
                mom_result.status = False
            for sub_label in self.label_mapping.get(label, []):
                for det in det_info.get(sub_label, []):
                    mom_result.detailList.append(
                        DetectionItem(
                            status=is_pass,
                            scene=sub_label,
                            coordinate=det["bbox"],
                            accuracy=det["score"],
                        )
                    )
        ctx.result = mom_result
