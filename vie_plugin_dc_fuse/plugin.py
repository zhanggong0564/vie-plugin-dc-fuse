"""MOM dc-fuse route entry point."""

import os
import re
from typing import Any

import numpy as np

from routers.backflow_service import BackflowService, BackflowTarget
from routers.upstream.mom_base_router import MomBaseRouter
from schemas.data_base import InputParamsBusiness
from schemas.inspection import InspectionVerdict

from . import service as _service  # noqa: F401  触发 @scenario_registry.register("dc_fuse")
from .response_docs import RESPONSE_EXAMPLES, RESPONSE_NOTES
from .schemas import DCFuseRequest


class DCFuseRouter(MomBaseRouter):
    """Route dc-fuse requests while keeping scene rules in the plugin."""

    response_document_verdicts = (InspectionVerdict.PASS, InspectionVerdict.FAIL)
    response_document_notes = RESPONSE_NOTES
    response_document_examples = RESPONSE_EXAMPLES
    request_document_model = DCFuseRequest
    request_document_example = {
        "index": "001",
        "product": "直流熔丝",
        "type": "物料号",
        "modelParams": {"guide_line": [], "example_images": []},
        "AICameraModel": [
            {
                "Id": "registration-id",
                "Version": 1,
                "ModelFile": None,
                "AIParameterName": "产品类型",
                "AIParameterValue": "六路无熔丝盒无磁环",
            }
        ],
    }
    request_document_notes = (
        "产品类型从 AICameraModel 中 AIParameterName=产品类型 的非空 AIParameterValue 获取。"
        "允许不同版本重复同一产品类型；无新参数时使用兼容字段 modelParams.product_model。"
        "新参数只有一个型号时，旧字段若非空必须与其一致；新参数有多个不同型号时，"
        "必须用旧字段指定其中一个型号，否则拒绝请求。新旧参数均缺失时也拒绝请求。"
    )

    def request_schema(self, json_dict: dict[str, Any]) -> DCFuseRequest:
        return DCFuseRequest.model_validate(json_dict)

    @staticmethod
    def _extract_product_type(request_params: DCFuseRequest) -> str:
        return request_params.product_type

    def resolve_backflow_target(
        self,
        original_filename: str,
        fallback_product_type: str | None = None,
    ) -> BackflowTarget:
        """Keep the dc-fuse timestamp naming rule for backflow records."""
        target = super().resolve_backflow_target(
            original_filename,
            fallback_product_type,
        )
        safe_filename = BackflowService.safe_client_filename(original_filename)
        stem = os.path.splitext(safe_filename)[0]
        match = re.search(r"(?:^|-)(\d+)$", stem)
        return BackflowTarget(
            scene_dir=self.detector_type,
            model_dir=target.model_dir,
            save_stem=match.group(1) if match else target.save_stem,
        )

    def get_inputs(
        self,
        request_params: DCFuseRequest,
        image: np.ndarray,
    ) -> InputParamsBusiness:
        context = self.get_request_context(request_params)
        return InputParamsBusiness(
            image=image,
            product_type=request_params.product_type,
            extra={"upstream_context": context},
        )


dc_fuse_router = DCFuseRouter(
    router_name="dc_fuse_router",
    api_path="/dcfuse_detect",
    summary="直流熔丝检测接口",
    description="根据输入的图像和产品型号，返回直流熔丝检测结果",
    detector_type="dc_fuse",
    tag="直流熔丝检测",
)
