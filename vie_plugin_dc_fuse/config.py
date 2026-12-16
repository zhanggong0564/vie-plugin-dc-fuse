from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field
from pydantic_settings import SettingsConfigDict

from services.base import SceneSettings


ConfidenceThreshold = Annotated[float, Field(ge=0, le=1)]


class DcFuseClassThresholds(BaseModel):
    """正常件类别阈值；未列出的类别使用基础阈值。"""

    model_config = ConfigDict(extra="forbid")

    screw_1: ConfidenceThreshold = 0.75
    brass_plate_6: ConfidenceThreshold = 0.75
    small_screw_8: ConfidenceThreshold = 0.70
    metal_piece_4: ConfidenceThreshold = 0.50
    crossbeam_screw: ConfidenceThreshold = 0.55


class DcFuseConfig(SceneSettings):
    """直流熔丝10类切图模型配置。"""

    model_config = SettingsConfigDict(
        env_prefix="DC_FUSE_",
        env_file=".env",
        extra="ignore",
        env_nested_delimiter="__",
    )

    model_path: str = Field(default="./weights/dc_fuse/best_v3_0_ov400.onnx", min_length=1)
    conf_threshold: float = Field(default=0.4, ge=0, le=1)
    tile_overlap: int = Field(default=400, ge=0)
    class_conf_thresholds: DcFuseClassThresholds = Field(default_factory=DcFuseClassThresholds)
    copper_max_aspect_ratio: float = Field(default=1.0, gt=0, allow_inf_nan=False)
    crossbeam_top_exclusion_ratio: float = Field(default=0.10, ge=0, le=1, allow_inf_nan=False)


def get_weight_paths() -> list[str]:
    """列出当前场景部署需要的模型及元数据文件。"""
    settings = DcFuseConfig()
    return [
        settings.model_path,
    ]
