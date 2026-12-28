"""Typed dc-fuse runtime configuration for the 2.0 ONNX Runtime plugin."""

from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field
from pydantic_settings import SettingsConfigDict

from services.base import SceneSettings


ConfidenceThreshold = Annotated[float, Field(ge=0, le=1)]


class DcFuseClassThresholds(BaseModel):
    """Per-class confidence thresholds for normal dc-fuse components."""

    model_config = ConfigDict(extra="forbid")

    screw_1: ConfidenceThreshold = 0.75
    brass_plate_6: ConfidenceThreshold = 0.75
    small_screw_8: ConfidenceThreshold = 0.70
    metal_piece_4: ConfidenceThreshold = 0.50
    crossbeam_screw: ConfidenceThreshold = 0.55


class DcFuseConfig(SceneSettings):
    """Runtime settings shared by dc-fuse business rules and detector."""

    model_path: str = Field(
        default="./weights/dc_fuse/best_v3_0_ov400.onnx",
        min_length=1,
    )
    conf_threshold: ConfidenceThreshold = 0.4
    nms_threshold: ConfidenceThreshold = 0.5
    tile_overlap: int = Field(default=400, ge=0)
    class_conf_thresholds: DcFuseClassThresholds = Field(
        default_factory=DcFuseClassThresholds,
    )
    copper_max_aspect_ratio: float = Field(
        default=1.0,
        gt=0,
        allow_inf_nan=False,
    )
    crossbeam_top_exclusion_ratio: float = Field(
        default=0.10,
        ge=0,
        le=1,
        allow_inf_nan=False,
    )

    @property
    def effective_conf_threshold(self) -> float:
        """Lower bound passed to YOLO pre-NMS so lower per-class thresholds survive."""
        return min(
            self.conf_threshold,
            *self.class_conf_thresholds.model_dump().values(),
        )

    def runner_models(self) -> dict[str, str]:
        """Return role-to-ONNX path mapping for ``ScenarioBase.load_runners``."""
        return {"merged_crossbeam": self.model_path}

    # 在方法定义后取实际类型，兼容源码 function 和二进制 wheel 的 cyfunction。
    model_config = SettingsConfigDict(
        env_prefix="DC_FUSE_",
        env_file=".env",
        extra="ignore",
        env_nested_delimiter="__",
        ignored_types=(type(runner_models),),
    )


def get_weight_paths() -> list[str]:
    """Declare ONNX weights consumed by the release packaging tool."""
    return [DcFuseConfig().model_path]
