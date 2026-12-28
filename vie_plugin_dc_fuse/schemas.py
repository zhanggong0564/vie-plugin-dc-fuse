"""DC fuse request contract layered on top of the MOM wire contract."""

import builtins

from pydantic import ConfigDict, Field, field_validator, model_validator

from schemas.upstream.mom import MomCameraModelRecord, MomModelParams, MomRequest


PRODUCT_TYPE_PARAMETER = "产品类型"


class DCFuseModelParams(MomModelParams):
    """DC fuse extensions to the shared MOM model parameters."""

    product_model: str | None = Field(
        default=None,
        description="兼容旧版产品型号",
    )


class DCFuseRequest(MomRequest):
    """MOM request with dc-fuse product-type compatibility rules."""

    product: str = Field(..., description="产品名称")
    type: str = Field(..., description="物料号或型号")
    modelParams: DCFuseModelParams = Field(
        default_factory=DCFuseModelParams,
        description="MOM 模型参数和 dc-fuse 兼容字段",
    )
    AICameraModel: list[MomCameraModelRecord] = Field(
        default_factory=list,
        description="MOM AI 相机模型参数列表",
    )

    @field_validator("product", "type")
    @classmethod
    def _require_non_empty_text(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("product 和 type 不能为空")
        return value

    @model_validator(mode="after")
    def validate_product_type_parameter(self) -> "DCFuseRequest":
        new_values = self._product_type_values()
        old_value = (
            self.modelParams.product_model.strip()
            if self.modelParams.product_model
            else None
        )

        if not new_values and not old_value:
            raise ValueError("缺少产品类型参数")
        if len(set(new_values)) > 1:
            if old_value is None or old_value not in new_values:
                raise ValueError("AICameraModel 包含多个不同的产品类型")
        elif old_value is not None and new_values and old_value != new_values[0]:
            raise ValueError("新旧产品类型参数不一致")
        return self

    @property
    def product_type(self) -> str:
        """Return the validated product type used by dc-fuse business rules."""
        new_values = self._product_type_values()
        old_value = (
            self.modelParams.product_model.strip()
            if self.modelParams.product_model
            else None
        )
        if old_value and (not new_values or len(set(new_values)) > 1):
            return old_value
        return new_values[0]

    def _product_type_values(self) -> list[str]:
        values: list[str] = []
        for record in self.AICameraModel:
            if record.AIParameterName != PRODUCT_TYPE_PARAMETER:
                continue
            value = record.AIParameterValue
            if not isinstance(value, str) or not value.strip():
                raise ValueError("产品类型的 AIParameterValue 必须是非空字符串")
            values.append(value.strip())
        return values

    # 在方法定义后取实际类型，兼容源码 function 和二进制 wheel 的 cyfunction；
    # 类体内存在同名字段 ``type``，因此通过 ``builtins.type`` 取类型。
    model_config = ConfigDict(
        extra="allow",
        ignored_types=(builtins.type(_product_type_values),),
    )
