"""Cython Pydantic method compatibility contract tests for dc-fuse."""

from vie_plugin_dc_fuse.config import DcFuseConfig
from vie_plugin_dc_fuse.schemas import DCFuseRequest


def test_pydantic_models_declare_method_ignored_types_for_cython():
    assert isinstance(
        DcFuseConfig.runner_models,
        DcFuseConfig.model_config["ignored_types"],
    )
    assert isinstance(
        DCFuseRequest._product_type_values,
        DCFuseRequest.model_config["ignored_types"],
    )
