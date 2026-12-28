"""Configuration contract tests for the 2.0 ONNX Runtime dc-fuse plugin."""

import pytest
from pydantic import ValidationError

from vie_plugin_dc_fuse.config import DcFuseConfig, get_weight_paths


def test_config_defaults_and_weight_paths():
    config = DcFuseConfig(_env_file=None)

    assert config.model_path == "./weights/dc_fuse/best_v3_0_ov400.onnx"
    assert config.runner_models() == {
        "merged_crossbeam": "./weights/dc_fuse/best_v3_0_ov400.onnx",
    }
    assert config.conf_threshold == 0.4
    assert config.nms_threshold == 0.5
    assert config.tile_overlap == 400
    assert config.effective_conf_threshold == 0.4
    assert get_weight_paths() == ["./weights/dc_fuse/best_v3_0_ov400.onnx"]


def test_config_reads_scene_prefixed_and_nested_environment(monkeypatch):
    monkeypatch.setenv("DC_FUSE_MODEL_PATH", "./weights/dc_fuse/custom.onnx")
    monkeypatch.setenv("DC_FUSE_CLASS_CONF_THRESHOLDS__METAL_PIECE_4", "0.25")

    config = DcFuseConfig(_env_file=None)

    assert config.model_path == "./weights/dc_fuse/custom.onnx"
    assert config.class_conf_thresholds.metal_piece_4 == 0.25
    assert config.effective_conf_threshold == 0.25
    assert get_weight_paths() == ["./weights/dc_fuse/custom.onnx"]


@pytest.mark.parametrize(
    "field,value",
    [
        ("model_path", ""),
        ("conf_threshold", 1.1),
        ("nms_threshold", -0.1),
        ("tile_overlap", -1),
        ("copper_max_aspect_ratio", 0),
        ("copper_max_aspect_ratio", float("inf")),
        ("crossbeam_top_exclusion_ratio", -0.01),
        ("crossbeam_top_exclusion_ratio", 1.01),
        ("class_conf_thresholds", {"unknown_class": 0.5}),
    ],
)
def test_config_rejects_invalid_values(field, value):
    with pytest.raises(ValidationError):
        DcFuseConfig(_env_file=None, **{field: value})
