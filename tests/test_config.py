import pytest
from pydantic import ValidationError

from vie_plugin_dc_fuse.config import DcFuseConfig


def test_config_uses_current_model_and_prefixed_environment(monkeypatch):
    monkeypatch.setenv("DC_FUSE_CONF_THRESHOLD", "0.5")
    cfg = DcFuseConfig(_env_file=None)
    assert cfg.model_path == "./weights/dc_fuse/best_v3_0_ov400.onnx"
    assert cfg.conf_threshold == 0.5
    assert cfg.tile_overlap == 400


@pytest.mark.parametrize("name,value", [
    ("model_path", ""), ("conf_threshold", -0.1), ("conf_threshold", 1.1),
    ("tile_overlap", -1), ("tile_overlap", 2.5),
])
def test_config_rejects_invalid_values(name, value):
    with pytest.raises(ValidationError):
        DcFuseConfig(_env_file=None, **{name: value})
