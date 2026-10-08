from unittest.mock import MagicMock, patch

import pytest

from services.inference import OnnxRuntimeOptions, RunnerSpec
from services.scenario_registry import scenario_registry
from vie_plugin_dc_fuse.business_logic import DCFuseDetectorAPI
from vie_plugin_dc_fuse.config import DcFuseConfig


def test_scene_registers_with_scenario_registry():
    assert scenario_registry.snapshot()["dc_fuse"] is DCFuseDetectorAPI


def test_business_initialization_uses_only_current_model():
    settings = MagicMock()
    runner = MagicMock()
    cfg = DcFuseConfig(_env_file=None)
    with (
        patch("vie_plugin_dc_fuse.business_logic.create_inference_runner", return_value=runner) as factory,
        patch("vie_plugin_dc_fuse.business_logic.DCFuseDetector") as detector_class,
    ):
        api = DCFuseDetectorAPI(settings)
    factory.assert_called_once_with(
        RunnerSpec(scenario="dc_fuse", onnx_path=cfg.model_path, model_role="merged_crossbeam"),
        OnnxRuntimeOptions.from_settings(settings),
    )
    detector_class.assert_called_once_with(
        runner, cfg.conf_threshold, tile_overlap=400,
        class_conf_thresholds=cfg.class_conf_thresholds.model_dump(),
        copper_max_aspect_ratio=1.0, crossbeam_top_exclusion_ratio=0.1,
    )
    assert api.detector is detector_class.return_value


def test_business_initialization_closes_runner_when_detector_creation_fails():
    runner = MagicMock()
    with (
        patch("vie_plugin_dc_fuse.business_logic.create_inference_runner", return_value=runner),
        patch("vie_plugin_dc_fuse.business_logic.DCFuseDetector", side_effect=RuntimeError("detector failed")),
        pytest.raises(Exception, match="dc_fuse 模型加载失败"),
    ):
        DCFuseDetectorAPI(MagicMock())
    runner.close.assert_called_once_with()


def test_business_close_is_idempotent():
    detector = MagicMock()
    with (
        patch("vie_plugin_dc_fuse.business_logic.create_inference_runner"),
        patch("vie_plugin_dc_fuse.business_logic.DCFuseDetector", return_value=detector),
    ):
        api = DCFuseDetectorAPI(MagicMock())
    api.close()
    api.close()
    detector.close.assert_called_once_with()
