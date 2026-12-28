"""Unit tests for DCFuseService lifecycle, registration, and end-to-end detect."""

from types import SimpleNamespace

import numpy as np
import pytest

from schemas.data_base import InputParamsBusiness
from schemas.exceptions import ModelInferenceError, ProductNotRegisteredError
from services.base import Detection, DetectionResult, InspectionVerdict, xyxy_region
from services.inference import TensorInfo
from services.scenario_registry import scenario_registry

from vie_plugin_dc_fuse import plugin as dc_fuse_plugin
from vie_plugin_dc_fuse.inference import DCFuseDetector
from vie_plugin_dc_fuse.rules import DC_FUSE_CLASS_NAMES
from vie_plugin_dc_fuse.service import DCFuseService


_CLASS_ID_BY_NAME = {name: idx for idx, name in enumerate(DC_FUSE_CLASS_NAMES)}


def _fake_settings():
    return SimpleNamespace(
        ONNX_REQUIRE_CUDA=False,
        ORT_CUDA_DEVICE_ID=0,
        ORT_CUDNN_CONV_ALGO_SEARCH="HEURISTIC",
        ORT_ARENA_EXTEND_STRATEGY="kSameAsRequested",
        ORT_CUDA_MEM_LIMIT_GB=0.0,
    )


class _FakeRunner:
    providers = ("CPUExecutionProvider",)

    def __init__(self, output_channels: int = 14) -> None:
        self.input_infos = (TensorInfo("images", (1, 3, 32, 32), "tensor(float)"),)
        self.output_infos = (
            TensorInfo("output0", (1, output_channels, None), "tensor(float)"),
        )
        self.close_calls = 0

    def run(self, _inputs):
        return [np.zeros((1, 14, 1), dtype=np.float32)]

    def run_many(self, batch_inputs):
        return [[np.zeros((1, 14, 1), dtype=np.float32)] for _ in batch_inputs]

    def close(self):
        self.close_calls += 1


class _StubDetector:
    def __init__(self, detections: list[Detection]) -> None:
        self._detections = detections
        self.closed = False

    def infer(self, image: np.ndarray) -> DetectionResult:
        return DetectionResult(detections=list(self._detections), source_image=image)

    def close(self) -> None:
        self.closed = True


def _det(
    class_name: str,
    box: tuple[float, float, float, float] = (10.0, 20.0, 50.0, 60.0),
    score: float = 0.92,
) -> Detection:
    return Detection(
        region=xyxy_region(box),
        score=score,
        class_id=_CLASS_ID_BY_NAME[class_name],
        class_name=class_name,
    )


def _service_with_stub_detector(detections: list[Detection]) -> DCFuseService:
    service = DCFuseService.__new__(DCFuseService)
    service.settings = _fake_settings()
    service.detector = _StubDetector(detections)
    service._runner_groups = []
    return service


def test_importing_plugin_registers_dc_fuse_service():
    assert dc_fuse_plugin.dc_fuse_router.detector_type == "dc_fuse"
    assert "dc_fuse" in scenario_registry.list_scenarios()
    assert scenario_registry.snapshot()["dc_fuse"] is DCFuseService


def test_service_initializes_onnx_runner_and_closes_idempotently(monkeypatch):
    fake_runner = _FakeRunner()
    created_specs = []

    def _fake_factory(spec, onnx_options, status_registry=None):
        created_specs.append((spec, onnx_options, status_registry))
        return fake_runner

    monkeypatch.setattr(
        "services.inference.group.create_inference_runner",
        _fake_factory,
    )

    service = DCFuseService(_fake_settings())
    try:
        assert isinstance(service.detector, DCFuseDetector)
        assert len(created_specs) == 1
        spec, _, _ = created_specs[0]
        assert spec.scenario == "dc_fuse"
        assert spec.model_role == "merged_crossbeam"
        assert spec.onnx_path == "./weights/dc_fuse/best_v3_0_ov400.onnx"
    finally:
        service.close()
        service.close()

    assert fake_runner.close_calls == 1


def test_service_rolls_back_runner_when_detector_init_fails(monkeypatch):
    bad_runner = _FakeRunner(output_channels=99)

    monkeypatch.setattr(
        "services.inference.group.create_inference_runner",
        lambda spec, onnx_options, status_registry=None: bad_runner,
    )

    with pytest.raises(ModelInferenceError) as exc_info:
        DCFuseService(_fake_settings())

    assert exc_info.value.context["scenario"] == "dc_fuse"
    assert bad_runner.close_calls == 1


def test_service_detect_returns_pass_verdict_and_normalized_8_point_coordinates():
    detections = [
        *[_det("nut_2", (20.0, 10.0, 40.0, 50.0)) for _ in range(12)],
        *[_det("metal_piece_4", (10.0, 20.0, 30.0, 40.0)) for _ in range(4)],
        *[_det("brass_plate_6", (40.0, 20.0, 80.0, 80.0)) for _ in range(6)],
    ]
    service = _service_with_stub_detector(detections)

    result = service.detect(
        InputParamsBusiness(
            image=np.zeros((100, 200, 3), dtype=np.uint8),
            product_type="六路无熔丝盒无磁环",
        )
    )

    assert result.verdict is InspectionVerdict.PASS
    assert result.status is True
    assert result.message == "检测成功"
    payload = result.to_dict()
    assert payload["index"] == 0
    assert payload["verdict"] == "PASS"
    assert payload["status"] == "true"
    assert len(result.detailList) == 22
    assert all(item.verdict is InspectionVerdict.PASS for item in result.detailList)

    nut_item = next(item for item in result.detailList if item.scene == "nut_2")
    assert nut_item.coordinate == pytest.approx(
        [0.1, 0.1, 0.2, 0.1, 0.2, 0.5, 0.1, 0.5]
    )


def test_service_detect_returns_fail_verdict_with_per_item_status():
    detections = [
        *[_det("nut_2") for _ in range(11)],
        _det("no_nut2"),
        *[_det("metal_piece_4") for _ in range(4)],
        *[_det("brass_plate_6") for _ in range(6)],
    ]
    service = _service_with_stub_detector(detections)

    result = service.detect(
        InputParamsBusiness(
            image=np.zeros((100, 100, 3), dtype=np.uint8),
            product_type="六路无熔丝盒无磁环",
        )
    )

    assert result.verdict is InspectionVerdict.FAIL
    assert result.status is False
    payload = result.to_dict()
    assert payload["verdict"] == "FAIL"
    assert payload["status"] == "false"

    by_scene = {item.scene: item.verdict for item in result.detailList}
    assert by_scene["nut_2"] is InspectionVerdict.FAIL
    assert by_scene["no_nut2"] is InspectionVerdict.FAIL
    assert by_scene["metal_piece_4"] is InspectionVerdict.PASS
    assert by_scene["brass_plate_6"] is InspectionVerdict.PASS


def test_service_detect_fails_on_empty_detections():
    service = _service_with_stub_detector([])

    result = service.detect(
        InputParamsBusiness(
            image=np.zeros((100, 100, 3), dtype=np.uint8),
            product_type="六路无熔丝盒无磁环",
        )
    )

    assert result.verdict is InspectionVerdict.FAIL
    assert result.detailList == []


def test_service_detect_propagates_unregistered_product_error():
    service = _service_with_stub_detector([])

    with pytest.raises(ProductNotRegisteredError):
        service.detect(
            InputParamsBusiness(
                image=np.zeros((100, 100, 3), dtype=np.uint8),
                product_type="未知型号",
            )
        )
