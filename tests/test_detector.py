"""Unit tests for DCFuseDetector tiled composition and filtering."""

import numpy as np

from services.base import Detector, TiledDetector, region_box
from services.inference import TensorInfo

from vie_plugin_dc_fuse.config import DcFuseClassThresholds, DcFuseConfig
from vie_plugin_dc_fuse.inference import DCFuseDetector
from vie_plugin_dc_fuse.rules import DC_FUSE_CLASS_NAMES


_CLASS_ID_BY_NAME = {name: idx for idx, name in enumerate(DC_FUSE_CLASS_NAMES)}


def _yolo_output(entries: list[tuple[str, float, tuple[float, float, float, float]]]) -> np.ndarray:
    """Build a BCN (1, 14, N) YOLO output tensor with cx, cy, w, h boxes."""
    output = np.zeros((1, 14, max(len(entries), 1)), dtype=np.float32)
    for idx, (class_name, score, (cx, cy, w, h)) in enumerate(entries):
        output[0, :4, idx] = [cx, cy, w, h]
        output[0, 4 + _CLASS_ID_BY_NAME[class_name], idx] = score
    return output


class _FakeRunner:
    providers = ("CPUExecutionProvider",)

    def __init__(
        self,
        *,
        input_size: int = 100,
        single_output: np.ndarray | None = None,
        batch_outputs: list[list[np.ndarray]] | None = None,
    ) -> None:
        self.input_infos = (
            TensorInfo("images", (1, 3, input_size, input_size), "tensor(float)"),
        )
        self.output_infos = (
            TensorInfo("output0", (1, 14, None), "tensor(float)"),
        )
        self._single_output = single_output
        self._batch_outputs = batch_outputs
        self.run_calls = 0
        self.run_many_calls = 0
        self.last_batch_size = 0
        self.closed = False

    def run(self, _inputs):
        self.run_calls += 1
        assert self._single_output is not None
        return [self._single_output]

    def run_many(self, batch_inputs):
        self.run_many_calls += 1
        self.last_batch_size = len(batch_inputs)
        assert self._batch_outputs is not None
        return self._batch_outputs

    def close(self):
        self.closed = True


def test_dc_fuse_detector_inherits_tiled_detector_and_uses_config_thresholds():
    runner = _FakeRunner(input_size=32)
    config = DcFuseConfig(
        _env_file=None,
        conf_threshold=0.45,
        nms_threshold=0.55,
        tile_overlap=240,
        class_conf_thresholds=DcFuseClassThresholds(metal_piece_4=0.25),
    )

    detector = DCFuseDetector(runner, config)

    assert isinstance(detector, TiledDetector)
    assert isinstance(detector, Detector)
    assert detector.tile_overlap == 240
    assert detector.detector.confidence_threshold == 0.25
    assert detector.detector.iou_threshold == 0.55


def test_dc_fuse_detector_runs_small_image_without_tiling_and_filters_confidence():
    runner = _FakeRunner(
        input_size=32,
        single_output=_yolo_output(
            [
                ("brass_plate_6", 0.90, (16, 16, 12, 16)),
                ("screw_1", 0.70, (8, 8, 6, 6)),
            ]
        ),
    )
    detector = DCFuseDetector(runner, DcFuseConfig(_env_file=None))

    result = detector.infer(np.zeros((32, 32, 3), dtype=np.uint8))
    detector.close()

    assert runner.run_calls == 1
    assert runner.run_many_calls == 0
    assert runner.closed is False
    assert [(d.class_name, round(d.score, 2)) for d in result.detections] == [
        ("brass_plate_6", 0.90)
    ]


def test_dc_fuse_detector_tiles_large_image_and_applies_full_image_geometry_filters():
    runner = _FakeRunner(
        input_size=600,
        batch_outputs=[
            [
                _yolo_output(
                    [
                        ("crossbeam_screw", 0.85, (100, 60, 40, 40)),
                        ("brass_plate_6", 0.90, (200, 300, 120, 60)),
                    ]
                )
            ],
            [_yolo_output([("crossbeam_screw", 0.88, (100, 60, 40, 40))])],
            [_yolo_output([("brass_plate_6", 0.92, (200, 300, 80, 80))])],
            [_yolo_output([])],
        ],
    )
    config = DcFuseConfig(
        _env_file=None,
        tile_overlap=200,
        crossbeam_top_exclusion_ratio=0.10,
        copper_max_aspect_ratio=1.0,
    )
    detector = DCFuseDetector(runner, config)

    result = detector.infer(np.zeros((1000, 1000, 3), dtype=np.uint8))

    assert runner.run_calls == 0
    assert runner.run_many_calls == 1
    assert runner.last_batch_size == 4
    by_name = {d.class_name: region_box(d.region) for d in result.detections}
    assert set(by_name) == {"crossbeam_screw", "brass_plate_6"}
    assert by_name["crossbeam_screw"] == (80.0, 440.0, 120.0, 480.0)
    assert by_name["brass_plate_6"] == (560.0, 260.0, 640.0, 340.0)


def test_dc_fuse_detector_drops_sub_threshold_box_before_cross_tile_dedup():
    runner = _FakeRunner(
        input_size=600,
        batch_outputs=[
            [_yolo_output([("screw_1", 0.60, (500, 250, 100, 100))])],
            [_yolo_output([])],
            [_yolo_output([("screw_1", 0.85, (100, 250, 40, 40))])],
            [_yolo_output([])],
        ],
    )
    config = DcFuseConfig(_env_file=None, tile_overlap=200)
    detector = DCFuseDetector(runner, config)

    result = detector.infer(np.zeros((1000, 1000, 3), dtype=np.uint8))

    assert len(result.detections) == 1
    assert result.detections[0].class_name == "screw_1"
    assert round(result.detections[0].score, 2) == 0.85
    assert region_box(result.detections[0].region) == (480.0, 230.0, 520.0, 270.0)


def test_dc_fuse_detector_preserves_lower_per_class_threshold():
    runner = _FakeRunner(
        input_size=32,
        single_output=_yolo_output([("metal_piece_4", 0.30, (16, 16, 10, 10))]),
    )
    config = DcFuseConfig(
        _env_file=None,
        conf_threshold=0.50,
        class_conf_thresholds=DcFuseClassThresholds(metal_piece_4=0.25),
    )
    detector = DCFuseDetector(runner, config)

    result = detector.infer(np.zeros((32, 32, 3), dtype=np.uint8))

    assert [(d.class_name, round(d.score, 2)) for d in result.detections] == [
        ("metal_piece_4", 0.30)
    ]
