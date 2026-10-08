"""10类切图模型的分类阈值和空间过滤测试。"""
import numpy as np
import pytest
from pydantic import ValidationError

from schemas.data_base import DetectResult
from services.inference import TensorInfo
from vie_plugin_dc_fuse.config import DcFuseConfig
from vie_plugin_dc_fuse.dc_fuse_detect import DCFuseDetector


class RawRunner:
    input_infos = (TensorInfo('images', (1, 3, 32, 32), 'tensor(float)'),)
    output_infos = (TensorInfo('output0', (1, 14, None), 'tensor(float)'),)
    providers = ('FakeExecutionProvider',)

    def __init__(self, rows):
        self.prediction = np.zeros((1, 14, len(rows)), dtype=np.float32)
        for index, (x1, y1, x2, y2, score, class_id) in enumerate(rows):
            self.prediction[0, :4, index] = [(x1+x2)/2, (y1+y2)/2, x2-x1, y2-y1]
            self.prediction[0, 4+class_id, index] = score

    def run(self, inputs):
        return [self.prediction.copy()]

    def close(self):
        pass


def model(rows, **kwargs):
    cfg = DcFuseConfig(_env_file=None)
    options = dict(
        class_conf_thresholds=cfg.class_conf_thresholds.model_dump(),
        copper_max_aspect_ratio=cfg.copper_max_aspect_ratio,
        crossbeam_top_exclusion_ratio=cfg.crossbeam_top_exclusion_ratio,
    )
    options.update(kwargs)
    return DCFuseDetector(RawRunner(rows), cfg.conf_threshold, **options)


def test_default_class_thresholds():
    cfg = DcFuseConfig(_env_file=None)
    assert cfg.class_conf_thresholds.model_dump() == {
        'screw_1': .75, 'brass_plate_6': .75, 'small_screw_8': .70,
        'metal_piece_4': .50, 'crossbeam_screw': .55,
    }
    assert cfg.copper_max_aspect_ratio == 1.0
    assert cfg.crossbeam_top_exclusion_ratio == .10


def test_nested_environment_overrides_preserve_other_defaults(monkeypatch):
    monkeypatch.setenv('DC_FUSE_CLASS_CONF_THRESHOLDS', '{"brass_plate_6":0.8}')
    monkeypatch.setenv('DC_FUSE_CLASS_CONF_THRESHOLDS__SCREW_1', '0.76')
    monkeypatch.setenv('DC_FUSE_COPPER_MAX_ASPECT_RATIO', '0.9')
    cfg = DcFuseConfig(_env_file=None)
    assert cfg.class_conf_thresholds.brass_plate_6 == .8
    assert cfg.class_conf_thresholds.screw_1 == .76
    assert cfg.class_conf_thresholds.crossbeam_screw == .55
    assert cfg.copper_max_aspect_ratio == .9
    explicit = DcFuseConfig(_env_file=None, class_conf_thresholds={'screw_1': .77})
    assert explicit.class_conf_thresholds.screw_1 == .77


@pytest.mark.parametrize('value', [-.01, 1.01, float('nan'), float('inf'), 'invalid'])
def test_invalid_class_threshold_rejected(value):
    with pytest.raises(ValidationError):
        DcFuseConfig(_env_file=None, class_conf_thresholds={'screw_1': value})


def test_unknown_config_class_rejected():
    with pytest.raises(ValidationError):
        DcFuseConfig(_env_file=None, class_conf_thresholds={'screw_typo': .7})


@pytest.mark.parametrize('value', [0, -1, float('nan'), float('inf'), 'invalid'])
def test_invalid_copper_ratio_rejected(value):
    with pytest.raises(ValidationError):
        DcFuseConfig(_env_file=None, copper_max_aspect_ratio=value)


@pytest.mark.parametrize('class_id,threshold', [
    (0, .75), (1, .55), (2, .50), (3, .4), (4, .4),
    (5, .4), (6, .4), (7, .4), (8, .75), (9, .7),
])
@pytest.mark.parametrize('offset,kept', [(-.01, False), (0, False), (.01, True)])
def test_per_class_confidence_boundary(class_id, threshold, offset, kept):
    detector = model([[2, 5, 5, 11, threshold+offset, class_id]])
    result = detector.infer(np.zeros((32, 32, 3), dtype=np.uint8))
    assert result.class_ids == ([class_id] if kept else [])


def test_rejected_best_class_is_not_reclassified():
    detector = model([[2, 5, 5, 11, .74, 8]])
    detector.runner.prediction[0, 4+1, 0] = .6
    assert detector.infer(np.zeros((32, 32, 3), dtype=np.uint8)).boxes == []


def test_pre_nms_filter_preserves_raw_outputs():
    detector = model([[1, 1, 4, 10, .74, 8], [5, 5, 8, 12, .8, 8]])
    raw = detector.runner.prediction.copy()
    _, meta = detector.preprocess(np.zeros((32, 32, 3), dtype=np.uint8))
    result = detector.post_process([[raw]], meta)
    np.testing.assert_array_equal(raw, detector.runner.prediction)
    assert result.class_ids == [8]
    assert result.boxes == [[5, 5, 8, 12]]


def test_low_threshold_class_survives_high_global_prefilter():
    detector = model([[2, 5, 5, 11, .41, 3]], class_conf_thresholds={'crossbeam_screw': .8})
    assert detector.confThreshold == .4
    assert detector.infer(np.zeros((32, 32, 3), dtype=np.uint8)).class_ids == [3]


def test_copper_ratio_filters_only_copper_and_aligns_fields():
    image = np.zeros((32, 32, 3), dtype=np.uint8)
    detector = model([[1, 1, 7, 4, .9, 0], [8, 1, 11, 7, .8, 0],
                      [12, 1, 15, 4, .85, 0], [16, 1, 22, 4, .5, 5]])
    result = detector.infer(image)
    assert sorted(result.class_ids) == [0, 0, 5]
    assert len(result.boxes) == len(result.scores) == len(result.class_ids) == len(result.class_names) == 3
    assert isinstance(result, DetectResult) and result.ori_img is image


@pytest.mark.parametrize('size', [32, 64])
def test_top_filter_uses_original_height_and_keeps_other_classes(size):
    rows = [[1, 1, 2, 4, .9, 1], [5, 1, 6, 5, .8, 1],
            [9, 1, 10, 3, .7, 3], [13, 1, 14, 3, .85, 8]]
    image = np.zeros((size, size, 3), dtype=np.uint8)
    detector = model(rows, crossbeam_top_exclusion_ratio=.125)
    result = detector.infer(image)
    assert sorted(result.class_ids) == [1, 3, 8]
    assert len(result.boxes) == len(result.scores) == len(result.class_names) == 3
    assert isinstance(result, DetectResult) and result.ori_img is image
    assert next(box for box, cid in zip(result.boxes, result.class_ids) if cid == 1)[3] == pytest.approx(5*size/32)
