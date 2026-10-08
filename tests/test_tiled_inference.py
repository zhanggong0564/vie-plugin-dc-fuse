"""当前10类模型的切图、去重和业务判定测试。"""
from unittest.mock import MagicMock

import numpy as np
import pytest

from schemas.data_base import InputParamsBusiness
from schemas.exceptions import ModelInferenceError
from services.inference import TensorInfo
from vie_plugin_dc_fuse.business_logic import DCFuseDetectorAPI
from vie_plugin_dc_fuse.config import DcFuseConfig
from vie_plugin_dc_fuse.dc_fuse_detect import DCFuseDetector


class SyntheticRunner:
    input_infos = (TensorInfo('images', (1, 3, 32, 32), 'tensor(float)'),)
    output_infos = (TensorInfo('output0', (1, 14, 1), 'tensor(float)'),)
    providers = ('FakeExecutionProvider',)

    def __init__(self, rows):
        self.rows = np.asarray(rows, dtype=np.float32).reshape(-1, 6)
        self.calls = 0

    def run(self, inputs):
        self.calls += 1
        return [self.rows.copy() if self.calls == 1 else np.empty((0, 6), dtype=np.float32)]

    def close(self):
        pass


@pytest.fixture
def synthetic_pipeline(monkeypatch):
    monkeypatch.setattr('services.tiled_yolo.run_yolo_nms',
                        lambda rows, **_kwargs: [rows.copy()])
    monkeypatch.setattr('services.tiled_yolo.restore_yolo_boxes',
                        lambda rows, *_args: rows.copy())


def api_with_rows(rows):
    api = object.__new__(DCFuseDetectorAPI)
    api.settings = MagicMock()
    cfg = DcFuseConfig(_env_file=None)
    api.detector = DCFuseDetector(
        SyntheticRunner(rows), cfg.conf_threshold, tile_overlap=cfg.tile_overlap,
        crossbeam_top_exclusion_ratio=cfg.crossbeam_top_exclusion_ratio,
    )
    return api


def ideal_rows(judge):
    counts = {
        0: judge.ways,
        1: judge.crossbeam_screw_count,
        2: min(judge.metal_piece_counts) if judge.is_detect_metal_piece else 0,
        7: judge.ways * 2 if judge.is_detect_nut else 0,
        8: judge.ways * 2 if judge.is_detectscrew else 0,
        9: judge.ways if judge.is_small_screw else 0,
    }
    rows = []
    for class_id, count in counts.items():
        for index in range(count):
            left, top = 10 + index * 3, 100 + class_id * 5
            rows.append([left, top, left + 1, top + 1, 0.9, class_id])
    return rows


@pytest.mark.parametrize('product_type', list(DCFuseDetectorAPI.SUPPORTED_TYPES))
def test_all_product_rules_work_after_tiled_detection(synthetic_pipeline, product_type):
    api = api_with_rows(ideal_rows(DCFuseDetectorAPI.SUPPORTED_TYPES[product_type]))
    result = api.detect(InputParamsBusiness(
        image=np.zeros((500, 500, 3), dtype=np.uint8), product_type=product_type,
    )).to_dict()
    assert api.detector.runner.calls == 4
    assert result['verdict'] == 'PASS' and result['status'] == 'true'
    assert all(item['verdict'] == 'PASS' for item in result['detailList'])
    assert all(len(item['coordinate']) == 8 for item in result['detailList'])
    assert all(0 <= value <= 1 for item in result['detailList'] for value in item['coordinate'])


def test_missing_label_not_removed_by_present_label(synthetic_pipeline):
    product = '五路有熔丝盒有磁环'
    rows = ideal_rows(DCFuseDetectorAPI.SUPPORTED_TYPES[product])
    screw = next(row for row in rows if row[5] == 8)
    rows.append([*screw[:4], 0.8, 5])
    api = api_with_rows(rows)
    result = api.detect(InputParamsBusiness(
        image=np.zeros((500, 500, 3), dtype=np.uint8), product_type=product,
    )).to_dict()
    assert result['verdict'] == 'FAIL' and result['status'] == 'false'
    assert any(item['scene'] == 'no_screw_1' for item in result['detailList'])


def test_empty_tiled_result_is_fail_not_execution_error(synthetic_pipeline):
    api = api_with_rows([])
    result = api.detect(InputParamsBusiness(
        image=np.zeros((500, 500, 3), dtype=np.uint8),
        product_type='五路有熔丝盒有磁环',
    )).to_dict()
    assert result['verdict'] == 'FAIL' and result['status'] == 'false'
    assert result['detailList'] == [] and not result['error_msg']


def test_execution_failure_propagates_instead_of_becoming_fail():
    api = api_with_rows([])
    api.detector.runner.run = MagicMock(side_effect=RuntimeError('model unavailable'))
    with pytest.raises(ModelInferenceError):
        api.detect(InputParamsBusiness(
            image=np.zeros((500, 500, 3), dtype=np.uint8),
            product_type='五路有熔丝盒有磁环',
        ))


def test_weak_overlapping_metal_is_removed_before_business_count(synthetic_pipeline):
    product = '五路有熔丝盒有磁环'
    rows = ideal_rows(DCFuseDetectorAPI.SUPPORTED_TYPES[product])
    metal = next(row for row in rows if row[5] == 2)
    # Intersection is only 10% of either box, below the previous thresholds.
    rows.append([metal[0] + 0.9, metal[1], metal[2] + 0.9, metal[3], 0.51, 2])
    api = api_with_rows(rows)
    image = np.zeros((500, 500, 3), dtype=np.uint8)
    result = api.detect(InputParamsBusiness(image=image, product_type=product)).to_dict()
    assert result['verdict'] == 'PASS'
    assert sum(item['scene'] == 'metal_piece_4' for item in result['detailList']) == 4
