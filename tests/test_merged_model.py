"""合并横梁模型的请求隔离、数量/缺件判定与错误契约。"""
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from pydantic import ValidationError

from schemas.data_base import InputParamsBusiness
from schemas.exceptions import ModelInferenceError
from services.inference import TensorInfo
from vie_plugin_dc_fuse.business_logic import DCFuseDetectorAPI
from vie_plugin_dc_fuse.config import DcFuseConfig


class Runner:
    input_infos = (TensorInfo('images', (1, 3, 32, 32), 'tensor(float)'),)
    providers = ('FakeExecutionProvider',)

    def __init__(self, nc, rows):
        self.closed = 0
        self.calls = 0
        self.output_infos = (TensorInfo('output0', (1, 4+nc, None), 'tensor(float)'),)
        self.prediction = np.zeros((1, 4+nc, len(rows)), dtype=np.float32)
        for i, (cid, x, y) in enumerate(rows):
            self.prediction[0, :4, i] = [x+.5, y+1, 1, 2]
            self.prediction[0, 4+cid, i] = .9

    def run(self, inputs):
        self.calls += 1
        return [self.prediction.copy()]

    def close(self):
        self.closed += 1


def positive_rows(beam_count=4):
    return [(cid, 1+i*2, y) for cid, count, y in
            [(0, 5, 1), (8, 10, 5), (9, 5, 9), (2, 4, 13), (1, beam_count, 17)]
            for i in range(count)]


def api_with(rows):
    runner = Runner(10, rows)
    with patch('vie_plugin_dc_fuse.business_logic.create_inference_runner', return_value=runner) as factory:
        api = DCFuseDetectorAPI(MagicMock())
    factory.assert_called_once()
    assert factory.call_args.args[0].onnx_path.endswith('best_v3_0_ov400.onnx')
    return api, runner


def request(product='五路有熔丝盒有磁环'):
    return InputParamsBusiness(image=np.zeros((32,32,3), dtype=np.uint8), product_type=product)


@pytest.mark.parametrize('beam_count,expected', [(0, 'FAIL'), (3, 'FAIL'), (4, 'PASS'), (5, 'FAIL')])
def test_merged_beam_count_and_response_contract(beam_count, expected):
    api, new = api_with(positive_rows(beam_count))
    try:
        result = api.detect(request()).to_dict()
        assert result['verdict'] == expected
        assert result['status'] == ('true' if expected == 'PASS' else 'false')
        assert not result['error_msg']
        assert sum(d['scene']=='crossbeam_screw' for d in result['detailList']) == beam_count
        assert not any(d['scene'].startswith(('upper_', 'lower_')) for d in result['detailList'])
        assert all(len(d['coordinate'])==8 and all(0<=v<=1 for v in d['coordinate']) for d in result['detailList'])
    finally:
        api.close()
    assert new.closed == 1


def test_missing_label_fails_even_with_four_positive_beams():
    api, _ = api_with(positive_rows()+[(3, 27, 22)])
    try:
        result = api.detect(request()).to_dict()
        assert result['verdict'] == 'FAIL'
        assert all(d['verdict']=='FAIL' for d in result['detailList']
                   if d['scene'] in ('crossbeam_screw', 'no_crossbeam_screw'))
        assert any(d['scene']=='no_crossbeam_screw' for d in result['detailList'])
    finally:
        api.close()


def test_empty_merged_result_is_fail():
    api, _ = api_with([])
    try:
        result=api.detect(request()).to_dict()
        assert result['verdict']=='FAIL' and result['detailList']==[] and not result['error_msg']
    finally:
        api.close()


def test_parallel_requests_share_selected_model():
    rows = positive_rows() + [(7, 1+i*2, 25) for i in range(10)]
    api, runner = api_with(rows)
    detector = api.detector
    params = [request(), request('五路有熔丝盒无磁环')] * 10
    try:
        with ThreadPoolExecutor(max_workers=4) as pool:
            results = list(pool.map(api.detect, params))
        assert api.detector is detector and detector.nc == 10
        assert all(r.verdict.value == 'PASS' for r in results)
        assert all(any(d.scene == 'crossbeam_screw' for d in r.detailList) == (i % 2 == 0)
                   for i, r in enumerate(results))
        assert runner.calls == 20
    finally:
        api.close()
        api.close()
    assert runner.closed == 1


def test_wrong_class_output_is_execution_error():
    api, new = api_with(positive_rows())
    new.prediction=np.zeros((1,16,1), dtype=np.float32)
    try:
        with pytest.raises(ModelInferenceError):
            api.detect(request())
    finally:
        api.close()


def test_merged_init_failure_closes_selected_runner():
    runner = Runner(10, [])
    with (patch('vie_plugin_dc_fuse.business_logic.create_inference_runner', return_value=runner),
          patch('vie_plugin_dc_fuse.business_logic.DCFuseDetector', side_effect=RuntimeError('bad merged model')),
          pytest.raises(ModelInferenceError)):
        DCFuseDetectorAPI(MagicMock())
    assert runner.closed == 1


@pytest.mark.parametrize('value', [-.1,1.1,float('nan'),'bad'])
def test_invalid_merged_threshold_rejected(value):
    with pytest.raises(ValidationError):
        DcFuseConfig(_env_file=None, class_conf_thresholds={"crossbeam_screw": value})


@pytest.mark.parametrize('name,value', [
    ('crossbeam_top_exclusion_ratio', -.1),
    ('crossbeam_top_exclusion_ratio', 1.1),
    ('crossbeam_top_exclusion_ratio', float('nan')),
    ('crossbeam_top_exclusion_ratio', float('inf')),
])
def test_invalid_merged_settings_rejected(name, value):
    with pytest.raises(ValidationError):
        DcFuseConfig(_env_file=None, **{name: value})


def merged_positive_rows(judge):
    rows = []
    counts = {
        0: judge.ways,
        1: judge.crossbeam_screw_count,
        2: min(judge.metal_piece_counts) if judge.is_detect_metal_piece else 0,
        7: judge.ways * 2 if judge.is_detect_nut else 0,
        8: judge.ways * 2 if judge.is_detectscrew else 0,
        9: judge.ways if judge.is_small_screw else 0,
    }
    for class_id, count in counts.items():
        rows.extend((class_id, 1+i*2, 5+class_id*2) for i in range(count))
    return rows


@pytest.mark.parametrize('product_type', list(DCFuseDetectorAPI.SUPPORTED_TYPES))
def test_every_product_uses_merged_model_and_configured_counts(product_type):
    judge = DCFuseDetectorAPI.SUPPORTED_TYPES[product_type]
    expected_beams = judge.crossbeam_screw_count
    api, new = api_with(merged_positive_rows(judge))
    try:
        result = api.detect(request(product_type)).to_dict()
        assert result['verdict'] == 'PASS'
        assert sum(d['scene'] == 'crossbeam_screw' for d in result['detailList']) == expected_beams
        assert not any(d['scene'].startswith(('upper_', 'lower_')) for d in result['detailList'])
        assert new.calls >= 1 and api.detector.nc == 10
    finally:
        api.close()


@pytest.mark.parametrize('product_type', [
    name for name, judge in DCFuseDetectorAPI.SUPPORTED_TYPES.items()
    if judge.crossbeam_screw_count
])
def test_merged_missing_label_fails_for_each_beam_product(product_type):
    judge = DCFuseDetectorAPI.SUPPORTED_TYPES[product_type]
    rows = merged_positive_rows(judge) + [(3, 27, 23)]
    api, _ = api_with(rows)
    try:
        result = api.detect(request(product_type)).to_dict()
        assert result['verdict'] == 'FAIL'
        assert any(d['scene'] == 'no_crossbeam_screw' for d in result['detailList'])
    finally:
        api.close()
