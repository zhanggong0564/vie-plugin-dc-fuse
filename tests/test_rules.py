"""Unit tests for dc-fuse pure domain filtering and product judgement rules."""

import numpy as np
import pytest

from schemas.exceptions import ProductNotRegisteredError
from services.base import Detection, DetectionResult, InspectionVerdict, xyxy_region

from vie_plugin_dc_fuse.config import DcFuseClassThresholds, DcFuseConfig
from vie_plugin_dc_fuse.rules import (
    DC_FUSE_CLASS_NAMES,
    LABEL_MAPPING,
    SUPPORTED_PRODUCT_RULES,
    filter_detections,
    judge_product,
    summarize_verdict,
)


_CLASS_ID_BY_NAME = {name: idx for idx, name in enumerate(DC_FUSE_CLASS_NAMES)}


def _det(
    class_name: str,
    score: float = 0.9,
    box: tuple[float, float, float, float] = (10.0, 200.0, 50.0, 260.0),
) -> Detection:
    return Detection(
        region=xyxy_region(box),
        score=score,
        class_id=_CLASS_ID_BY_NAME[class_name],
        class_name=class_name,
    )


def _build_valid_detections(
    product_type: str,
    metal_piece_count: int | None = None,
) -> list[Detection]:
    rule = SUPPORTED_PRODUCT_RULES[product_type]
    detections: list[Detection] = []
    if rule.detect_screw:
        detections.extend(_det("screw_1") for _ in range(rule.ways * 2))
    if rule.detect_nut:
        detections.extend(_det("nut_2") for _ in range(rule.ways * 2))
    if rule.detect_metal_piece:
        count = (
            min(rule.metal_piece_counts)
            if metal_piece_count is None
            else metal_piece_count
        )
        detections.extend(_det("metal_piece_4") for _ in range(count))
    detections.extend(_det("brass_plate_6") for _ in range(rule.ways))
    if rule.detect_small_screw:
        detections.extend(_det("small_screw_8") for _ in range(rule.ways))
    if rule.crossbeam_screw_count:
        detections.extend(
            _det("crossbeam_screw") for _ in range(rule.crossbeam_screw_count)
        )
    return detections


def test_class_names_and_label_mapping_contract():
    assert len(DC_FUSE_CLASS_NAMES) == 10
    for class_names in LABEL_MAPPING.values():
        assert set(class_names).issubset(DC_FUSE_CLASS_NAMES)


def test_filter_detections_applies_per_class_and_default_thresholds():
    config = DcFuseConfig(
        _env_file=None,
        conf_threshold=0.40,
        class_conf_thresholds=DcFuseClassThresholds(
            screw_1=0.75,
            metal_piece_4=0.25,
        ),
    )
    raw = DetectionResult(
        detections=[
            _det("screw_1", score=0.75),
            _det("screw_1", score=0.751),
            _det("nut_2", score=0.40),
            _det("nut_2", score=0.41),
            _det("metal_piece_4", score=0.25),
            _det("metal_piece_4", score=0.30),
        ]
    )

    filtered = filter_detections(raw, config)

    assert [(d.class_name, d.score) for d in filtered.detections] == [
        ("screw_1", 0.751),
        ("nut_2", 0.41),
        ("metal_piece_4", 0.30),
    ]


def test_filter_detections_excludes_top_crossbeam_screws():
    config = DcFuseConfig(_env_file=None, crossbeam_top_exclusion_ratio=0.10)
    image = np.zeros((1000, 800, 3), dtype=np.uint8)
    raw = DetectionResult(
        detections=[
            _det("crossbeam_screw", score=0.9, box=(10, 20, 40, 100.0)),
            _det("crossbeam_screw", score=0.9, box=(10, 20, 40, 100.1)),
            _det("screw_1", score=0.9, box=(10, 10, 40, 50.0)),
        ],
        source_image=image,
    )

    filtered = filter_detections(raw, config)

    assert [(d.class_name, d.region.polygon[2][1]) for d in filtered.detections] == [
        ("crossbeam_screw", 100.1),
        ("screw_1", 50.0),
    ]


def test_filter_detections_rejects_non_positive_image_height():
    config = DcFuseConfig(_env_file=None)
    with pytest.raises(ValueError, match="image_height"):
        filter_detections(DetectionResult(), config, image_height=0)


def test_filter_detections_excludes_wide_and_degenerate_brass_plate():
    config = DcFuseConfig(_env_file=None, copper_max_aspect_ratio=1.0)
    raw = DetectionResult(
        detections=[
            _det("brass_plate_6", score=0.9, box=(0, 0, 100, 100)),
            _det("brass_plate_6", score=0.9, box=(0, 0, 101, 100)),
            _det("brass_plate_6", score=0.9, box=(0, 50, 100, 50)),
            _det("metal_piece_4", score=0.9, box=(0, 0, 200, 50)),
        ]
    )

    filtered = filter_detections(raw, config)

    assert [(d.class_name, d.region.polygon[2]) for d in filtered.detections] == [
        ("brass_plate_6", (100.0, 100.0)),
        ("metal_piece_4", (200.0, 50.0)),
    ]


def test_summarize_verdict_explicitly_fails_on_empty_checks():
    assert summarize_verdict({}) is InspectionVerdict.FAIL
    assert (
        summarize_verdict({"brass_plate": InspectionVerdict.PASS})
        is InspectionVerdict.PASS
    )
    assert (
        summarize_verdict(
            {
                "brass_plate": InspectionVerdict.PASS,
                "screw": InspectionVerdict.FAIL,
            }
        )
        is InspectionVerdict.FAIL
    )


@pytest.mark.parametrize(
    "product_type,metal_piece_count",
    [
        ("五路有熔丝盒有磁环", 4),
        ("五路有熔丝盒无磁环", 4),
        ("六路无熔丝盒无磁环", 4),
        ("六路有熔丝盒无磁环", 4),
        ("七路无熔丝盒无磁环", 4),
        ("七路有熔丝盒无磁环", 2),
        ("双层五路有熔丝盒无磁环", 6),
        ("双层六路无熔丝盒无磁环", 6),
        ("双层六路有熔丝盒无磁环", 6),
        ("双层七路无熔丝盒无磁环", 4),
        ("双层七路无熔丝盒无磁环", 6),
        ("双层七路有熔丝盒无磁环", 4),
        ("双层七路有熔丝盒无磁环", 6),
    ],
)
def test_all_registered_product_types_pass_when_complete(
    product_type: str,
    metal_piece_count: int,
):
    detections = _build_valid_detections(product_type, metal_piece_count)

    judgement = judge_product(product_type, detections)

    assert judgement.verdict is InspectionVerdict.PASS
    assert judgement.item_verdicts
    assert all(v is InspectionVerdict.PASS for v in judgement.item_verdicts.values())


def test_supported_product_rules_covers_all_11_models():
    assert len(SUPPORTED_PRODUCT_RULES) == 11


@pytest.mark.parametrize(
    "product_type,extra_class,remove_class,expected_failed_key",
    [
        ("五路有熔丝盒有磁环", None, "screw_1", "screw"),
        ("五路有熔丝盒有磁环", "brass_plate_6", None, "brass_plate"),
        ("五路有熔丝盒有磁环", "no_screw_1", None, "screw"),
        ("五路有熔丝盒有磁环", "no_small_screw_8", None, "small_screw"),
        ("五路有熔丝盒有磁环", "no_crossbeam_screw", None, "crossbeam_screw"),
        ("六路无熔丝盒无磁环", "no_nut2", None, "nut"),
        ("七路有熔丝盒无磁环", "metal_piece_4", None, "metal_piece"),
        ("双层七路有熔丝盒无磁环", "metal_piece_4", None, "metal_piece"),
    ],
)
def test_product_judgement_fails_on_missing_extra_or_defect(
    product_type: str,
    extra_class: str | None,
    remove_class: str | None,
    expected_failed_key: str,
):
    detections = _build_valid_detections(product_type)
    if remove_class is not None:
        for index, det in enumerate(detections):
            if det.class_name == remove_class:
                detections.pop(index)
                break
    if extra_class is not None:
        detections.append(_det(extra_class))

    judgement = judge_product(product_type, detections)

    assert judgement.verdict is InspectionVerdict.FAIL
    assert judgement.item_verdicts[expected_failed_key] is InspectionVerdict.FAIL


def test_product_judgement_fails_on_empty_detections():
    judgement = judge_product("六路无熔丝盒无磁环", [])

    assert judgement.verdict is InspectionVerdict.FAIL
    assert set(judgement.item_verdicts) == {"nut", "metal_piece", "brass_plate"}
    assert all(v is InspectionVerdict.FAIL for v in judgement.item_verdicts.values())


def test_judge_product_raises_for_unregistered_product_type():
    with pytest.raises(ProductNotRegisteredError) as exc_info:
        judge_product("不存在的型号", [])

    assert exc_info.value.context["product_type"] == "不存在的型号"
    assert exc_info.value.context["scenario"] == "dc_fuse"
