"""Pure domain rules for dc-fuse detection filtering and product-type judgement."""

from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from schemas.exceptions import ProductNotRegisteredError
from services.base import Detection, DetectionResult, InspectionVerdict, region_box

from .config import DcFuseConfig


DC_FUSE_CLASS_NAMES: tuple[str, ...] = (
    "brass_plate_6",
    "crossbeam_screw",
    "metal_piece_4",
    "no_crossbeam_screw",
    "no_nut2",
    "no_screw_1",
    "no_small_screw_8",
    "nut_2",
    "screw_1",
    "small_screw_8",
)

LABEL_MAPPING: dict[str, tuple[str, ...]] = {
    "crossbeam_screw": ("crossbeam_screw", "no_crossbeam_screw"),
    "screw": ("screw_1", "no_screw_1"),
    "nut": ("nut_2", "no_nut2"),
    "small_screw": ("small_screw_8", "no_small_screw_8"),
    "brass_plate": ("brass_plate_6",),
    "metal_piece": ("metal_piece_4",),
}


def summarize_verdict(
    item_verdicts: Mapping[str, InspectionVerdict],
) -> InspectionVerdict:
    """Aggregate item verdicts; empty check sets explicitly evaluate to FAIL."""
    if not item_verdicts:
        return InspectionVerdict.FAIL
    if all(verdict is InspectionVerdict.PASS for verdict in item_verdicts.values()):
        return InspectionVerdict.PASS
    return InspectionVerdict.FAIL


@dataclass(frozen=True)
class ProductJudgement:
    """Structured dc-fuse judgement result with overall and per-item verdicts."""

    verdict: InspectionVerdict
    item_verdicts: dict[str, InspectionVerdict]
    detections_by_class: dict[str, list[Detection]]


@dataclass(frozen=True)
class ProductRule:
    """Expected component counts and absence checks for one dc-fuse product type."""

    ways: int = 5
    detect_metal_piece: bool = True
    crossbeam_screw_count: int = 0
    detect_nut: bool = False
    detect_screw: bool = True
    detect_small_screw: bool = False
    metal_piece_counts: frozenset[int] = frozenset({4})

    def evaluate(
        self,
        detections_by_class: Mapping[str, Sequence[Detection]],
    ) -> dict[str, InspectionVerdict]:
        results: dict[str, InspectionVerdict] = {}
        if self.detect_screw:
            results["screw"] = (
                InspectionVerdict.PASS
                if len(detections_by_class.get("screw_1", ())) == self.ways * 2
                and not detections_by_class.get("no_screw_1")
                else InspectionVerdict.FAIL
            )
        if self.detect_nut:
            results["nut"] = (
                InspectionVerdict.PASS
                if len(detections_by_class.get("nut_2", ())) == self.ways * 2
                and not detections_by_class.get("no_nut2")
                else InspectionVerdict.FAIL
            )
        if self.detect_metal_piece:
            results["metal_piece"] = (
                InspectionVerdict.PASS
                if len(detections_by_class.get("metal_piece_4", ()))
                in self.metal_piece_counts
                else InspectionVerdict.FAIL
            )
        results["brass_plate"] = (
            InspectionVerdict.PASS
            if len(detections_by_class.get("brass_plate_6", ())) == self.ways
            else InspectionVerdict.FAIL
        )
        if self.detect_small_screw:
            results["small_screw"] = (
                InspectionVerdict.PASS
                if len(detections_by_class.get("small_screw_8", ())) == self.ways
                and not detections_by_class.get("no_small_screw_8")
                else InspectionVerdict.FAIL
            )
        if self.crossbeam_screw_count:
            results["crossbeam_screw"] = (
                InspectionVerdict.PASS
                if len(detections_by_class.get("crossbeam_screw", ()))
                == self.crossbeam_screw_count
                and not detections_by_class.get("no_crossbeam_screw")
                else InspectionVerdict.FAIL
            )
        return results


SUPPORTED_PRODUCT_RULES: dict[str, ProductRule] = {
    "五路有熔丝盒有磁环": ProductRule(
        ways=5,
        detect_small_screw=True,
        crossbeam_screw_count=4,
    ),
    "五路有熔丝盒无磁环": ProductRule(
        ways=5,
        detect_nut=True,
    ),
    "六路无熔丝盒无磁环": ProductRule(
        ways=6,
        detect_screw=False,
        detect_nut=True,
    ),
    "六路有熔丝盒无磁环": ProductRule(
        ways=6,
        detect_nut=True,
    ),
    "七路无熔丝盒无磁环": ProductRule(
        ways=7,
        detect_screw=False,
        detect_nut=True,
    ),
    "七路有熔丝盒无磁环": ProductRule(
        ways=7,
        detect_nut=True,
        metal_piece_counts=frozenset({2}),
    ),
    "双层五路有熔丝盒无磁环": ProductRule(
        ways=5,
        crossbeam_screw_count=2,
        metal_piece_counts=frozenset({6}),
    ),
    "双层六路无熔丝盒无磁环": ProductRule(
        ways=6,
        crossbeam_screw_count=2,
        metal_piece_counts=frozenset({6}),
    ),
    "双层六路有熔丝盒无磁环": ProductRule(
        ways=6,
        crossbeam_screw_count=2,
        metal_piece_counts=frozenset({6}),
    ),
    "双层七路无熔丝盒无磁环": ProductRule(
        ways=7,
        crossbeam_screw_count=2,
        metal_piece_counts=frozenset({4, 6}),
    ),
    "双层七路有熔丝盒无磁环": ProductRule(
        ways=7,
        crossbeam_screw_count=2,
        metal_piece_counts=frozenset({4, 6}),
    ),
}


def filter_class_confidence(
    result: DetectionResult,
    config: DcFuseConfig,
) -> DetectionResult:
    """Apply dc-fuse per-class confidence thresholds without geometric checks."""
    per_class = config.class_conf_thresholds.model_dump()
    kept = [
        det
        for det in result.detections
        if det.score > per_class.get(det.class_name, config.conf_threshold)
    ]
    return DetectionResult(
        detections=kept,
        source_image=result.source_image,
    )


def filter_detections(
    result: DetectionResult,
    config: DcFuseConfig,
    image_height: int | None = None,
) -> DetectionResult:
    """Apply dc-fuse per-class confidence and geometric exclusion filters."""
    if image_height is None and result.source_image is not None:
        image_height = int(result.source_image.shape[0])
    if image_height is not None and image_height <= 0:
        raise ValueError("image_height must be positive")

    conf_filtered = filter_class_confidence(result, config)
    kept: list[Detection] = []
    for det in conf_filtered.detections:
        x1, y1, x2, y2 = region_box(det.region)
        if (
            det.class_name == "crossbeam_screw"
            and image_height is not None
            and y2 <= image_height * config.crossbeam_top_exclusion_ratio
        ):
            continue
        if det.class_name == "brass_plate_6":
            height = y2 - y1
            if height <= 0 or (x2 - x1) / height > config.copper_max_aspect_ratio:
                continue
        kept.append(det)

    return DetectionResult(
        detections=kept,
        source_image=result.source_image,
    )


def _group_detections(detections: Sequence[Detection]) -> dict[str, list[Detection]]:
    grouped: dict[str, list[Detection]] = defaultdict(list)
    for det in detections:
        grouped[det.class_name].append(det)
    return dict(grouped)


def judge_product(
    product_type: str,
    detections: Sequence[Detection],
) -> ProductJudgement:
    """Evaluate all required inspection checks for a registered dc-fuse product type."""
    rule = SUPPORTED_PRODUCT_RULES.get(product_type)
    if rule is None:
        raise ProductNotRegisteredError(
            f"产品型号 '{product_type}' 未在 dc_fuse SUPPORTED_PRODUCT_RULES 中注册",
            product_type=product_type,
            scenario="dc_fuse",
        )
    grouped = _group_detections(detections)
    item_verdicts = rule.evaluate(grouped)
    return ProductJudgement(
        verdict=summarize_verdict(item_verdicts),
        item_verdicts=item_verdicts,
        detections_by_class=grouped,
    )
