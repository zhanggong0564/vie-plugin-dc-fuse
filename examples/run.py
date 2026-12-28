"""dc_fuse 插件用法示例。

运行（从仓库根目录）：
    python plugins/vie-plugin-dc-fuse/examples/run.py <图片路径> [产品型号] [输出路径]

前置：已安装插件，且 ./weights/dc_fuse/best_v3_0_ov400.onnx 就位。
"""
import os
import sys
import json

import cv2
import numpy as np

# 让示例在任意 cwd 下都能 import 框架与插件，并定位仓库根下的 weights/
PLUGIN_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))
for _p in (REPO_ROOT, PLUGIN_ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import vie_plugin_dc_fuse.plugin  # noqa: E402,F401  触发 ScenarioRegistry 注册
from services.scenario_registry import scenario_registry  # noqa: E402
from schemas.data_base import InputParamsBusiness  # noqa: E402


def main():
    image_path = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else "test.jpg")
    product_model = sys.argv[2] if len(sys.argv) > 2 else "五路有熔丝盒无磁环"
    save_path = os.path.abspath(sys.argv[3] if len(sys.argv) > 3 else "dc_fuse_result.jpg")
    image = cv2.imread(image_path)
    if image is None:
        raise SystemExit(f"无法读取图片: {image_path}")
    h, w = image.shape[:2]

    os.chdir(REPO_ROOT)
    detector = scenario_registry.create("dc_fuse")
    try:
        result = detector.detect(InputParamsBusiness(image=image, product_type=product_model))
        out = result.to_dict()
        print(json.dumps(out, ensure_ascii=False, indent=2))

        # 在原图上绘制归一化检测框；黄色表示判定项不通过。
        for item in out.get("detailList", []):
            coord = item.get("coordinate", [])
            if len(coord) != 8:
                continue
            pts = np.array([[int(coord[i] * w), int(coord[i + 1] * h)] for i in range(0, 8, 2)], np.int32)
            color = (0, 255, 0) if item.get("status") == "true" else (0, 255, 255)
            cv2.polylines(image, [pts], True, color, 4)
            label = f"{item.get('scene', '')} {item.get('accuracy', 0):.2f}"
            cv2.putText(image, label, (int(pts[0][0]), max(24, int(pts[0][1]) - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.75, color, 2, cv2.LINE_AA)
        output_dir = os.path.dirname(os.path.abspath(save_path))
        os.makedirs(output_dir, exist_ok=True)
        if not cv2.imwrite(save_path, image):
            raise OSError(f"无法保存可视化图片: {save_path}")
        print(f"可视化结果已保存: {save_path}")
    finally:
        detector.close()


if __name__ == "__main__":
    main()
