# vie-plugin-dc-fuse

直流熔丝装配检测插件。插件通过 `vie.plugins` entry point 注册到 VIE
`ScenarioRegistry`，检测模型由框架 runner factory 创建并随服务关闭释放。

## API

- 路径：`POST /api/v1/dcfuse_detect`
- 表单字段：`file` 为图片，`json_data` 为 JSON 字符串
- 关键参数：优先使用 `AICameraModel` 中 `AIParameterName`
  为“产品类型”的 `AIParameterValue`；兼容旧请求的
  `modelParams.product_model`
- 支持型号以 `business_logic.py` 的 `SUPPORTED_TYPES` 为准

`json_data` 示例：

```json
{
  "product": "直流熔丝",
  "type": "material-no",
  "modelParams": {
    "guide_line": [],
    "example_images": []
  },
  "AICameraModel": [{
    "Id": "registration-id",
    "Version": 1,
    "ModelFile": null,
    "AIParameterName": "产品类型",
    "AIParameterValue": "五路有熔丝盒无磁环"
  }]
}
```

## 模型与配置

全部11个型号使用 `./weights/dc_fuse/best_v3_0_ov400.onnx`（10类，1280输入），
固定使用2×2切图推理，不加载旧整图或12类模型。权重由服务的权重目录交付，
不随插件仓库提交。模型缺失时返回执行错误。

| 环境变量 | 默认值 |
| --- | --- |
| `DC_FUSE_MODEL_PATH` | `./weights/dc_fuse/best_v3_0_ov400.onnx` |
| `DC_FUSE_CONF_THRESHOLD` | `0.4`（未单独配置类别的基础阈值） |
| `DC_FUSE_TILE_OVERLAP` | `400` |
| `DC_FUSE_COPPER_MAX_ASPECT_RATIO` | `1.0` |
| `DC_FUSE_CROSSBEAM_TOP_EXCLUSION_RATIO` | `0.10` |

分类阈值通过 `DC_FUSE_CLASS_CONF_THRESHOLDS` JSON 或
`DC_FUSE_CLASS_CONF_THRESHOLDS__<类别名>` 覆盖。默认大螺钉和铜排为0.75，
小螺钉为0.70，金属件为0.50，横梁螺钉为0.55；螺母和 `no_*` 缺件标签
使用基础阈值0.4。配置加载时校验路径、阈值、重叠和比例，未知类别报错。

## 安装与运行

在框架仓库根目录安装插件并运行示例：

```bash
conda run -n mobile_vision pip install -e plugins/vie-plugin-dc-fuse --no-deps
conda run -n mobile_vision python plugins/vie-plugin-dc-fuse/examples/run.py \
  /path/to/image.jpg 五路有熔丝盒无磁环
```

服务安装插件后会自动发现 entry point，无需在框架中增加场景映射。

## 测试

在本插件目录执行：

```bash
conda run -n mobile_vision env PYTHONPATH=../..:. python -m pytest tests/ -v
```

变更记录见 [CHANGELOG.md](CHANGELOG.md)。

## 切图与业务判定

检测前按原图进行2×2切图，每个切块做1280输入的预处理；相邻切块重叠400像素。
每块推理后，按原始最高类别做置信度筛选、NMS、坐标回映和同类去重。
同类框只要有正面积交集，就保留面积×置信度较高的原始框；不同类别和缺件标签
互不去重。之后过滤宽÷高大于1.0的铜排框，以及下边缘落在原图顶部10%内的
`crossbeam_screw` 框。置信度须严格高于相应阈值。

五路有熔丝盒有磁环要求合并横梁螺钉恰好4颗；5个双层型号各要求2颗；
其余5个型号不检查横梁数量。需要检查横梁的型号若出现
`no_crossbeam_screw`，仍判不通过。横梁只使用合并类别，不区分上下。

新权重 SHA256：`0781f4250254dc31efe88e899714b8c125e5f7d8fffeda00fe3b384079e512e8`。
171张用户确认OK的样本经正式API重跑，165张通过、6张横梁少检，
横梁及金属件多检均为0。用户说明少检主要受遮挡或拍照不全影响；
业务仍按缺件规则判不通过。真实缺陷召回及双层型号实拍效果尚未验证。
