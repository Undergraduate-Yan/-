# 模型文件说明

请把训练好的模型文件放在这个目录。

支持的常见格式：

```text
.pt       Ultralytics / PyTorch 权重，推荐新手使用
.onnx     ONNX 导出模型，需要安装 onnxruntime
.engine   TensorRT 引擎，需要本机 TensorRT 环境
```

推荐文件名：

```text
water_trash_yolo11n_best.pt
water_trash_yolo11s_best.pt
water_trash_yolo11s_hard_best.pt
```

后端启动后会自动扫描 `models/`。如果目录为空，网页可以打开，但检测接口会提示没有可用模型。

本仓库不提交模型权重。你可以按 `docs/TRAINING.md` 自己训练，也可以把已经确认许可的模型手动复制到这里。
