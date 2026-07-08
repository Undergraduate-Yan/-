# 训练指南

本项目使用 Ultralytics YOLO11。新手建议先训练 `nano`，能跑通后再尝试 `small`。

## 1. 安装训练依赖

如果有 NVIDIA GPU，先按自己的 CUDA 版本安装 PyTorch。下面是 CUDA 12.1 的常见命令：

```powershell
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
```

再安装训练依赖：

```powershell
pip install -r requirements-training.txt
```

确认 PyTorch 和 CUDA：

```powershell
python -c "import torch; print('torch:', torch.__version__); print('cuda:', torch.cuda.is_available()); print('gpu:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none')"
```

没有 GPU 也可以用 CPU 学流程，但训练会很慢：

```powershell
python scripts/train_yolo.py --profile nano --data dataset/yolo/water_trash/data.yaml --device cpu
```

## 2. 准备训练数据

先完成 [数据集准备指南](DATASETS.md)，确保存在：

```text
dataset/yolo/water_trash/data.yaml
```

并通过校验：

```powershell
python scripts/validate_dataset.py --data dataset/yolo/water_trash/data.yaml --hash-duplicates
```

## 3. 选择训练配置

训练参数在 `configs/training_8gb.yaml`。

常用 profile：

- `nano`：最快，适合第一次跑通流程。
- `small`：主模型，效果通常比 nano 好。
- `small_1280`：更高分辨率，适合小目标，但更吃显存。

## 4. 开始训练

快速基线：

```powershell
python scripts/train_yolo.py --profile nano --data dataset/yolo/water_trash/data.yaml --device 0
```

主模型：

```powershell
python scripts/train_yolo.py --profile small --data dataset/yolo/water_trash/data.yaml --device 0
```

训练输出默认在：

```text
backend/runs/train/
```

## 5. 放置最佳权重

训练完成后，把 `best.pt` 复制到 `models/`：

```powershell
Copy-Item backend\runs\train\water_trash_nano\weights\best.pt models\water_trash_yolo11n_best.pt -Force
```

如果训练的是 `small`：

```powershell
Copy-Item backend\runs\train\water_trash_small\weights\best.pt models\water_trash_yolo11s_best.pt -Force
```

## 6. 导出 ONNX

```powershell
python scripts/export_model.py `
  --weights models/water_trash_yolo11s_best.pt `
  --format onnx `
  --imgsz 1024
```

导出的 ONNX 文件也放在 `models/` 目录时，后端可以自动发现。运行 ONNX 推理还需要安装 `onnxruntime`。

## 7. 训练建议

- 第一次只用少量数据跑通流程，确认目录和标签没有问题。
- 水面反光、波纹、远距离小目标会增加难度，可以单独整理困难样本。
- 不要只看训练集效果，重点看验证集和测试集表现。
- 公开数据集混用时，要统一类别定义，避免一个数据集的船被当垃圾、另一个数据集的船被当非垃圾。
