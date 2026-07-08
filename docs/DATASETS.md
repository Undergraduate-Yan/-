# 数据集准备指南

目标检测训练需要图片和标注。本项目最终使用 YOLO 格式：

```text
dataset/yolo/water_trash/
  images/train/
  images/val/
  images/test/
  labels/train/
  labels/val/
  labels/test/
  data.yaml
```

每张图片对应一个同名 `.txt` 标注文件，每一行表示一个框：

```text
类别ID x中心 y中心 宽 高
```

坐标都是 0 到 1 之间的归一化值。

## 1. 初始化目录

```powershell
python scripts/prepare_dataset.py init
```

建议把下载的数据按来源放到 `dataset/raw/` 下，例如：

```text
dataset/raw/haida/
dataset/raw/river_floating_debris/
dataset/raw/iwhr_floater/
dataset/raw/afo/
dataset/raw/flow_img/
```

## 2. 类别设计

本项目默认两个类别：

```text
0: trash
1: non_trash_float
```

- `trash`：塑料瓶、袋子、泡沫、杯子、漂浮垃圾等。
- `non_trash_float`：船、人、浮标、冲浪板等水面非垃圾漂浮物。

类别映射写在 `configs/datasets.yaml`，你可以根据自己的数据集名称补充别名。

## 3. 转换 COCO 标注

```powershell
python scripts/prepare_dataset.py convert-coco `
  --images dataset/raw/haida/images `
  --annotations dataset/raw/haida/annotations.json `
  --out dataset/filtered/haida `
  --source-name haida
```

如果来源里所有框都想强制当作垃圾：

```powershell
python scripts/prepare_dataset.py convert-coco `
  --images dataset/raw/haida/images `
  --annotations dataset/raw/haida/annotations.json `
  --out dataset/filtered/haida `
  --source-name haida `
  --default-class trash
```

## 4. 转换 VOC XML 标注

```powershell
python scripts/prepare_dataset.py convert-voc `
  --images dataset/raw/river_floating_debris/images `
  --annotations dataset/raw/river_floating_debris/Annotations `
  --out dataset/filtered/river_floating_debris `
  --source-name river_floating_debris `
  --default-class trash
```

## 5. 整理已有 YOLO 标注

```powershell
python scripts/prepare_dataset.py convert-yolo `
  --images dataset/raw/iwhr_floater/images `
  --labels dataset/raw/iwhr_floater/labels `
  --out dataset/filtered/iwhr_floater `
  --source-name iwhr_floater `
  --all-as trash
```

## 6. 可选图片切片

航拍图里目标很小时，可以把大图切成小块：

```powershell
python scripts/tile_yolo_dataset.py `
  --input-yolo dataset/filtered/merged `
  --out dataset/filtered/merged_tiles `
  --tile-size 1024 `
  --overlap 0.2 `
  --min-visibility 0.25 `
  --keep-empty `
  --clean
```

## 7. 划分训练集

```powershell
python scripts/prepare_dataset.py split `
  --input-yolo dataset/filtered/merged `
  --out dataset/yolo/water_trash `
  --train 0.7 --val 0.2 --test 0.1 `
  --clean
```

如果使用切片数据，把 `--input-yolo` 改成：

```text
dataset/filtered/merged_tiles
```

## 8. 校验数据

训练前先检查标签是否合法：

```powershell
python scripts/validate_dataset.py `
  --data dataset/yolo/water_trash/data.yaml `
  --hash-duplicates
```

如果校验失败，先修正图片缺失、标签越界、空目录等问题，再开始训练。
