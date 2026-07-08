# 海洋垃圾目标检测入门项目

这是一个面向目标检测新手的 YOLO11 水面/海洋垃圾检测学习项目。项目把入门需要的几个环节放在一起：公开数据集整理、YOLO 格式转换、模型训练、模型导出、FastAPI 后端推理、Vue 网页演示。

> 本仓库不包含数据集原图、训练输出和模型权重。请根据文档下载公开数据集，或把自己训练好的 `.pt` / `.onnx` / `.engine` 模型放到 `models/` 目录。

## 你可以学到什么

- 目标检测数据集如何整理成 YOLO 格式。
- 如何用 Ultralytics YOLO11 训练水面垃圾检测模型。
- 如何把训练好的模型接到后端接口中。
- 如何用网页上传图片、视频或 ZIP 压缩包并查看检测结果。

## 快速开始

以下命令默认在项目根目录运行，适合 Windows + PowerShell。

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python scripts/prepare_dataset.py init
```

启动后端：

```powershell
python -m backend.app.main
```

打开后端接口文档：

```text
http://127.0.0.1:8000/docs
```

新开一个 PowerShell 启动前端：

```powershell
cd frontend
npm.cmd ci
npm.cmd run dev
```

打开网页：

```text
http://127.0.0.1:5173
```

如果 `models/` 目录没有模型，网页仍可启动，但上传检测时不会产生真实检测框。训练模型或手动放入模型后再检测。

## 项目结构

```text
backend/app/          FastAPI 后端、数据库模型、检测接口
frontend/src/         Vue + Element Plus 前端页面
configs/              数据集来源和训练参数配置
scripts/              数据准备、校验、训练、导出脚本
dataset/raw/          原始公开数据集放这里，不提交到 GitHub
dataset/filtered/     转换后的单来源 YOLO 数据
dataset/yolo/         最终训练集、验证集、测试集
models/               放训练好的模型权重，不提交到 GitHub
docs/                 新手运行、数据、训练和网页演示说明
```

## 推荐学习路线

1. 先看 [运行手册](docs/RUNBOOK.md)，把后端和前端跑起来。
2. 再看 [数据集准备指南](docs/DATASETS.md)，了解公开数据集放在哪里、怎么转换。
3. 按 [训练指南](docs/TRAINING.md) 训练一个轻量模型。
4. 把训练得到的 `best.pt` 复制到 `models/`，再看 [网页演示指南](docs/WEB_DEMO.md) 做推理展示。

## 公开数据集来源

本项目的配置文件记录了常见水面垃圾和漂浮物公开数据源：

- HAIDA / marine trash aerial dataset: https://github.com/LiaoSteve/Trash-dataset-and-object-detection
- River Floating Debris Dataset: https://figshare.com/articles/dataset/__zip/24123666
- IWHR_AI_Lable_Floater_V1: https://figshare.com/articles/dataset/IWHR_AI_Lable_Floater_V1_An_annotated_Dataset_and_Benchmark_for_Detecting_Floating_Debris_in_Inland_Waters/27376851
- AFO aerial dataset of floating objects: https://www.kaggle.com/datasets/jangsienicajzkowy/afo-aerial-dataset-of-floating-objects
- FloW_IMG floating bottle dataset: https://mp.weixin.qq.com/s/g8pd2tP0PRmrGcVfT-eD9Q

下载、使用和再分发数据前，请先阅读各数据集原始页面的许可或使用说明。

## 关于模型权重

仓库故意不提交 `.pt`、`.onnx`、`.engine` 等模型文件，原因是：

- GitHub 普通仓库不适合放较大的训练产物。
- 权重来源和数据许可需要由使用者自行确认。
- 新手更适合先按流程训练一个小模型，理解完整闭环。

模型文件放置方法见 [models/README.md](models/README.md)。

## 许可说明

本仓库暂未附带开源许可证。学习、引用、二次发布或商用前，请联系仓库所有者确认授权；公开数据集和第三方模型也需要遵守各自来源页面的许可。
