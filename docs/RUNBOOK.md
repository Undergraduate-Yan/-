# 运行手册

本手册帮助你先把项目跑起来。第一次学习时，可以先不训练模型，确认后端和前端都能启动；随后再按训练指南放入模型做真实检测。

## 1. 检查环境

推荐环境：

- Windows 10/11
- Python 3.11
- Node.js 18 或更高版本
- 可选：NVIDIA GPU，用于训练加速

```powershell
py -3.11 --version
node --version
npm.cmd --version
```

如果要训练模型，再检查 GPU：

```powershell
nvidia-smi
```

## 2. 创建 Python 虚拟环境

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

如果 PowerShell 提示不能运行脚本，可以在当前窗口临时放开执行策略：

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

## 3. 安装依赖

只运行网页演示和后端：

```powershell
pip install -r requirements-backend.txt
```

希望后端也能直接加载 YOLO 模型推理：

```powershell
pip install -r requirements.txt
```

## 4. 初始化数据目录

```powershell
python scripts/prepare_dataset.py init
```

初始化后会生成这些本地目录：

```text
dataset/raw
dataset/filtered
dataset/yolo
dataset/splits
```

这些目录用于放本地数据，不会提交到 GitHub。

## 5. 启动后端

```powershell
python -m backend.app.main
```

浏览器打开：

```text
http://127.0.0.1:8000/docs
```

健康检查：

```powershell
Invoke-WebRequest -Uri http://127.0.0.1:8000/api/health -UseBasicParsing
```

## 6. 启动前端

新开一个 PowerShell：

```powershell
cd frontend
npm.cmd ci
npm.cmd run dev
```

浏览器打开：

```text
http://127.0.0.1:5173
```

## 7. 常见问题

- `API 离线`：先确认后端窗口还在运行，再刷新前端页面。
- `models 目录暂无模型`：把训练好的 `.pt` 或 `.onnx` 放到 `models/`。
- `cuda: False`：通常是 PyTorch 装成 CPU 版本，需要安装匹配 CUDA 的 PyTorch。
- `CUDA out of memory`：降低 `configs/training_8gb.yaml` 中对应 profile 的 `batch`。
- 前端依赖安装慢：可以换 npm 镜像源，或多等一会儿，首次安装会下载较多包。
