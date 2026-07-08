# 网页演示指南

网页演示由两部分组成：

- 后端：FastAPI，负责模型发现、图片检测、视频检测、ZIP 批量检测和历史记录。
- 前端：Vue + Vite，负责上传文件、展示检测结果和查看统计信息。

## 1. 准备模型

把训练好的模型放到 `models/`：

```text
models/water_trash_yolo11n_best.pt
models/water_trash_yolo11s_best.pt
models/water_trash_yolo11s_hard_best.pt
```

文件名不是强制要求，但使用上面的名字时，前端会显示更友好的模型名称。

## 2. 启动后端

```powershell
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m backend.app.main
```

确认接口正常：

```text
http://127.0.0.1:8000/docs
```

## 3. 启动前端

新开一个 PowerShell：

```powershell
cd frontend
npm.cmd ci
npm.cmd run dev
```

打开：

```text
http://127.0.0.1:5173
```

## 4. 图片检测

1. 进入“检测”页面。
2. 选择模型，或保持自动选择。
3. 调整置信度和 NMS IoU。
4. 上传一张水面图像。
5. 查看结果图、类别、置信度和坐标。

## 5. 视频检测

上传短视频时，后端会按帧间隔进行检测。新手演示建议用短视频，避免等待太久。

## 6. ZIP 批量检测

ZIP 压缩包可以包含多张图片，适合课堂或答辩演示批量检测：

```text
demo_images.zip
  image_001.jpg
  image_002.jpg
  folder/image_003.png
```

检测完成后可以下载结果 ZIP。

## 7. 结果和缓存位置

运行时文件会保存在：

```text
backend/uploads/
backend/outputs/
backend/data/app.db
```

这些文件只是本地运行记录，不会提交到 GitHub。需要重新演示时，可以关闭服务后清理这些目录。
