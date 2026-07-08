import shutil
import time
from dataclasses import dataclass
from importlib.util import find_spec
from pathlib import Path
from threading import Lock
from typing import Dict, List, Optional
from uuid import uuid4

from PIL import Image, ImageDraw

from ..config import settings


MODEL_DISPLAY_NAMES = {
    "water_trash_yolo11n_best": "轻量正常场景模型",
    "water_trash_yolo11s_best": "正常场景模型",
    "water_trash_yolo11s_hard_best": "困难场景模型",
}

MODEL_SUFFIX_PRIORITY = {
    ".pt": 0,
    ".onnx": 1,
    ".engine": 2,
}


@dataclass
class PredictionResult:
    output_path: str
    detections: List[Dict[str, float]]
    elapsed_ms: float
    model_name: str
    message: str = ""


class DetectorManager:
    def __init__(self) -> None:
        self._model = None
        self._model_path: Optional[Path] = None
        self._lock = Lock()

    def discover_models(self) -> List[Dict[str, str]]:
        settings.model_dir.mkdir(parents=True, exist_ok=True)
        model_by_name: Dict[str, Path] = {}
        for path in sorted(settings.model_dir.glob("*")):
            if not self._is_detectable_model(path):
                continue
            existing = model_by_name.get(path.stem)
            if existing is None or self._model_priority(path) < self._model_priority(existing):
                model_by_name[path.stem] = path

        models = []
        for path in sorted(model_by_name.values(), key=lambda item: item.stem):
            models.append(
                {
                    "name": self._display_model_name(path),
                    "path": str(path),
                    "type": path.suffix.lower().lstrip("."),
                    "raw_name": path.stem,
                }
            )
        return models

    def _resolve_model_path(self, model_path: Optional[str]) -> Optional[Path]:
        if model_path:
            path = Path(model_path)
            if self._is_detectable_model(path):
                return path
        discovered = self.discover_models()
        if not discovered:
            return None
        return Path(discovered[0]["path"])

    def _is_detectable_model(self, path: Path) -> bool:
        if not path.is_file():
            return False

        suffix = path.suffix.lower()
        if suffix == ".pt":
            return True
        if suffix == ".onnx":
            return find_spec("onnxruntime") is not None
        if suffix == ".engine":
            return find_spec("tensorrt") is not None
        return False

    def _model_priority(self, path: Path) -> int:
        return MODEL_SUFFIX_PRIORITY.get(path.suffix.lower(), 99)

    def _display_model_name(self, path: Path) -> str:
        return MODEL_DISPLAY_NAMES.get(path.stem, path.stem)

    def _load(self, model_path: Path):
        try:
            from ultralytics import YOLO
        except Exception as exc:  # pragma: no cover - depends on optional runtime
            raise RuntimeError(
                "Ultralytics is not installed or cannot be imported. Install requirements.txt first."
            ) from exc

        with self._lock:
            if self._model is None or self._model_path != model_path:
                self._model = YOLO(str(model_path))
                self._model_path = model_path
        return self._model

    def predict_image(
        self,
        image_path: Path,
        output_dir: Path,
        model_path: Optional[str] = None,
        conf: float = 0.25,
        iou: float = 0.45,
        output_path: Optional[Path] = None,
    ) -> PredictionResult:
        started = time.perf_counter()
        resolved = self._resolve_model_path(model_path)
        output_dir.mkdir(parents=True, exist_ok=True)
        output_path = output_path or output_dir / f"{uuid4().hex}_detected{image_path.suffix.lower()}"
        output_path.parent.mkdir(parents=True, exist_ok=True)

        if resolved is None:
            shutil.copyfile(image_path, output_path)
            elapsed = (time.perf_counter() - started) * 1000
            return PredictionResult(
                output_path=str(output_path),
                detections=[],
                elapsed_ms=elapsed,
                model_name="none",
                message="No model found in models/. Upload or register a trained YOLO model.",
            )

        model = self._load(resolved)
        results = model.predict(source=str(image_path), conf=conf, iou=iou, verbose=False)
        result = results[0]
        detections = self._extract_detections(result)
        self._save_annotated_image(result, image_path, output_path, detections)
        elapsed = (time.perf_counter() - started) * 1000
        return PredictionResult(
            output_path=str(output_path),
            detections=detections,
            elapsed_ms=elapsed,
            model_name=self._display_model_name(resolved),
        )

    def predict_video(
        self,
        video_path: Path,
        output_dir: Path,
        model_path: Optional[str] = None,
        conf: float = 0.25,
        iou: float = 0.45,
        frame_stride: int = 5,
    ) -> PredictionResult:
        started = time.perf_counter()
        resolved = self._resolve_model_path(model_path)
        output_dir.mkdir(parents=True, exist_ok=True)

        if resolved is None:
            elapsed = (time.perf_counter() - started) * 1000
            return PredictionResult(
                output_path="",
                detections=[],
                elapsed_ms=elapsed,
                model_name="none",
                message="No model found in models/. Video was saved but not inferred.",
            )

        try:
            import cv2
        except Exception as exc:  # pragma: no cover - depends on optional runtime
            raise RuntimeError("opencv-python is required for video inference.") from exc

        model = self._load(resolved)
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise RuntimeError("Cannot open uploaded video.")

        fps = cap.get(cv2.CAP_PROP_FPS) or 25
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        output_path = output_dir / f"{uuid4().hex}_detected.mp4"
        writer = cv2.VideoWriter(
            str(output_path),
            cv2.VideoWriter_fourcc(*"mp4v"),
            fps,
            (width, height),
        )
        detections: List[Dict[str, float]] = []
        frame_index = 0
        last_annotated = None

        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if frame_index % max(frame_stride, 1) == 0:
                results = model.predict(source=frame, conf=conf, iou=iou, verbose=False)
                result = results[0]
                frame_detections = self._extract_detections(result, frame_index=frame_index)
                detections.extend(frame_detections)
                last_annotated = result.plot()
                writer.write(last_annotated)
            elif last_annotated is not None:
                writer.write(frame)
            else:
                writer.write(frame)
            frame_index += 1

        cap.release()
        writer.release()
        elapsed = (time.perf_counter() - started) * 1000
        return PredictionResult(
            output_path=str(output_path),
            detections=detections,
            elapsed_ms=elapsed,
            model_name=self._display_model_name(resolved),
        )

    def _extract_detections(self, result, frame_index: int = 0) -> List[Dict[str, float]]:
        detections: List[Dict[str, float]] = []
        names = getattr(result, "names", {}) or {}
        boxes = getattr(result, "boxes", None)
        if boxes is None:
            return detections

        for box in boxes:
            cls_id = int(box.cls[0].item())
            class_name = str(names.get(cls_id, settings.class_names[cls_id] if cls_id < len(settings.class_names) else cls_id))
            xyxy = box.xyxy[0].tolist()
            detections.append(
                {
                    "class_id": cls_id,
                    "class_name": class_name,
                    "confidence": float(box.conf[0].item()),
                    "x1": float(xyxy[0]),
                    "y1": float(xyxy[1]),
                    "x2": float(xyxy[2]),
                    "y2": float(xyxy[3]),
                    "frame_index": frame_index,
                }
            )
        return detections

    def _save_annotated_image(
        self,
        result,
        original_path: Path,
        output_path: Path,
        detections: List[Dict[str, float]],
    ) -> None:
        try:
            import cv2

            annotated = result.plot()
            cv2.imwrite(str(output_path), annotated)
            return
        except Exception:
            pass

        image = Image.open(original_path).convert("RGB")
        draw = ImageDraw.Draw(image)
        colors = {"trash": "#e04f5f", "non_trash_float": "#2f80ed"}
        for det in detections:
            color = colors.get(str(det["class_name"]), "#f5a524")
            draw.rectangle([det["x1"], det["y1"], det["x2"], det["y2"]], outline=color, width=3)
            label = f'{det["class_name"]} {det["confidence"]:.2f}'
            draw.text((det["x1"], max(det["y1"] - 14, 0)), label, fill=color)
        image.save(output_path)


detector_manager = DetectorManager()
