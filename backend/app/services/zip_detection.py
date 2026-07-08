import shutil
import time
import zipfile
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from threading import Lock
from typing import Dict, List, Optional
from uuid import uuid4

from PIL import Image

from ..config import settings
from .storage import to_media_path
from .detector import detector_manager


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


@dataclass
class ZipPreviewItem:
    name: str
    status: str = "queued"
    source_url: Optional[str] = None
    result_url: Optional[str] = None


@dataclass
class ZipDetectionTask:
    task_id: str
    status: str = "queued"
    pause_requested: bool = False
    paused: bool = False
    playback_speed: float = 1.0
    processed_images: int = 0
    total_images: int = 0
    skipped_files: List[str] = field(default_factory=list)
    current_image: Optional[str] = None
    preview_items: List[ZipPreviewItem] = field(default_factory=list)
    download_url: Optional[str] = None
    message: str = ""
    result_zip_path: str = ""


class ZipDetectionManager:
    def __init__(self) -> None:
        self._tasks: Dict[str, ZipDetectionTask] = {}
        self._lock = Lock()

    def create_task(self, playback_speed: float = 1.0) -> ZipDetectionTask:
        task = ZipDetectionTask(task_id=uuid4().hex, playback_speed=self._clamp_playback_speed(playback_speed))
        with self._lock:
            self._tasks[task.task_id] = task
        return task

    def _snapshot_task(self, task: ZipDetectionTask) -> ZipDetectionTask:
        return ZipDetectionTask(
            task_id=task.task_id,
            status=task.status,
            pause_requested=task.pause_requested,
            paused=task.paused,
            playback_speed=task.playback_speed,
            processed_images=task.processed_images,
            total_images=task.total_images,
            skipped_files=list(task.skipped_files),
            current_image=task.current_image,
            preview_items=[
                ZipPreviewItem(
                    name=item.name,
                    status=item.status,
                    source_url=item.source_url,
                    result_url=item.result_url,
                )
                for item in task.preview_items
            ],
            download_url=task.download_url,
            message=task.message,
            result_zip_path=task.result_zip_path,
        )

    def get_status(self, task_id: str) -> Optional[ZipDetectionTask]:
        with self._lock:
            task = self._tasks.get(task_id)
            if task is None:
                return None
            return self._snapshot_task(task)

    def result_zip_path(self, task_id: str) -> Optional[Path]:
        task = self.get_status(task_id)
        if task is None or not task.result_zip_path:
            return None
        return Path(task.result_zip_path)

    def request_pause(self, task_id: str) -> Optional[ZipDetectionTask]:
        with self._lock:
            task = self._tasks.get(task_id)
            if task is None:
                return None
            if task.status in {"completed", "failed"}:
                return self._snapshot_task(task)
            task.pause_requested = True
            task.message = "检测将在当前图片完成后暂停"
        return self.get_status(task_id)

    def resume(self, task_id: str) -> Optional[ZipDetectionTask]:
        with self._lock:
            task = self._tasks.get(task_id)
            if task is None:
                return None
            if task.status not in {"completed", "failed"}:
                task.pause_requested = False
                task.paused = False
                task.message = "正在检测图片"
        return self.get_status(task_id)

    def update_playback_speed(self, task_id: str, playback_speed: float) -> Optional[ZipDetectionTask]:
        with self._lock:
            task = self._tasks.get(task_id)
            if task is None:
                return None
            task.playback_speed = self._clamp_playback_speed(playback_speed)
        return self.get_status(task_id)

    def run_task(
        self,
        task_id: str,
        zip_path: Path,
        model_path: Optional[str],
        conf: float,
        iou: float,
    ) -> None:
        work_dir = settings.zip_job_dir / task_id
        extract_dir = work_dir / "source"
        result_dir = work_dir / "detected"
        result_zip = work_dir / f"{task_id}_detected.zip"

        self._update(task_id, status="running", message="正在解析压缩包")
        try:
            extract_dir.mkdir(parents=True, exist_ok=True)
            result_dir.mkdir(parents=True, exist_ok=True)
            image_paths = self._extract_valid_images(task_id, zip_path, extract_dir)
            self._update(
                task_id,
                total_images=len(image_paths),
                preview_items=[
                    ZipPreviewItem(
                        name=relative_path.as_posix(),
                        source_url=to_media_path(str(image_path)),
                    )
                    for image_path, relative_path in image_paths
                ],
                message="正在检测图片",
            )

            if not image_paths:
                self._update(
                    task_id,
                    status="failed",
                    message="压缩包中没有可检测的图片",
                    pause_requested=False,
                    paused=False,
                )
                return

            for image_path, relative_path in image_paths:
                self._wait_if_paused(task_id)
                image_started = time.perf_counter()
                output_relative = self._detected_relative_path(relative_path)
                output_path = result_dir / output_relative
                image_name = relative_path.as_posix()
                self._mark_preview_item(task_id, image_name, status="running")
                self._update(task_id, current_image=image_name, paused=False, message="正在检测图片")
                detector_manager.predict_image(
                    image_path=image_path,
                    output_dir=output_path.parent,
                    model_path=model_path,
                    conf=conf,
                    iou=iou,
                    output_path=output_path,
                )
                elapsed_before_result = time.perf_counter() - image_started
                result_ready_seconds = max(elapsed_before_result, 0.2)
                self._wait_for_playback_speed(task_id, image_started, result_ready_seconds)
                self._mark_preview_item(
                    task_id,
                    image_name,
                    status="completed",
                    result_url=to_media_path(str(output_path)),
                )
                self._increment_processed(task_id)
                self._wait_if_paused(task_id)
                self._wait_for_playback_speed(task_id, image_started, result_ready_seconds + 0.4)

            self._build_result_zip(result_dir, result_zip)
            self._update(
                task_id,
                status="completed",
                current_image=None,
                download_url=f"/api/detect/zip/{task_id}/download",
                message="压缩包检测完成",
                result_zip_path=str(result_zip),
                pause_requested=False,
                paused=False,
            )
        except zipfile.BadZipFile:
            self._update(task_id, status="failed", message="压缩包格式损坏或不是有效 ZIP", pause_requested=False, paused=False)
        except RuntimeError as exc:
            self._update(task_id, status="failed", message=str(exc), pause_requested=False, paused=False)
        except Exception as exc:  # pragma: no cover - defensive background task guard
            self._update(task_id, status="failed", message=f"压缩包检测失败：{exc}", pause_requested=False, paused=False)

    def _wait_if_paused(self, task_id: str) -> None:
        while True:
            with self._lock:
                task = self._tasks.get(task_id)
                if task is None or task.status in {"completed", "failed"}:
                    return
                if not task.pause_requested:
                    if task.paused:
                        task.paused = False
                    return
                task.paused = True
                task.current_image = None
                task.message = "检测已暂停"
            time.sleep(0.1)

    def _playback_speed(self, task_id: str) -> float:
        with self._lock:
            task = self._tasks.get(task_id)
            if task is None:
                return 1.0
            return self._clamp_playback_speed(task.playback_speed)

    def _wait_for_playback_speed(self, task_id: str, started: float, normal_elapsed_seconds: float) -> None:
        while True:
            speed = self._playback_speed(task_id)
            target_elapsed = normal_elapsed_seconds / speed
            remaining = target_elapsed - (time.perf_counter() - started)
            if remaining <= 0:
                return
            time.sleep(min(0.05, remaining))

    def _clamp_playback_speed(self, playback_speed: float) -> float:
        try:
            speed = float(playback_speed)
        except (TypeError, ValueError):
            speed = 1.0
        return min(1.0, max(0.5, speed))

    def _extract_valid_images(
        self,
        task_id: str,
        zip_path: Path,
        extract_dir: Path,
    ) -> List[tuple[Path, PurePosixPath]]:
        image_paths: List[tuple[Path, PurePosixPath]] = []
        with zipfile.ZipFile(zip_path) as archive:
            if any(info.flag_bits & 0x1 for info in archive.infolist()):
                raise RuntimeError("暂不支持加密 ZIP，请上传未加密压缩包")

            for info in archive.infolist():
                if info.is_dir():
                    continue
                relative_path = self._safe_relative_path(info.filename)
                if relative_path is None or relative_path.suffix.lower() not in IMAGE_SUFFIXES:
                    self._skip_file(task_id, info.filename)
                    continue

                target_path = extract_dir / Path(*relative_path.parts)
                target_path.parent.mkdir(parents=True, exist_ok=True)
                with archive.open(info) as source, target_path.open("wb") as target:
                    shutil.copyfileobj(source, target)

                if not self._is_valid_image(target_path):
                    target_path.unlink(missing_ok=True)
                    self._skip_file(task_id, info.filename)
                    continue

                image_paths.append((target_path, relative_path))
        return image_paths

    def _safe_relative_path(self, filename: str) -> Optional[PurePosixPath]:
        normalized = filename.replace("\\", "/")
        path = PurePosixPath(normalized)
        if path.is_absolute() or any(part in {"", ".", ".."} or ":" in part for part in path.parts):
            return None
        return path

    def _is_valid_image(self, image_path: Path) -> bool:
        try:
            with Image.open(image_path) as image:
                image.verify()
            return True
        except Exception:
            return False

    def _detected_relative_path(self, relative_path: PurePosixPath) -> Path:
        output_name = f"{relative_path.stem}_detected{relative_path.suffix.lower()}"
        if relative_path.parent == PurePosixPath("."):
            return Path(output_name)
        return Path(*relative_path.parent.parts) / output_name

    def _build_result_zip(self, result_dir: Path, result_zip: Path) -> None:
        with zipfile.ZipFile(result_zip, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            for path in sorted(result_dir.rglob("*")):
                if path.is_file():
                    archive.write(path, path.relative_to(result_dir).as_posix())

    def _skip_file(self, task_id: str, filename: str) -> None:
        with self._lock:
            task = self._tasks.get(task_id)
            if task is not None:
                task.skipped_files.append(filename)

    def _increment_processed(self, task_id: str) -> None:
        with self._lock:
            task = self._tasks.get(task_id)
            if task is not None:
                task.processed_images += 1

    def _mark_preview_item(
        self,
        task_id: str,
        name: str,
        status: str,
        result_url: Optional[str] = None,
    ) -> None:
        with self._lock:
            task = self._tasks.get(task_id)
            if task is None:
                return
            for item in task.preview_items:
                if item.name == name:
                    item.status = status
                    if result_url is not None:
                        item.result_url = result_url
                    return

    def _update(self, task_id: str, **changes) -> None:
        with self._lock:
            task = self._tasks.get(task_id)
            if task is None:
                return
            for key, value in changes.items():
                setattr(task, key, value)


zip_detection_manager = ZipDetectionManager()
