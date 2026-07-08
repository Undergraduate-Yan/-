from pathlib import Path
from typing import List, Optional

from fastapi import APIRouter, BackgroundTasks, Depends, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from sqlalchemy import desc
from sqlalchemy.orm import Session, selectinload

from .. import models
from ..config import settings
from ..database import get_db
from ..schemas import InferenceJobOut, ZipDetectStartOut, ZipDetectStatusOut, ZipPlaybackSpeedIn, ZipPreviewItemOut
from ..services.detector import detector_manager
from ..services.storage import save_upload
from ..services.zip_detection import zip_detection_manager

router = APIRouter(prefix="/api/detect", tags=["detection"])


def _persist_job(
    db: Session,
    job_type: str,
    source_path: Path,
    result,
) -> models.InferenceJob:
    job = models.InferenceJob(
        job_type=job_type,
        status="completed",
        source_path=str(source_path),
        output_path=result.output_path,
        model_name=result.model_name,
        message=result.message,
        elapsed_ms=result.elapsed_ms,
    )
    db.add(job)
    db.flush()
    for det in result.detections:
        db.add(models.Detection(job_id=job.id, **det))
    db.commit()
    db.refresh(job)
    return job


def _zip_status_out(task) -> ZipDetectStatusOut:
    return ZipDetectStatusOut(
        task_id=task.task_id,
        status=task.status,
        pause_requested=task.pause_requested,
        paused=task.paused,
        playback_speed=task.playback_speed,
        processed_images=task.processed_images,
        total_images=task.total_images,
        skipped_files=task.skipped_files,
        current_image=task.current_image,
        preview_items=[
            ZipPreviewItemOut(
                name=item.name,
                status=item.status,
                source_url=item.source_url,
                result_url=item.result_url,
            )
            for item in task.preview_items
        ],
        download_url=task.download_url,
        message=task.message,
    )


@router.post("/image", response_model=InferenceJobOut)
async def detect_image(
    file: UploadFile = File(...),
    conf: float = Form(0.25),
    iou: float = Form(0.45),
    model_path: Optional[str] = Form(None),
    db: Session = Depends(get_db),
) -> models.InferenceJob:
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Only image uploads are supported.")

    source_path = save_upload(file.file, file.filename or "image.jpg", settings.upload_dir)
    result = detector_manager.predict_image(
        image_path=source_path,
        output_dir=settings.output_dir,
        model_path=model_path,
        conf=conf,
        iou=iou,
    )
    return _persist_job(db, "image", source_path, result)


@router.post("/video", response_model=InferenceJobOut)
async def detect_video(
    file: UploadFile = File(...),
    conf: float = Form(0.25),
    iou: float = Form(0.45),
    frame_stride: int = Form(5),
    model_path: Optional[str] = Form(None),
    db: Session = Depends(get_db),
) -> models.InferenceJob:
    if not file.content_type or not file.content_type.startswith("video/"):
        raise HTTPException(status_code=400, detail="Only video uploads are supported.")

    source_path = save_upload(file.file, file.filename or "video.mp4", settings.upload_dir)
    result = detector_manager.predict_video(
        video_path=source_path,
        output_dir=settings.output_dir,
        model_path=model_path,
        conf=conf,
        iou=iou,
        frame_stride=frame_stride,
    )
    return _persist_job(db, "video", source_path, result)


@router.post("/zip", response_model=ZipDetectStartOut)
async def detect_zip(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    conf: float = Form(0.25),
    iou: float = Form(0.45),
    playback_speed: float = Form(1.0),
    model_path: Optional[str] = Form(None),
) -> ZipDetectStartOut:
    if not file.filename or Path(file.filename).suffix.lower() != ".zip":
        raise HTTPException(status_code=400, detail="Only .zip uploads are supported.")

    source_path = save_upload(file.file, file.filename, settings.upload_dir)
    task = zip_detection_manager.create_task(playback_speed)
    background_tasks.add_task(
        zip_detection_manager.run_task,
        task.task_id,
        source_path,
        model_path,
        conf,
        iou,
    )
    return ZipDetectStartOut(task_id=task.task_id, status=task.status, message="压缩包已上传，正在排队检测")


@router.get("/zip/{task_id}", response_model=ZipDetectStatusOut)
def get_zip_status(task_id: str) -> ZipDetectStatusOut:
    task = zip_detection_manager.get_status(task_id)
    if task is None:
        raise HTTPException(status_code=404, detail="ZIP detection task not found.")
    return _zip_status_out(task)


@router.post("/zip/{task_id}/pause", response_model=ZipDetectStatusOut)
def pause_zip_detection(task_id: str) -> ZipDetectStatusOut:
    task = zip_detection_manager.request_pause(task_id)
    if task is None:
        raise HTTPException(status_code=404, detail="ZIP detection task not found.")
    return _zip_status_out(task)


@router.post("/zip/{task_id}/resume", response_model=ZipDetectStatusOut)
def resume_zip_detection(task_id: str) -> ZipDetectStatusOut:
    task = zip_detection_manager.resume(task_id)
    if task is None:
        raise HTTPException(status_code=404, detail="ZIP detection task not found.")
    return _zip_status_out(task)


@router.post("/zip/{task_id}/speed", response_model=ZipDetectStatusOut)
def update_zip_playback_speed(task_id: str, payload: ZipPlaybackSpeedIn) -> ZipDetectStatusOut:
    task = zip_detection_manager.update_playback_speed(task_id, payload.playback_speed)
    if task is None:
        raise HTTPException(status_code=404, detail="ZIP detection task not found.")
    return _zip_status_out(task)


@router.get("/zip/{task_id}/download")
def download_zip_result(task_id: str) -> FileResponse:
    task = zip_detection_manager.get_status(task_id)
    if task is None:
        raise HTTPException(status_code=404, detail="ZIP detection task not found.")
    if task.status != "completed":
        raise HTTPException(status_code=409, detail="ZIP detection task is not completed.")

    result_path = zip_detection_manager.result_zip_path(task_id)
    if result_path is None or not result_path.exists():
        raise HTTPException(status_code=404, detail="ZIP result file not found.")

    return FileResponse(
        path=str(result_path),
        media_type="application/zip",
        filename=f"{task_id}_detected.zip",
    )


@router.get("/jobs", response_model=List[InferenceJobOut])
def list_jobs(db: Session = Depends(get_db), limit: int = 50) -> List[models.InferenceJob]:
    return (
        db.query(models.InferenceJob)
        .options(selectinload(models.InferenceJob.detections))
        .order_by(desc(models.InferenceJob.created_at))
        .limit(min(limit, 200))
        .all()
    )


@router.get("/jobs/{job_id}", response_model=InferenceJobOut)
def get_job(job_id: int, db: Session = Depends(get_db)) -> models.InferenceJob:
    job = (
        db.query(models.InferenceJob)
        .options(selectinload(models.InferenceJob.detections))
        .filter(models.InferenceJob.id == job_id)
        .first()
    )
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found.")
    return job
