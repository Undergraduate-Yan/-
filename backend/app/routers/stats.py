from fastapi import APIRouter, Depends
from sqlalchemy import func
from sqlalchemy.orm import Session

from .. import models
from ..database import get_db
from ..schemas import StatsOut

router = APIRouter(prefix="/api/stats", tags=["stats"])


@router.get("", response_model=StatsOut)
def get_stats(db: Session = Depends(get_db)) -> StatsOut:
    jobs = db.query(func.count(models.InferenceJob.id)).scalar() or 0
    images = db.query(func.count(models.InferenceJob.id)).filter(models.InferenceJob.job_type == "image").scalar() or 0
    videos = db.query(func.count(models.InferenceJob.id)).filter(models.InferenceJob.job_type == "video").scalar() or 0
    detections = db.query(func.count(models.Detection.id)).scalar() or 0
    trash = db.query(func.count(models.Detection.id)).filter(models.Detection.class_name == "trash").scalar() or 0
    non_trash = (
        db.query(func.count(models.Detection.id))
        .filter(models.Detection.class_name == "non_trash_float")
        .scalar()
        or 0
    )
    latest = db.query(func.max(models.InferenceJob.created_at)).scalar()
    return StatsOut(
        jobs=jobs,
        images=images,
        videos=videos,
        detections=detections,
        trash_detections=trash,
        non_trash_detections=non_trash,
        latest_job_at=latest,
    )
