from pathlib import Path
from typing import List

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from .. import models
from ..database import get_db
from ..schemas import ModelVersionIn, ModelVersionOut
from ..services.detector import detector_manager

router = APIRouter(prefix="/api/models", tags=["models"])


@router.get("/discovered")
def discovered_models():
    return detector_manager.discover_models()


@router.get("", response_model=List[ModelVersionOut])
def list_registered_models(db: Session = Depends(get_db)) -> List[models.ModelVersion]:
    return db.query(models.ModelVersion).order_by(models.ModelVersion.created_at.desc()).all()


@router.post("", response_model=ModelVersionOut)
def register_model(payload: ModelVersionIn, db: Session = Depends(get_db)) -> models.ModelVersion:
    path = Path(payload.path)
    if not path.exists():
        raise HTTPException(status_code=400, detail="Model path does not exist.")

    existing = db.query(models.ModelVersion).filter(models.ModelVersion.name == payload.name).first()
    if existing is not None:
        existing.path = payload.path
        existing.model_type = payload.model_type
        existing.imgsz = payload.imgsz
        existing.notes = payload.notes
        db.commit()
        db.refresh(existing)
        return existing

    model = models.ModelVersion(**payload.model_dump())
    db.add(model)
    db.commit()
    db.refresh(model)
    return model
