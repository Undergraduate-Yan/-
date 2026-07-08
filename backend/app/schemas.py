from datetime import datetime
from typing import List, Optional

from pydantic import BaseModel, ConfigDict


class DetectionOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    class_id: int
    class_name: str
    confidence: float
    x1: float
    y1: float
    x2: float
    y2: float
    frame_index: int


class InferenceJobOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    job_type: str
    status: str
    source_path: str
    output_path: str
    model_name: str
    message: str
    elapsed_ms: float
    created_at: datetime
    detections: List[DetectionOut] = []


class ZipDetectStartOut(BaseModel):
    task_id: str
    status: str
    message: str = ""


class ZipPreviewItemOut(BaseModel):
    name: str
    status: str
    source_url: Optional[str] = None
    result_url: Optional[str] = None


class ZipDetectStatusOut(BaseModel):
    task_id: str
    status: str
    pause_requested: bool = False
    paused: bool = False
    playback_speed: float = 1.0
    processed_images: int
    total_images: int
    skipped_files: List[str] = []
    current_image: Optional[str] = None
    preview_items: List[ZipPreviewItemOut] = []
    download_url: Optional[str] = None
    message: str = ""


class ZipPlaybackSpeedIn(BaseModel):
    playback_speed: float = 1.0


class ModelVersionIn(BaseModel):
    name: str
    path: str
    model_type: str = "pt"
    imgsz: int = 1024
    notes: str = ""


class ModelVersionOut(ModelVersionIn):
    model_config = ConfigDict(from_attributes=True)

    id: int
    created_at: datetime


class DatasetSourceOut(BaseModel):
    source_id: str
    name: str
    url: str
    role: str
    target_class: str
    notes: str


class StatsOut(BaseModel):
    jobs: int
    images: int
    videos: int
    detections: int
    trash_detections: int
    non_trash_detections: int
    latest_job_at: Optional[datetime] = None
