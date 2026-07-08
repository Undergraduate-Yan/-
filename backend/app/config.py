from pathlib import Path
from typing import List

from pydantic import BaseModel


PROJECT_ROOT = Path(__file__).resolve().parents[2]
BACKEND_ROOT = Path(__file__).resolve().parents[1]


class Settings(BaseModel):
    project_root: Path = PROJECT_ROOT
    backend_root: Path = BACKEND_ROOT
    database_url: str = f"sqlite:///{(BACKEND_ROOT / 'data' / 'app.db').as_posix()}"
    upload_dir: Path = BACKEND_ROOT / "uploads"
    output_dir: Path = BACKEND_ROOT / "outputs"
    zip_job_dir: Path = output_dir / "zip_jobs"
    model_dir: Path = PROJECT_ROOT / "models"
    dataset_config: Path = PROJECT_ROOT / "configs" / "datasets.yaml"
    class_names: List[str] = ["trash", "non_trash_float"]
    max_upload_mb: int = 1024


settings = Settings()


def ensure_runtime_dirs() -> None:
    settings.upload_dir.mkdir(parents=True, exist_ok=True)
    settings.output_dir.mkdir(parents=True, exist_ok=True)
    settings.zip_job_dir.mkdir(parents=True, exist_ok=True)
    settings.model_dir.mkdir(parents=True, exist_ok=True)
    (settings.backend_root / "data").mkdir(parents=True, exist_ok=True)
