from typing import List

import yaml
from fastapi import APIRouter

from ..config import settings
from ..schemas import DatasetSourceOut

router = APIRouter(prefix="/api/datasets", tags=["datasets"])


@router.get("/sources", response_model=List[DatasetSourceOut])
def list_dataset_sources() -> List[DatasetSourceOut]:
    if not settings.dataset_config.exists():
        return []
    payload = yaml.safe_load(settings.dataset_config.read_text(encoding="utf-8")) or {}
    sources = []
    for item in payload.get("sources", []):
        sources.append(
            DatasetSourceOut(
                source_id=item.get("id", ""),
                name=item.get("name", ""),
                url=item.get("url", ""),
                role=item.get("role", ""),
                target_class=item.get("expected_target_class", ""),
                notes=item.get("notes", ""),
            )
        )
    return sources
