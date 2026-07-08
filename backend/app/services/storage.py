import shutil
from pathlib import Path
from typing import BinaryIO
from uuid import uuid4


def safe_suffix(filename: str) -> str:
    suffix = Path(filename).suffix.lower()
    return suffix if suffix else ".bin"


def save_upload(fileobj: BinaryIO, filename: str, target_dir: Path) -> Path:
    target_dir.mkdir(parents=True, exist_ok=True)
    path = target_dir / f"{uuid4().hex}{safe_suffix(filename)}"
    with path.open("wb") as out:
        shutil.copyfileobj(fileobj, out)
    return path


def to_media_path(path: str) -> str:
    normalized = Path(path).as_posix()
    marker_outputs = "/backend/outputs/"
    marker_uploads = "/backend/uploads/"
    if marker_outputs in normalized:
        return "/media/outputs/" + normalized.split(marker_outputs, 1)[1]
    if marker_uploads in normalized:
        return "/media/uploads/" + normalized.split(marker_uploads, 1)[1]
    return normalized
