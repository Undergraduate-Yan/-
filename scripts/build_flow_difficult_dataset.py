import argparse
import csv
import os
import random
import shutil
import zipfile
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import List, Sequence, Tuple
from xml.etree import ElementTree as ET

import numpy as np
import yaml
from PIL import Image


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
TARGET_NAMES = {0: "trash", 1: "non_trash_float"}


@dataclass
class FlowRecord:
    split: str
    stem: str
    image_member: str
    xml_member: str
    width: int
    height: int
    boxes: List[Tuple[float, float, float, float]]
    difficulty: float
    glare_score: float
    texture_score: float
    small_score: float
    crowd_score: float


def clip(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def yolo_box(box: Tuple[float, float, float, float], width: int, height: int) -> Tuple[float, float, float, float]:
    x1, y1, x2, y2 = box
    x1 = clip(x1, 0, width)
    x2 = clip(x2, 0, width)
    y1 = clip(y1, 0, height)
    y2 = clip(y2, 0, height)
    bw = max(x2 - x1, 0)
    bh = max(y2 - y1, 0)
    return ((x1 + bw / 2) / width, (y1 + bh / 2) / height, bw / width, bh / height)


def write_label(path: Path, rows: Sequence[Tuple[int, float, float, float, float]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [f"{cls_id} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}" for cls_id, xc, yc, bw, bh in rows]
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def image_metrics(image: Image.Image) -> Tuple[float, float]:
    sample = image.convert("RGB")
    sample.thumbnail((320, 320), Image.Resampling.LANCZOS)
    arr = np.asarray(sample, dtype=np.float32) / 255.0
    gray = arr.mean(axis=2)
    saturation = arr.max(axis=2) - arr.min(axis=2)
    bright = float((gray > 0.78).mean())
    low_saturation = float((saturation < 0.12).mean())
    gx = np.abs(np.diff(gray, axis=1)).mean() if gray.shape[1] > 1 else 0.0
    gy = np.abs(np.diff(gray, axis=0)).mean() if gray.shape[0] > 1 else 0.0
    texture = float(clip((gx + gy) * 9.0, 0.0, 1.0))
    glare = float(clip(bright * (0.6 + low_saturation), 0.0, 1.0))
    return glare, texture


def box_metrics(boxes: Sequence[Tuple[float, float, float, float]], width: int, height: int) -> Tuple[float, float]:
    if not boxes:
        return 0.0, 0.0
    image_area = max(width * height, 1)
    areas = [max(0.0, (x2 - x1) * (y2 - y1)) / image_area for x1, y1, x2, y2 in boxes]
    small_score = sum(1.0 - clip(area / 0.02, 0.0, 1.0) for area in areas) / len(areas)
    crowd_score = clip(len(boxes) / 8.0, 0.0, 1.0)
    return small_score, crowd_score


def parse_xml(payload: bytes) -> Tuple[int, int, List[Tuple[float, float, float, float]]]:
    root = ET.fromstring(payload)
    width = int(float(root.findtext("size/width") or 0))
    height = int(float(root.findtext("size/height") or 0))
    boxes = []
    for obj in root.findall("object"):
        name = (obj.findtext("name") or "").strip().lower()
        if name != "bottle":
            continue
        box = obj.find("bndbox")
        if box is None:
            continue
        x1 = float(box.findtext("xmin") or 0)
        y1 = float(box.findtext("ymin") or 0)
        x2 = float(box.findtext("xmax") or 0)
        y2 = float(box.findtext("ymax") or 0)
        if x2 > x1 and y2 > y1:
            boxes.append((x1, y1, x2, y2))
    return width, height, boxes


def load_records(zip_path: Path) -> List[FlowRecord]:
    with zipfile.ZipFile(zip_path) as archive:
        images = {
            Path(info.filename).stem: info.filename
            for info in archive.infolist()
            if Path(info.filename).suffix.lower() in IMAGE_SUFFIXES and not info.is_dir()
        }
        xmls = [info for info in archive.infolist() if Path(info.filename).suffix.lower() == ".xml" and not info.is_dir()]
        records = []
        for xml_info in xmls:
            stem = Path(xml_info.filename).stem
            image_member = images.get(stem)
            if not image_member:
                continue
            width, height, boxes = parse_xml(archive.read(xml_info))
            with archive.open(image_member) as file:
                image = Image.open(BytesIO(file.read())).convert("RGB")
            if width <= 0 or height <= 0:
                width, height = image.size
            glare_score, texture_score = image_metrics(image)
            small_score, crowd_score = box_metrics(boxes, width, height)
            difficulty = (
                glare_score * 1.6
                + texture_score * 1.2
                + small_score * 1.15
                + crowd_score * 0.85
                + min(len(boxes) / 10.0, 1.0) * 0.25
            )
            split = "test" if "/test/" in xml_info.filename.replace("\\", "/") else "training"
            records.append(
                FlowRecord(
                    split=split,
                    stem=stem,
                    image_member=image_member,
                    xml_member=xml_info.filename,
                    width=width,
                    height=height,
                    boxes=boxes,
                    difficulty=difficulty,
                    glare_score=glare_score,
                    texture_score=texture_score,
                    small_score=small_score,
                    crowd_score=crowd_score,
                )
            )
    return records


def box_intersection_area(a: Tuple[int, int, int, int], b: Tuple[float, float, float, float]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    x1 = max(ax1, bx1)
    y1 = max(ay1, by1)
    x2 = min(ax2, bx2)
    y2 = min(ay2, by2)
    return max(0.0, x2 - x1) * max(0.0, y2 - y1)


def crop_is_clean(crop: Tuple[int, int, int, int], boxes: Sequence[Tuple[float, float, float, float]]) -> bool:
    area = max((crop[2] - crop[0]) * (crop[3] - crop[1]), 1)
    for box in boxes:
        if box_intersection_area(crop, box) / area > 0.01:
            return False
    return True


def best_background_crop(image: Image.Image, boxes: Sequence[Tuple[float, float, float, float]], rng: random.Random):
    width, height = image.size
    crop_size = int(min(width, height, 512))
    if crop_size < 160:
        return None
    candidates = []
    step = max(crop_size // 2, 96)
    for y in range(0, max(height - crop_size + 1, 1), step):
        for x in range(0, max(width - crop_size + 1, 1), step):
            candidates.append((x, y, x + crop_size, y + crop_size))
    for _ in range(20):
        x = rng.randint(0, max(width - crop_size, 0))
        y = rng.randint(0, max(height - crop_size, 0))
        candidates.append((x, y, x + crop_size, y + crop_size))
    scored = []
    for crop in candidates:
        if not crop_is_clean(crop, boxes):
            continue
        patch = image.crop(crop)
        glare_score, texture_score = image_metrics(patch)
        scored.append((glare_score * 1.4 + texture_score, crop))
    if not scored:
        return None
    scored.sort(reverse=True, key=lambda item: item[0])
    return scored[0][1]


def copy_positive(archive: zipfile.ZipFile, record: FlowRecord, out: Path, split: str, prefix: str) -> None:
    suffix = Path(record.image_member).suffix.lower() or ".jpg"
    image_name = f"{prefix}_{record.split}_{record.stem}{suffix}"
    image_path = out / "images" / split / image_name
    label_path = out / "labels" / split / f"{Path(image_name).stem}.txt"
    image_path.parent.mkdir(parents=True, exist_ok=True)
    with archive.open(record.image_member) as src, image_path.open("wb") as dst:
        shutil.copyfileobj(src, dst)
    rows = [(0, *yolo_box(box, record.width, record.height)) for box in record.boxes]
    write_label(label_path, rows)


def copy_negative_crop(
    archive: zipfile.ZipFile,
    record: FlowRecord,
    out: Path,
    split: str,
    prefix: str,
    rng: random.Random,
) -> bool:
    with archive.open(record.image_member) as src:
        image = Image.open(BytesIO(src.read())).convert("RGB")
    crop = best_background_crop(image, record.boxes, rng)
    if crop is None:
        return False
    patch = image.crop(crop)
    image_name = f"{prefix}_{record.split}_{record.stem}_bg.jpg"
    image_path = out / "images" / split / image_name
    label_path = out / "labels" / split / f"{Path(image_name).stem}.txt"
    image_path.parent.mkdir(parents=True, exist_ok=True)
    patch.save(image_path, quality=92)
    write_label(label_path, [])
    return True


def write_manifest(path: Path, rows: Sequence[FlowRecord], selected: Sequence[str]) -> None:
    selected_set = set(selected)
    with path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "selected_as",
                "split",
                "stem",
                "objects",
                "difficulty",
                "glare_score",
                "texture_score",
                "small_score",
                "crowd_score",
                "image_member",
            ],
        )
        writer.writeheader()
        for record in rows:
            writer.writerow(
                {
                    "selected_as": "yes" if record.stem in selected_set else "",
                    "split": record.split,
                    "stem": record.stem,
                    "objects": len(record.boxes),
                    "difficulty": f"{record.difficulty:.6f}",
                    "glare_score": f"{record.glare_score:.6f}",
                    "texture_score": f"{record.texture_score:.6f}",
                    "small_score": f"{record.small_score:.6f}",
                    "crowd_score": f"{record.crowd_score:.6f}",
                    "image_member": record.image_member,
                }
            )


def rel_path(from_dir: Path, path: Path) -> str:
    return os.path.relpath(path.resolve(), from_dir.resolve()).replace("\\", "/")


def write_data_yaml(out: Path, base_data: Path) -> None:
    train_entries = ["images/train"]
    if base_data.exists():
        base_root = base_data.parent
        train_entries.insert(0, rel_path(out, base_root / "images" / "train"))
    payload = {
        "path": ".",
        "train": train_entries,
        "val": "images/val",
        "test": "images/test",
        "names": TARGET_NAMES,
    }
    (out / "data.yaml").write_text(yaml.safe_dump(payload, sort_keys=False, allow_unicode=True), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build a YOLO difficult-scene finetuning set from FloW_IMG.zip.")
    parser.add_argument("--zip", type=Path, required=True, help="Path to FloW_IMG.zip.")
    parser.add_argument("--out", type=Path, default=Path("dataset/yolo/water_trash_difficult"))
    parser.add_argument("--base-data", type=Path, default=Path("dataset/yolo/water_trash/data.yaml"))
    parser.add_argument("--positive-train", type=int, default=260)
    parser.add_argument("--positive-val", type=int, default=70)
    parser.add_argument("--positive-test", type=int, default=70)
    parser.add_argument("--negative-train", type=int, default=120)
    parser.add_argument("--negative-val", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--clean", action="store_true")
    args = parser.parse_args()

    rng = random.Random(args.seed)
    if args.out.exists() and args.clean:
        shutil.rmtree(args.out)
    for split in ["train", "val", "test"]:
        (args.out / "images" / split).mkdir(parents=True, exist_ok=True)
        (args.out / "labels" / split).mkdir(parents=True, exist_ok=True)

    records = load_records(args.zip)
    train_records = sorted([r for r in records if r.split == "training"], key=lambda r: r.difficulty, reverse=True)
    test_records = sorted([r for r in records if r.split == "test"], key=lambda r: r.difficulty, reverse=True)
    selected_train = train_records[: args.positive_train]
    selected_val = test_records[: args.positive_val]
    selected_test = test_records[args.positive_val : args.positive_val + args.positive_test]

    with zipfile.ZipFile(args.zip) as archive:
        for record in selected_train:
            copy_positive(archive, record, args.out, "train", "flowhard")
        for record in selected_val:
            copy_positive(archive, record, args.out, "val", "flowhard")
        for record in selected_test:
            copy_positive(archive, record, args.out, "test", "flowhard")

        negative_count = 0
        for record in train_records:
            if negative_count >= args.negative_train:
                break
            if copy_negative_crop(archive, record, args.out, "train", "flowhardneg", rng):
                negative_count += 1

        negative_val_count = 0
        for record in test_records:
            if negative_val_count >= args.negative_val:
                break
            if copy_negative_crop(archive, record, args.out, "val", "flowhardneg", rng):
                negative_val_count += 1

    selected_stems = [r.stem for r in selected_train + selected_val + selected_test]
    write_manifest(args.out / "flow_difficult_manifest.csv", records, selected_stems)
    write_data_yaml(args.out, args.base_data)

    summary = {
        "source_zip": str(args.zip),
        "output": str(args.out),
        "positive_train": len(selected_train),
        "positive_val": len(selected_val),
        "positive_test": len(selected_test),
        "negative_train": len(list((args.out / "labels" / "train").glob("*_bg.txt"))),
        "negative_val": len(list((args.out / "labels" / "val").glob("*_bg.txt"))),
        "base_train_included": args.base_data.exists(),
    }
    (args.out / "build_summary.yaml").write_text(yaml.safe_dump(summary, sort_keys=False, allow_unicode=True), encoding="utf-8")
    print(yaml.safe_dump(summary, sort_keys=False, allow_unicode=True))


if __name__ == "__main__":
    main()
