import argparse
import csv
import os
import random
import shutil
import zipfile
from dataclasses import dataclass, field
from io import BytesIO
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple
from xml.etree import ElementTree as ET

import numpy as np
import yaml
from PIL import Image


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
TARGET_NAMES = {0: "trash"}


Box = Tuple[float, float, float, float]
YoloRow = Tuple[int, float, float, float, float]


@dataclass
class FlowRecord:
    split: str
    stem: str
    image_member: str
    xml_member: str
    width: int
    height: int
    boxes: List[Box]
    water_boxes: List[Box] = field(default_factory=list)
    non_water_boxes: List[Box] = field(default_factory=list)
    difficulty: float = 0.0
    glare_score: float = 0.0
    texture_score: float = 0.0
    small_score: float = 0.0
    crowd_score: float = 0.0


def clip(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def member_split(member: str) -> str:
    normalized = member.replace("\\", "/")
    if "/test/" in normalized:
        return "test"
    if "/training/" in normalized:
        return "training"
    return "training"


def parse_xml(payload: bytes) -> Tuple[int, int, List[Box]]:
    root = ET.fromstring(payload)
    width = int(float(root.findtext("size/width") or 0))
    height = int(float(root.findtext("size/height") or 0))
    boxes: List[Box] = []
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


def box_metrics(boxes: Sequence[Box], width: int, height: int) -> Tuple[float, float]:
    if not boxes:
        return 0.0, 0.0
    image_area = max(width * height, 1)
    areas = [max(0.0, (x2 - x1) * (y2 - y1)) / image_area for x1, y1, x2, y2 in boxes]
    small_score = sum(1.0 - clip(area / 0.02, 0.0, 1.0) for area in areas) / len(areas)
    crowd_score = clip(len(boxes) / 8.0, 0.0, 1.0)
    return small_score, crowd_score


def water_mask(image: Image.Image) -> np.ndarray:
    arr = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
    height, width = arr.shape[:2]
    gray = arr.mean(axis=2)
    saturation = arr.max(axis=2) - arr.min(axis=2)
    y_norm = np.linspace(0.0, 1.0, height, dtype=np.float32)[:, None]
    lower = arr[int(height * 0.45) :, :, :]
    lower_median = np.median(lower.reshape(-1, 3), axis=0)
    color_dist = np.linalg.norm(arr - lower_median, axis=2)
    candidate = (
        (y_norm > 0.30)
        & (
            (color_dist < 0.42)
            | ((gray < 0.42) & (y_norm > 0.35))
            | ((saturation < 0.22) & (y_norm > 0.35))
            | ((gray > 0.72) & (saturation < 0.20) & (y_norm > 0.40))
        )
    )
    bottom = np.zeros_like(candidate, dtype=bool)
    bottom[int(height * 0.50) :, :] = True
    candidate |= bottom & (color_dist < 0.55)
    return candidate


def box_on_water(box: Box, mask: np.ndarray) -> bool:
    height, width = mask.shape
    x1, y1, x2, y2 = box
    xc = int(clip((x1 + x2) / 2, 0, width - 1))
    yb = int(clip(y2 - 1, 0, height - 1))
    yc = int(clip((y1 + y2) / 2, 0, height - 1))
    if yb < height * 0.32:
        return False
    px1 = int(clip(x1, 0, width - 1))
    px2 = int(clip(x2, px1 + 1, width))
    py1 = int(clip(y1, 0, height - 1))
    py2 = int(clip(y2, py1 + 1, height))
    patch_ratio = float(mask[py1:py2, px1:px2].mean()) if py2 > py1 and px2 > px1 else 0.0
    bottom_ok = bool(mask[yb, xc])
    return bottom_ok or patch_ratio >= 0.25 or yc > height * 0.52


def yolo_box(box: Box, width: int, height: int) -> Tuple[float, float, float, float]:
    x1, y1, x2, y2 = box
    x1 = clip(x1, 0, width)
    x2 = clip(x2, 0, width)
    y1 = clip(y1, 0, height)
    y2 = clip(y2, 0, height)
    bw = max(x2 - x1, 0)
    bh = max(y2 - y1, 0)
    return ((x1 + bw / 2) / width, (y1 + bh / 2) / height, bw / width, bh / height)


def write_label(path: Path, rows: Sequence[YoloRow]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [f"{cls_id} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}" for cls_id, xc, yc, bw, bh in rows]
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def box_intersection_area(a: Tuple[int, int, int, int], b: Box) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    x1 = max(ax1, bx1)
    y1 = max(ay1, by1)
    x2 = min(ax2, bx2)
    y2 = min(ay2, by2)
    return max(0.0, x2 - x1) * max(0.0, y2 - y1)


def crop_is_clean(crop: Tuple[int, int, int, int], boxes: Sequence[Box], max_overlap: float = 0.005) -> bool:
    area = max((crop[2] - crop[0]) * (crop[3] - crop[1]), 1)
    return all(box_intersection_area(crop, box) / area <= max_overlap for box in boxes)


def crop_around_box(width: int, height: int, box: Box, crop_size: int, rng: random.Random) -> Tuple[int, int, int, int]:
    x1, y1, x2, y2 = box
    cx = int((x1 + x2) / 2 + rng.randint(-crop_size // 8, crop_size // 8))
    cy = int((y1 + y2) / 2 + rng.randint(-crop_size // 8, crop_size // 8))
    left = int(clip(cx - crop_size // 2, 0, max(width - crop_size, 0)))
    top = int(clip(cy - crop_size // 2, 0, max(height - crop_size, 0)))
    return left, top, min(left + crop_size, width), min(top + crop_size, height)


def background_crop_candidates(width: int, height: int, crop_size: int, rng: random.Random) -> List[Tuple[int, int, int, int]]:
    crop_size = min(crop_size, width, height)
    candidates = []
    step = max(crop_size // 2, 96)
    for y in range(0, max(height - crop_size + 1, 1), step):
        for x in range(0, max(width - crop_size + 1, 1), step):
            candidates.append((x, y, x + crop_size, y + crop_size))
    for _ in range(30):
        x = rng.randint(0, max(width - crop_size, 0))
        y = rng.randint(0, max(height - crop_size, 0))
        candidates.append((x, y, x + crop_size, y + crop_size))
    return candidates


def best_water_background_crop(image: Image.Image, record: FlowRecord, rng: random.Random) -> Optional[Tuple[int, int, int, int]]:
    width, height = image.size
    crop_size = int(min(width, height, 512))
    if crop_size < 160:
        return None
    mask = water_mask(image)
    scored = []
    for crop in background_crop_candidates(width, height, crop_size, rng):
        if not crop_is_clean(crop, record.water_boxes):
            continue
        x1, y1, x2, y2 = crop
        patch_mask_ratio = float(mask[y1:y2, x1:x2].mean())
        if patch_mask_ratio < 0.30:
            continue
        patch = image.crop(crop)
        glare_score, texture_score = image_metrics(patch)
        scored.append((glare_score * 1.4 + texture_score + patch_mask_ratio * 0.25, crop))
    if not scored:
        return None
    scored.sort(reverse=True, key=lambda item: item[0])
    return scored[0][1]


def best_non_water_crop(image: Image.Image, record: FlowRecord, rng: random.Random) -> Optional[Tuple[int, int, int, int]]:
    width, height = image.size
    crop_size = int(min(width, height, 512))
    if crop_size < 160:
        return None
    mask = water_mask(image)
    candidates: List[Tuple[int, int, int, int]] = []
    for box in record.non_water_boxes:
        candidates.append(crop_around_box(width, height, box, crop_size, rng))
    candidates.extend(
        [
            (0, 0, crop_size, crop_size),
            (max(width - crop_size, 0), 0, width, crop_size),
            (width // 2 - crop_size // 2, 0, width // 2 + crop_size // 2, crop_size),
        ]
    )
    scored = []
    for crop in candidates:
        x1, y1, x2, y2 = crop
        if x2 <= x1 or y2 <= y1 or not crop_is_clean(crop, record.water_boxes):
            continue
        patch_mask_ratio = float(mask[y1:y2, x1:x2].mean())
        if patch_mask_ratio > 0.55:
            continue
        patch = image.crop(crop)
        glare_score, texture_score = image_metrics(patch)
        dropped_overlap = sum(box_intersection_area(crop, box) for box in record.non_water_boxes)
        dropped_bonus = clip(dropped_overlap / max((x2 - x1) * (y2 - y1), 1), 0.0, 0.5)
        scored.append((texture_score + glare_score * 0.4 + dropped_bonus * 2.0 + (1.0 - patch_mask_ratio) * 0.5, crop))
    if not scored:
        return None
    scored.sort(reverse=True, key=lambda item: item[0])
    return scored[0][1]


def copy_positive(archive: zipfile.ZipFile, record: FlowRecord, out: Path, split: str) -> None:
    suffix = Path(record.image_member).suffix.lower() or ".jpg"
    image_name = f"flowv2_{record.split}_{record.stem}{suffix}"
    image_path = out / "images" / split / image_name
    label_path = out / "labels" / split / f"{Path(image_name).stem}.txt"
    image_path.parent.mkdir(parents=True, exist_ok=True)
    with archive.open(record.image_member) as src, image_path.open("wb") as dst:
        shutil.copyfileobj(src, dst)
    rows = [(0, *yolo_box(box, record.width, record.height)) for box in record.water_boxes]
    write_label(label_path, rows)


def copy_crop(image: Image.Image, crop: Tuple[int, int, int, int], out: Path, split: str, image_name: str) -> None:
    image_path = out / "images" / split / image_name
    label_path = out / "labels" / split / f"{Path(image_name).stem}.txt"
    image_path.parent.mkdir(parents=True, exist_ok=True)
    image.crop(crop).save(image_path, quality=92)
    write_label(label_path, [])


def load_records(zip_path: Path) -> List[FlowRecord]:
    with zipfile.ZipFile(zip_path) as archive:
        images = {
            (member_split(info.filename), Path(info.filename).stem): info.filename
            for info in archive.infolist()
            if Path(info.filename).suffix.lower() in IMAGE_SUFFIXES and not info.is_dir()
        }
        xmls = [info for info in archive.infolist() if Path(info.filename).suffix.lower() == ".xml" and not info.is_dir()]
        records: List[FlowRecord] = []
        for xml_info in xmls:
            split = member_split(xml_info.filename)
            stem = Path(xml_info.filename).stem
            image_member = images.get((split, stem))
            if not image_member:
                continue
            width, height, boxes = parse_xml(archive.read(xml_info))
            with archive.open(image_member) as file:
                image = Image.open(BytesIO(file.read())).convert("RGB")
            if width <= 0 or height <= 0:
                width, height = image.size
            mask = water_mask(image)
            water_boxes = [box for box in boxes if box_on_water(box, mask)]
            non_water_boxes = [box for box in boxes if box not in water_boxes]
            glare_score, texture_score = image_metrics(image)
            small_score, crowd_score = box_metrics(water_boxes, width, height)
            difficulty = (
                glare_score * 1.6
                + texture_score * 1.2
                + small_score * 1.15
                + crowd_score * 0.85
                + min(len(water_boxes) / 10.0, 1.0) * 0.25
                + min(len(non_water_boxes) / 5.0, 1.0) * 0.35
            )
            records.append(
                FlowRecord(
                    split=split,
                    stem=stem,
                    image_member=image_member,
                    xml_member=xml_info.filename,
                    width=width,
                    height=height,
                    boxes=boxes,
                    water_boxes=water_boxes,
                    non_water_boxes=non_water_boxes,
                    difficulty=difficulty,
                    glare_score=glare_score,
                    texture_score=texture_score,
                    small_score=small_score,
                    crowd_score=crowd_score,
                )
            )
    return records


def write_data_yaml(out: Path) -> None:
    payload = {
        "path": ".",
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "names": TARGET_NAMES,
    }
    (out / "data.yaml").write_text(yaml.safe_dump(payload, sort_keys=False, allow_unicode=True), encoding="utf-8")


def write_manifest(path: Path, rows: Sequence[FlowRecord], selected: Dict[Tuple[str, str], str]) -> None:
    with path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "selected_as",
                "split",
                "stem",
                "objects_raw",
                "objects_water",
                "objects_non_water",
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
                    "selected_as": selected.get((record.split, record.stem), ""),
                    "split": record.split,
                    "stem": record.stem,
                    "objects_raw": len(record.boxes),
                    "objects_water": len(record.water_boxes),
                    "objects_non_water": len(record.non_water_boxes),
                    "difficulty": f"{record.difficulty:.6f}",
                    "glare_score": f"{record.glare_score:.6f}",
                    "texture_score": f"{record.texture_score:.6f}",
                    "small_score": f"{record.small_score:.6f}",
                    "crowd_score": f"{record.crowd_score:.6f}",
                    "image_member": record.image_member,
                }
            )


def build_dataset(args: argparse.Namespace) -> Dict[str, int]:
    rng = random.Random(args.seed)
    if args.out.exists() and args.clean:
        shutil.rmtree(args.out)
    for split in ["train", "val", "test"]:
        (args.out / "images" / split).mkdir(parents=True, exist_ok=True)
        (args.out / "labels" / split).mkdir(parents=True, exist_ok=True)

    records = load_records(args.zip)
    train_records = sorted(
        [record for record in records if record.split == "training" and record.water_boxes],
        key=lambda record: record.difficulty,
        reverse=True,
    )
    test_records = sorted(
        [record for record in records if record.split == "test" and record.water_boxes],
        key=lambda record: record.difficulty,
        reverse=True,
    )
    selected_train = train_records[: args.positive_train]
    selected_val = test_records[: args.positive_val]
    selected_test = test_records[args.positive_val : args.positive_val + args.positive_test]

    selected: Dict[Tuple[str, str], str] = {}
    water_neg_train = 0
    water_neg_val = 0
    non_water_neg_train = 0
    non_water_neg_val = 0

    with zipfile.ZipFile(args.zip) as archive:
        for record in selected_train:
            copy_positive(archive, record, args.out, "train")
            selected[(record.split, record.stem)] = "positive_train"
        for record in selected_val:
            copy_positive(archive, record, args.out, "val")
            selected[(record.split, record.stem)] = "positive_val"
        for record in selected_test:
            copy_positive(archive, record, args.out, "test")
            selected[(record.split, record.stem)] = "positive_test"

        hard_negative_records = sorted(records, key=lambda record: record.difficulty, reverse=True)
        for record in hard_negative_records:
            if water_neg_train >= args.water_negative_train:
                break
            with archive.open(record.image_member) as src:
                image = Image.open(BytesIO(src.read())).convert("RGB")
            crop = best_water_background_crop(image, record, rng)
            if crop is None:
                continue
            name = f"flowv2neg_water_{record.split}_{record.stem}_{water_neg_train:04d}.jpg"
            copy_crop(image, crop, args.out, "train", name)
            water_neg_train += 1

        for record in hard_negative_records:
            if non_water_neg_train >= args.non_water_negative_train:
                break
            with archive.open(record.image_member) as src:
                image = Image.open(BytesIO(src.read())).convert("RGB")
            crop = best_non_water_crop(image, record, rng)
            if crop is None:
                continue
            name = f"flowv2neg_nonwater_{record.split}_{record.stem}_{non_water_neg_train:04d}.jpg"
            copy_crop(image, crop, args.out, "train", name)
            non_water_neg_train += 1

        for record in [r for r in test_records if r.water_boxes]:
            if water_neg_val >= args.water_negative_val:
                break
            with archive.open(record.image_member) as src:
                image = Image.open(BytesIO(src.read())).convert("RGB")
            crop = best_water_background_crop(image, record, rng)
            if crop is None:
                continue
            name = f"flowv2negval_water_{record.split}_{record.stem}_{water_neg_val:04d}.jpg"
            copy_crop(image, crop, args.out, "val", name)
            water_neg_val += 1

        for record in test_records:
            if non_water_neg_val >= args.non_water_negative_val:
                break
            with archive.open(record.image_member) as src:
                image = Image.open(BytesIO(src.read())).convert("RGB")
            crop = best_non_water_crop(image, record, rng)
            if crop is None:
                continue
            name = f"flowv2negval_nonwater_{record.split}_{record.stem}_{non_water_neg_val:04d}.jpg"
            copy_crop(image, crop, args.out, "val", name)
            non_water_neg_val += 1

    write_data_yaml(args.out)
    write_manifest(args.out / "flow_difficult_manifest.csv", records, selected)

    summary = {
        "source_zip": str(args.zip),
        "output": str(args.out),
        "source_training_records": len([record for record in records if record.split == "training"]),
        "source_test_records": len([record for record in records if record.split == "test"]),
        "source_boxes_raw": sum(len(record.boxes) for record in records),
        "source_boxes_kept_water": sum(len(record.water_boxes) for record in records),
        "source_boxes_rejected_non_water": sum(len(record.non_water_boxes) for record in records),
        "positive_train": len(selected_train),
        "positive_val": len(selected_val),
        "positive_test": len(selected_test),
        "water_negative_train": water_neg_train,
        "water_negative_val": water_neg_val,
        "non_water_negative_train": non_water_neg_train,
        "non_water_negative_val": non_water_neg_val,
        "v1_hard_negative_train": 0,
        "names": TARGET_NAMES,
    }
    (args.out / "build_summary.yaml").write_text(yaml.safe_dump(summary, sort_keys=False, allow_unicode=True), encoding="utf-8")
    print(yaml.safe_dump(summary, sort_keys=False, allow_unicode=True))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Build a V2 trash-only hard-scene YOLO dataset from FloW_IMG.zip.")
    parser.add_argument("--zip", type=Path, required=True, help="Path to FloW_IMG.zip.")
    parser.add_argument("--out", type=Path, default=Path("dataset/yolo/water_trash_difficult"))
    parser.add_argument("--positive-train", type=int, default=900)
    parser.add_argument("--positive-val", type=int, default=100)
    parser.add_argument("--positive-test", type=int, default=100)
    parser.add_argument("--water-negative-train", type=int, default=360)
    parser.add_argument("--water-negative-val", type=int, default=60)
    parser.add_argument("--non-water-negative-train", type=int, default=360)
    parser.add_argument("--non-water-negative-val", type=int, default=60)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--clean", action="store_true")
    build_dataset(parser.parse_args())


if __name__ == "__main__":
    main()
