import argparse
import json
import random
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import yaml
from PIL import Image


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
TARGET_NAMES = {0: "trash", 1: "non_trash_float"}


def load_dataset_config(path: Path) -> Dict:
    if not path.exists():
        return {"class_mapping": {}}
    return yaml.safe_load(path.read_text(encoding="utf-8")) or {"class_mapping": {}}


def normalize_name(name: str) -> str:
    return name.strip().lower().replace(" ", "_").replace("-", "_")


def target_id_for_class(source_name: str, config: Dict, default_class: Optional[str]) -> Optional[int]:
    if default_class:
        default_class = normalize_name(default_class)
        if default_class in TARGET_NAMES.values():
            return 0 if default_class == "trash" else 1

    normalized = normalize_name(source_name)
    mapping = config.get("class_mapping", {})
    for target_name, aliases in mapping.items():
        alias_set = {normalize_name(str(alias)) for alias in aliases}
        alias_set.add(normalize_name(str(target_name)))
        if normalized in alias_set:
            return 0 if target_name == "trash" else 1
    return None


def image_size(path: Path) -> Tuple[int, int]:
    with Image.open(path) as image:
        return image.size


def clip(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return max(low, min(high, value))


def to_yolo_box(x1: float, y1: float, x2: float, y2: float, width: int, height: int) -> Tuple[float, float, float, float]:
    x1 = clip(x1, 0, width)
    x2 = clip(x2, 0, width)
    y1 = clip(y1, 0, height)
    y2 = clip(y2, 0, height)
    bw = max(x2 - x1, 0.0)
    bh = max(y2 - y1, 0.0)
    return (
        clip((x1 + bw / 2) / width),
        clip((y1 + bh / 2) / height),
        clip(bw / width),
        clip(bh / height),
    )


def image_files(root: Path) -> List[Path]:
    return [p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES]


def ensure_yolo_dirs(out: Path) -> Tuple[Path, Path]:
    images_dir = out / "images"
    labels_dir = out / "labels"
    images_dir.mkdir(parents=True, exist_ok=True)
    labels_dir.mkdir(parents=True, exist_ok=True)
    return images_dir, labels_dir


def safe_copy_image(source: Path, images_dir: Path, source_name: str) -> Path:
    target = images_dir / f"{source_name}_{source.name}"
    if target.exists():
        target = images_dir / f"{source_name}_{source.stem}_{random.randint(100000, 999999)}{source.suffix}"
    shutil.copy2(source, target)
    return target


def write_label(label_path: Path, rows: Sequence[Tuple[int, float, float, float, float]]) -> None:
    label_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [f"{cls_id} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}" for cls_id, xc, yc, bw, bh in rows]
    label_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def sanitize_yolo_values(
    cls_id: int,
    xc: float,
    yc: float,
    bw: float,
    bh: float,
) -> Optional[Tuple[int, float, float, float, float]]:
    x1 = max(0.0, xc - bw / 2)
    y1 = max(0.0, yc - bh / 2)
    x2 = min(1.0, xc + bw / 2)
    y2 = min(1.0, yc + bh / 2)
    bw = x2 - x1
    bh = y2 - y1
    if bw <= 0 or bh <= 0:
        return None
    return (cls_id, x1 + bw / 2, y1 + bh / 2, bw, bh)


def init_dataset(root: Path, config_path: Path) -> None:
    for name in ["raw", "filtered", "yolo", "splits"]:
        (root / name).mkdir(parents=True, exist_ok=True)
    config = load_dataset_config(config_path)
    manifest = {
        "root": str(root),
        "target_names": TARGET_NAMES,
        "sources": config.get("sources", []),
        "filter_rules": config.get("target", {}),
    }
    (root / "sources_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"Initialized dataset workspace at {root}")


def convert_coco(args: argparse.Namespace) -> None:
    config = load_dataset_config(args.config)
    images_dir, labels_dir = ensure_yolo_dirs(args.out)
    coco = json.loads(args.annotations.read_text(encoding="utf-8"))
    categories = {item["id"]: item.get("name", str(item["id"])) for item in coco.get("categories", [])}
    images = {item["id"]: item for item in coco.get("images", [])}
    grouped: Dict[int, List[Tuple[int, float, float, float, float]]] = {image_id: [] for image_id in images}

    for ann in coco.get("annotations", []):
        if ann.get("iscrowd", 0):
            continue
        source_class = categories.get(ann.get("category_id"), str(ann.get("category_id")))
        target_id = target_id_for_class(source_class, config, args.default_class)
        if target_id is None:
            continue
        image_meta = images.get(ann.get("image_id"))
        if not image_meta:
            continue
        width = int(image_meta.get("width") or 0)
        height = int(image_meta.get("height") or 0)
        bbox = ann.get("bbox", [])
        if len(bbox) != 4 or width <= 0 or height <= 0:
            continue
        x, y, w, h = [float(v) for v in bbox]
        if w <= 0 or h <= 0:
            continue
        grouped[ann["image_id"]].append((target_id, *to_yolo_box(x, y, x + w, y + h, width, height)))

    copied = 0
    for image_id, meta in images.items():
        source_image = args.images / meta["file_name"]
        if not source_image.exists():
            matches = list(args.images.rglob(Path(meta["file_name"]).name))
            if not matches:
                continue
            source_image = matches[0]
        target_image = safe_copy_image(source_image, images_dir, args.source_name)
        write_label(labels_dir / f"{target_image.stem}.txt", grouped.get(image_id, []))
        copied += 1
    print(f"Converted {copied} COCO images to {args.out}")


def convert_voc(args: argparse.Namespace) -> None:
    config = load_dataset_config(args.config)
    images_dir, labels_dir = ensure_yolo_dirs(args.out)
    copied = 0
    for xml_path in args.annotations.rglob("*.xml"):
        root = ET.parse(xml_path).getroot()
        filename = root.findtext("filename") or f"{xml_path.stem}.jpg"
        source_image = args.images / filename
        if not source_image.exists():
            matches = list(args.images.rglob(Path(filename).name))
            if not matches:
                matches = [
                    candidate
                    for candidate in args.images.rglob(f"{xml_path.stem}.*")
                    if candidate.suffix.lower() in IMAGE_SUFFIXES
                ]
            if not matches:
                continue
            source_image = matches[0]

        width_text = root.findtext("size/width")
        height_text = root.findtext("size/height")
        width, height = (int(width_text), int(height_text)) if width_text and height_text else image_size(source_image)
        rows = []
        for obj in root.findall("object"):
            target_id = target_id_for_class(obj.findtext("name") or "", config, args.default_class)
            if target_id is None:
                continue
            box = obj.find("bndbox")
            if box is None:
                continue
            x1 = float(box.findtext("xmin") or 0)
            y1 = float(box.findtext("ymin") or 0)
            x2 = float(box.findtext("xmax") or 0)
            y2 = float(box.findtext("ymax") or 0)
            if x2 <= x1 or y2 <= y1:
                continue
            rows.append((target_id, *to_yolo_box(x1, y1, x2, y2, width, height)))
        target_image = safe_copy_image(source_image, images_dir, args.source_name)
        write_label(labels_dir / f"{target_image.stem}.txt", rows)
        copied += 1
    print(f"Converted {copied} VOC images to {args.out}")


def convert_yolo(args: argparse.Namespace) -> None:
    images_dir, labels_dir = ensure_yolo_dirs(args.out)
    class_override = None
    if args.all_as:
        class_override = 0 if args.all_as == "trash" else 1

    copied = 0
    for source_image in image_files(args.images):
        source_label = args.labels / f"{source_image.stem}.txt"
        rows = []
        if source_label.exists():
            for line in source_label.read_text(encoding="utf-8").splitlines():
                parts = line.strip().split()
                if len(parts) != 5:
                    continue
                cls_id = int(float(parts[0]))
                mapped_id = class_override if class_override is not None else cls_id
                if mapped_id not in TARGET_NAMES:
                    continue
                xc, yc, bw, bh = [clip(float(v)) for v in parts[1:]]
                sanitized = sanitize_yolo_values(mapped_id, xc, yc, bw, bh)
                if sanitized is None:
                    continue
                rows.append(sanitized)
        target_image = safe_copy_image(source_image, images_dir, args.source_name)
        write_label(labels_dir / f"{target_image.stem}.txt", rows)
        copied += 1
    print(f"Converted {copied} YOLO images to {args.out}")


def copy_pair(image_path: Path, label_path: Path, out: Path, split: str) -> None:
    target_image_dir = out / "images" / split
    target_label_dir = out / "labels" / split
    target_image_dir.mkdir(parents=True, exist_ok=True)
    target_label_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(image_path, target_image_dir / image_path.name)
    if label_path.exists():
        shutil.copy2(label_path, target_label_dir / f"{image_path.stem}.txt")
    else:
        (target_label_dir / f"{image_path.stem}.txt").write_text("", encoding="utf-8")


def split_dataset(args: argparse.Namespace) -> None:
    random.seed(args.seed)
    images = image_files(args.input_yolo / "images")
    random.shuffle(images)
    total = len(images)
    train_end = int(total * args.train)
    val_end = train_end + int(total * args.val)
    partitions = {
        "train": images[:train_end],
        "val": images[train_end:val_end],
        "test": images[val_end:],
    }
    if args.out.exists() and args.clean:
        shutil.rmtree(args.out)
    for split, split_images in partitions.items():
        for image_path in split_images:
            relative = image_path.relative_to(args.input_yolo / "images")
            label_path = args.input_yolo / "labels" / relative.with_suffix(".txt")
            copy_pair(image_path, label_path, args.out, split)

    data_yaml = {
        "path": ".",
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "names": TARGET_NAMES,
    }
    (args.out / "data.yaml").write_text(yaml.safe_dump(data_yaml, sort_keys=False, allow_unicode=True), encoding="utf-8")
    print(f"Split {total} images into {args.out}")
    print({split: len(items) for split, items in partitions.items()})


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Prepare public aerial water-surface trash datasets.")
    parser.add_argument("--config", type=Path, default=Path("configs/datasets.yaml"))
    subparsers = parser.add_subparsers(dest="command", required=True)

    init = subparsers.add_parser("init")
    init.add_argument("--root", type=Path, default=Path("dataset"))
    init.set_defaults(func=init_dataset_command)

    coco = subparsers.add_parser("convert-coco")
    coco.add_argument("--images", type=Path, required=True)
    coco.add_argument("--annotations", type=Path, required=True)
    coco.add_argument("--out", type=Path, required=True)
    coco.add_argument("--source-name", required=True)
    coco.add_argument("--default-class", choices=["trash", "non_trash_float"])
    coco.set_defaults(func=convert_coco)

    voc = subparsers.add_parser("convert-voc")
    voc.add_argument("--images", type=Path, required=True)
    voc.add_argument("--annotations", type=Path, required=True)
    voc.add_argument("--out", type=Path, required=True)
    voc.add_argument("--source-name", required=True)
    voc.add_argument("--default-class", choices=["trash", "non_trash_float"])
    voc.set_defaults(func=convert_voc)

    yolo = subparsers.add_parser("convert-yolo")
    yolo.add_argument("--images", type=Path, required=True)
    yolo.add_argument("--labels", type=Path, required=True)
    yolo.add_argument("--out", type=Path, required=True)
    yolo.add_argument("--source-name", required=True)
    yolo.add_argument("--all-as", choices=["trash", "non_trash_float"])
    yolo.set_defaults(func=convert_yolo)

    split = subparsers.add_parser("split")
    split.add_argument("--input-yolo", type=Path, required=True)
    split.add_argument("--out", type=Path, required=True)
    split.add_argument("--train", type=float, default=0.7)
    split.add_argument("--val", type=float, default=0.2)
    split.add_argument("--test", type=float, default=0.1)
    split.add_argument("--seed", type=int, default=42)
    split.add_argument("--clean", action="store_true")
    split.set_defaults(func=split_dataset)
    return parser


def init_dataset_command(args: argparse.Namespace) -> None:
    init_dataset(args.root, args.config)


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    if args.command == "split" and abs((args.train + args.val + args.test) - 1.0) > 1e-6:
        parser.error("--train + --val + --test must equal 1.0")
    args.func(args)


if __name__ == "__main__":
    main()
