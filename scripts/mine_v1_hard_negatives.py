import argparse
from pathlib import Path
from typing import List, Tuple

import yaml
from PIL import Image


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
Box = Tuple[float, float, float, float]


def read_yolo_boxes(label_path: Path, width: int, height: int) -> List[Box]:
    boxes: List[Box] = []
    if not label_path.exists():
        return boxes
    for line in label_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        parts = line.split()
        if len(parts) != 5:
            continue
        cls_id, xc, yc, bw, bh = [float(part) for part in parts]
        if int(cls_id) != 0:
            continue
        x1 = (xc - bw / 2) * width
        x2 = (xc + bw / 2) * width
        y1 = (yc - bh / 2) * height
        y2 = (yc + bh / 2) * height
        boxes.append((x1, y1, x2, y2))
    return boxes


def iou(a: Box, b: Box) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    x1 = max(ax1, bx1)
    y1 = max(ay1, by1)
    x2 = min(ax2, bx2)
    y2 = min(ay2, by2)
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    return inter / max(area_a + area_b - inter, 1e-6)


def crop_around_prediction(image: Image.Image, pred: Box, crop_size: int) -> Image.Image:
    width, height = image.size
    x1, y1, x2, y2 = pred
    cx = int((x1 + x2) / 2)
    cy = int((y1 + y2) / 2)
    crop_size = min(crop_size, width, height)
    left = max(0, min(width - crop_size, cx - crop_size // 2))
    top = max(0, min(height - crop_size, cy - crop_size // 2))
    return image.crop((left, top, left + crop_size, top + crop_size))


def image_files(root: Path):
    return sorted(path for path in root.rglob("*") if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES)


def main() -> None:
    parser = argparse.ArgumentParser(description="Mine V1 false positives as empty-label hard negatives.")
    parser.add_argument("--model", type=Path, default=Path("models/water_trash_yolo11s_hard_v1.pt"))
    parser.add_argument("--data", type=Path, default=Path("dataset/yolo/water_trash_difficult/data.yaml"))
    parser.add_argument("--split", default="train", choices=["train", "val"])
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou-threshold", type=float, default=0.10)
    parser.add_argument("--max-samples", type=int, default=300)
    parser.add_argument("--crop-size", type=int, default=512)
    args = parser.parse_args()

    if not args.model.exists():
        raise SystemExit(f"Model not found: {args.model}")
    if not args.data.exists():
        raise SystemExit(f"Dataset config not found: {args.data}")

    from ultralytics import YOLO

    data = yaml.safe_load(args.data.read_text(encoding="utf-8"))
    root = Path(data.get("path", "."))
    if not root.is_absolute():
        root = (args.data.parent / root).resolve()
    image_root = root / data[args.split]
    label_root = root / str(data[args.split]).replace("images", "labels", 1)
    out_image_root = root / "images" / args.split
    out_label_root = root / "labels" / args.split
    model = YOLO(str(args.model))
    mined = 0

    for image_path in image_files(image_root):
        if mined >= args.max_samples:
            break
        label_path = label_root / image_path.relative_to(image_root).with_suffix(".txt")
        with Image.open(image_path) as image:
            image = image.convert("RGB")
            width, height = image.size
            truth = read_yolo_boxes(label_path, width, height)
            result = model.predict(source=str(image_path), conf=args.conf, iou=0.45, verbose=False)[0]
            boxes = getattr(result, "boxes", None)
            if boxes is None:
                continue
            for box in boxes:
                if mined >= args.max_samples:
                    break
                cls_id = int(box.cls[0].item())
                if cls_id != 0:
                    continue
                xyxy = tuple(float(value) for value in box.xyxy[0].tolist())
                if truth and max(iou(xyxy, true_box) for true_box in truth) >= args.iou_threshold:
                    continue
                crop = crop_around_prediction(image, xyxy, args.crop_size)
                stem = f"v1hardneg_{image_path.stem}_{mined:04d}"
                crop.save(out_image_root / f"{stem}.jpg", quality=92)
                (out_label_root / f"{stem}.txt").write_text("", encoding="utf-8")
                mined += 1

    summary_path = root / "build_summary.yaml"
    summary = yaml.safe_load(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}
    summary["v1_hard_negative_train"] = mined if args.split == "train" else summary.get("v1_hard_negative_train", 0)
    summary[f"v1_hard_negative_{args.split}"] = mined
    summary_path.write_text(yaml.safe_dump(summary, sort_keys=False, allow_unicode=True), encoding="utf-8")
    print(yaml.safe_dump({"mined": mined, "split": args.split, "output": str(root)}, sort_keys=False, allow_unicode=True))


if __name__ == "__main__":
    main()
