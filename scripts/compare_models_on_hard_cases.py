import argparse
import csv
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def image_files(root: Path):
    return sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES)


def render(model: YOLO, image_path: Path, conf: float, iou: float, imgsz: int):
    result = model.predict(source=str(image_path), conf=conf, iou=iou, imgsz=imgsz, verbose=False)[0]
    annotated = result.plot()
    detections = 0 if result.boxes is None else len(result.boxes)
    max_conf = 0.0
    if detections:
        max_conf = float(result.boxes.conf.max().item())
    return annotated, detections, max_conf


def fit_height(image, height: int):
    h, w = image.shape[:2]
    if h == height:
        return image
    width = max(int(w * height / h), 1)
    return cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)


def main() -> None:
    parser = argparse.ArgumentParser(description="Create side-by-side hard-case comparisons for two YOLO models.")
    parser.add_argument("--old-model", type=Path, default=Path("models/water_trash_yolo11s_best.pt"))
    parser.add_argument("--new-model", type=Path, required=True)
    parser.add_argument("--images", type=Path, default=Path("dataset/yolo/water_trash_difficult/images/val"))
    parser.add_argument("--out", type=Path, default=Path("backend/runs/hard_case_comparison"))
    parser.add_argument("--limit", type=int, default=30)
    parser.add_argument("--conf", type=float, default=0.2)
    parser.add_argument("--iou", type=float, default=0.45)
    parser.add_argument("--imgsz", type=int, default=1024)
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    old_model = YOLO(str(args.old_model))
    new_model = YOLO(str(args.new_model))
    rows = []

    for index, image_path in enumerate(image_files(args.images)[: args.limit], start=1):
        old_image, old_count, old_max = render(old_model, image_path, args.conf, args.iou, args.imgsz)
        new_image, new_count, new_max = render(new_model, image_path, args.conf, args.iou, args.imgsz)
        height = max(old_image.shape[0], new_image.shape[0])
        old_image = fit_height(old_image, height)
        new_image = fit_height(new_image, height)
        separator = np.full((height, 8, 3), 255, dtype=np.uint8)
        combined = np.concatenate([old_image, separator, new_image], axis=1)
        out_name = f"{index:02d}_{image_path.stem}_old_vs_new.jpg"
        cv2.imwrite(str(args.out / out_name), combined)
        rows.append(
            {
                "image": image_path.name,
                "comparison": out_name,
                "old_detections": old_count,
                "old_max_conf": f"{old_max:.4f}",
                "new_detections": new_count,
                "new_max_conf": f"{new_max:.4f}",
            }
        )

    with (args.out / "comparison_summary.csv").open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=["image", "comparison", "old_detections", "old_max_conf", "new_detections", "new_max_conf"],
        )
        writer.writeheader()
        writer.writerows(rows)

    print(f"Wrote {len(rows)} comparisons to {args.out}")


if __name__ == "__main__":
    main()
