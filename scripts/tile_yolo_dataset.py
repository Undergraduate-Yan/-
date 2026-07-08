import argparse
import shutil
from pathlib import Path
from typing import List, Tuple

from PIL import Image


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def image_files(root: Path) -> List[Path]:
    return [p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES]


def read_labels(path: Path, width: int, height: int) -> List[Tuple[int, float, float, float, float]]:
    labels = []
    if not path.exists():
        return labels
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) != 5:
            continue
        cls_id = int(float(parts[0]))
        xc, yc, bw, bh = [float(v) for v in parts[1:]]
        x1 = (xc - bw / 2) * width
        y1 = (yc - bh / 2) * height
        x2 = (xc + bw / 2) * width
        y2 = (yc + bh / 2) * height
        labels.append((cls_id, x1, y1, x2, y2))
    return labels


def clip_box_to_tile(box, tile_x: int, tile_y: int, tile_size: int):
    cls_id, x1, y1, x2, y2 = box
    ix1 = max(x1, tile_x)
    iy1 = max(y1, tile_y)
    ix2 = min(x2, tile_x + tile_size)
    iy2 = min(y2, tile_y + tile_size)
    if ix2 <= ix1 or iy2 <= iy1:
        return None
    original_area = max((x2 - x1) * (y2 - y1), 1.0)
    visible_area = (ix2 - ix1) * (iy2 - iy1)
    return cls_id, ix1 - tile_x, iy1 - tile_y, ix2 - tile_x, iy2 - tile_y, visible_area / original_area


def yolo_from_xyxy(cls_id: int, x1: float, y1: float, x2: float, y2: float, tile_w: int, tile_h: int) -> str:
    bw = x2 - x1
    bh = y2 - y1
    xc = x1 + bw / 2
    yc = y1 + bh / 2
    return f"{cls_id} {xc / tile_w:.6f} {yc / tile_h:.6f} {bw / tile_w:.6f} {bh / tile_h:.6f}"


def tile_positions(length: int, tile_size: int, step: int) -> List[int]:
    if length <= tile_size:
        return [0]
    positions = list(range(0, max(length - tile_size + 1, 1), step))
    last = length - tile_size
    if positions[-1] != last:
        positions.append(last)
    return positions


def tile_image(image_path: Path, input_root: Path, output_root: Path, tile_size: int, overlap: float, min_visibility: float, keep_empty: bool) -> int:
    image = Image.open(image_path).convert("RGB")
    width, height = image.size
    relative = image_path.relative_to(input_root / "images")
    label_path = input_root / "labels" / relative.with_suffix(".txt")
    labels = read_labels(label_path, width, height)
    step = max(int(tile_size * (1 - overlap)), 1)
    out_images = output_root / "images" / relative.parent
    out_labels = output_root / "labels" / relative.parent
    out_images.mkdir(parents=True, exist_ok=True)
    out_labels.mkdir(parents=True, exist_ok=True)

    count = 0
    for y in tile_positions(height, tile_size, step):
        for x in tile_positions(width, tile_size, step):
            tile_w = min(tile_size, width - x)
            tile_h = min(tile_size, height - y)
            rows = []
            for box in labels:
                clipped = clip_box_to_tile(box, x, y, tile_size)
                if clipped is None:
                    continue
                cls_id, tx1, ty1, tx2, ty2, visibility = clipped
                if visibility < min_visibility:
                    continue
                rows.append(yolo_from_xyxy(cls_id, tx1, ty1, tx2, ty2, tile_w, tile_h))
            if not rows and not keep_empty:
                continue
            tile = image.crop((x, y, x + tile_w, y + tile_h))
            stem = f"{image_path.stem}_x{x}_y{y}"
            tile.save(out_images / f"{stem}.jpg", quality=92)
            (out_labels / f"{stem}.txt").write_text("\n".join(rows) + ("\n" if rows else ""), encoding="utf-8")
            count += 1
    return count


def main() -> None:
    parser = argparse.ArgumentParser(description="Tile large aerial YOLO images for small-object training.")
    parser.add_argument("--input-yolo", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--tile-size", type=int, default=1024)
    parser.add_argument("--overlap", type=float, default=0.2)
    parser.add_argument("--min-visibility", type=float, default=0.25)
    parser.add_argument("--keep-empty", action="store_true")
    parser.add_argument("--clean", action="store_true")
    args = parser.parse_args()

    if args.clean and args.out.exists():
        shutil.rmtree(args.out)
    total = 0
    for image_path in image_files(args.input_yolo / "images"):
        total += tile_image(
            image_path=image_path,
            input_root=args.input_yolo,
            output_root=args.out,
            tile_size=args.tile_size,
            overlap=args.overlap,
            min_visibility=args.min_visibility,
            keep_empty=args.keep_empty,
        )
    print(f"Wrote {total} tiles to {args.out}")


if __name__ == "__main__":
    main()
